import os
import sys
import time
import math
import signal
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import set_seed, load_config, atomic_save_checkpoint
from src.tokenizer import CharTokenizer
from src.model import TinyCTCModel
from src.dataset import LibriSpeechManifestDataset, ctc_collate_fn
from src.streaming_dataset import TenThousandHourHybridStreamDataset
from src.metrics import compute_asr_metrics

class ResumableDurationBatchSampler(Sampler):
    def __init__(self, dataset: LibriSpeechManifestDataset, max_batch_duration: float = 160.0, seed: int = 42):
        self.dataset = dataset
        self.max_batch_duration = max_batch_duration
        self.seed = seed
        self.epoch = 0
        self.start_batch_idx = 0
        self.batches = self._build_batches_for_epoch(0)

    def _build_batches_for_epoch(self, epoch: int):
        rng = random.Random(self.seed + epoch)
        indices_durations = [(i, entry["duration"]) for i, entry in enumerate(self.dataset.entries)]
        indices_durations.sort(key=lambda x: x[1] + rng.uniform(-0.5, 0.5))

        batches = []
        current_batch = []
        current_dur = 0.0
        for idx, dur in indices_durations:
            if current_batch and (current_dur + dur > self.max_batch_duration):
                batches.append(current_batch)
                current_batch = [idx]
                current_dur = dur
            else:
                current_batch.append(idx)
                current_dur += dur
        if current_batch:
            batches.append(current_batch)

        rng.shuffle(batches)
        return batches

    def set_epoch_and_offset(self, epoch: int, start_batch_idx: int = 0):
        self.epoch = epoch
        self.batches = self._build_batches_for_epoch(epoch)
        self.start_batch_idx = start_batch_idx

    def __iter__(self):
        for b_idx in range(self.start_batch_idx, len(self.batches)):
            yield self.batches[b_idx]
        self.start_batch_idx = 0

    def __len__(self):
        return len(self.batches)

@torch.no_grad()
def evaluate_split(model, dataloader, criterion, tokenizer, device, use_amp):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    all_refs = []
    all_hyps = []

    for batch in dataloader:
        features = batch["features"].to(device, non_blocking=True)
        feature_lengths = batch["feature_lengths"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        target_lengths = batch["target_lengths"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            log_probs, out_lengths = model(features, feature_lengths)
            log_probs_t = log_probs.transpose(0, 1)
            loss = criterion(log_probs_t, targets, out_lengths, target_lengths)

        if not torch.isnan(loss) and not torch.isinf(loss):
            total_loss += loss.item()
            total_batches += 1

        hyps = tokenizer.greedy_decode(log_probs, out_lengths)
        all_refs.extend(batch["texts"])
        all_hyps.extend(hyps)

    avg_loss = total_loss / max(1, total_batches)
    metrics = compute_asr_metrics(all_refs, all_hyps)
    metrics["loss"] = avg_loss
    sample_pairs = list(zip(all_refs[:5], all_hyps[:5]))
    model.train()
    return metrics, sample_pairs

def get_lr_scale(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

def build_checkpoint_state(epoch, batch_idx, global_step, model, optimizer, scaler, best_wer, cfg):
    return {
        "epoch": epoch,
        "batch_idx": batch_idx,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_wer": best_wer,
        "config": cfg,
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_np": np.random.get_state(),
        "rng_py": random.getstate(),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config_1000h.yaml")
    parser.add_argument("--fresh", action="store_true", help="Force start from step 0 ignoring existing checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg["training"]["mixed_precision"] and (device.type == "cuda")

    tokenizer = CharTokenizer()
    m_cfg = cfg["model"]
    model = TinyCTCModel(
        n_mels=m_cfg["n_mels"],
        conv_channels=m_cfg["conv_channels"],
        d_model=m_cfg["d_model"],
        nhead=m_cfg["nhead"],
        num_layers=m_cfg["num_layers"],
        dim_feedforward=m_cfg["dim_feedforward"],
        dropout=m_cfg["dropout"],
        vocab_size=m_cfg["vocab_size"],
        encoder_type=m_cfg["encoder_type"],
    ).to(device)

    d_cfg = cfg["data"]
    t_cfg = cfg["training"]
    manifest_dir = d_cfg["manifest_dir"]

    train_manifests = [os.path.join(manifest_dir, f"{s}.jsonl") for s in d_cfg["train_splits"]]
    for p in train_manifests:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing manifest: {p}. Run scripts/1_prepare_data.py first.")

    # Compute exact step counts so tqdm and LR schedule remain 100% consistent with previous run
    base_ds = LibriSpeechManifestDataset(train_manifests, tokenizer, cfg, is_train=False)
    base_sampler = ResumableDurationBatchSampler(base_ds, max_batch_duration=t_cfg["max_batch_duration"], seed=cfg["seed"])

    total_epochs = t_cfg["epochs"]
    grad_accum = t_cfg["grad_accum_steps"]
    total_batches_per_epoch = len(base_sampler)
    steps_per_epoch = math.ceil(total_batches_per_epoch / grad_accum)
    total_opt_steps = total_epochs * steps_per_epoch

    streaming_enabled = d_cfg.get("streaming", {}).get("enabled", True)
    if streaming_enabled:
        print("[Train] 10,000-Hour Hybrid HuggingFace Live Streaming + 3x Speed Perturbation ENABLED!", flush=True)
        stream_ds = TenThousandHourHybridStreamDataset(
            manifest_paths=train_manifests,
            tokenizer=tokenizer,
            config=cfg,
            steps_per_epoch=steps_per_epoch,
            grad_accum=grad_accum,
        )
        train_loader = DataLoader(
            stream_ds,
            batch_size=None,
            num_workers=t_cfg["num_workers"],
            collate_fn=ctc_collate_fn,
            pin_memory=(device.type == "cuda"),
        )
    else:
        train_ds = LibriSpeechManifestDataset(train_manifests, tokenizer, cfg, is_train=True)
        train_sampler = ResumableDurationBatchSampler(train_ds, max_batch_duration=t_cfg["max_batch_duration"], seed=cfg["seed"])
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=t_cfg["num_workers"],
            collate_fn=ctc_collate_fn,
            pin_memory=(device.type == "cuda"),
        )

    val_loaders = {}
    for v_split in d_cfg["val_splits"]:
        v_path = os.path.join(manifest_dir, f"{v_split}.jsonl")
        if os.path.exists(v_path):
            v_ds = LibriSpeechManifestDataset([v_path], tokenizer, cfg, is_train=False)
            v_sampler = ResumableDurationBatchSampler(v_ds, max_batch_duration=t_cfg["max_batch_duration"], seed=cfg["seed"])
            val_loaders[v_split] = DataLoader(
                v_ds,
                batch_sampler=v_sampler,
                num_workers=2,
                collate_fn=ctc_collate_fn,
                pin_memory=(device.type == "cuda"),
            )

    criterion = nn.CTCLoss(blank=tokenizer.blank_id, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t_cfg["lr"], weight_decay=t_cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    resume_batch_idx = 0
    global_step = 0
    best_wer = 999.0

    latest_ckpt_path = os.path.join(t_cfg["checkpoint_dir"], "latest_step.pt")
    best_ckpt_path = os.path.join(t_cfg["checkpoint_dir"], "best_wer_model.pt")

    if not args.fresh and os.path.exists(latest_ckpt_path):
        print(f"[Train] Found existing checkpoint at {latest_ckpt_path}. Resuming seamlessly into 10,000h Stream...", flush=True)
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"]
        resume_batch_idx = ckpt.get("batch_idx", 0)
        global_step = ckpt["global_step"]
        best_wer = ckpt.get("best_wer", 999.0)
        print(f"[Train] Resumed at Epoch {start_epoch+1}/{total_epochs}, Batch {resume_batch_idx}/{total_batches_per_epoch}, Global Step {global_step}/{total_opt_steps} (Best WER: {best_wer:.2f}%)", flush=True)
    else:
        print(f"[Train] Starting fresh training from Step 0/{total_opt_steps}...", flush=True)

    # Keep exact same TensorBoard folder + purge_step so graph stays 100% ONE SINGLE CONTINUOUS LINE!
    tb_run_dir = os.path.join(t_cfg["tensorboard_dir"], "tiny_ctc_1000h_run")
    writer = SummaryWriter(
        log_dir=tb_run_dir,
        purge_step=global_step if global_step > 0 else None
    )

    stop_requested = {"flag": False}
    def handle_shutdown_signal(signum, frame):
        print(f"\n[Train] Caught signal {signum}! Saving emergency checkpoint before exit...", flush=True)
        stop_requested["flag"] = True
    signal.signal(signal.SIGTERM, handle_shutdown_signal)
    signal.signal(signal.SIGINT, handle_shutdown_signal)

    pbar = tqdm(
        initial=global_step,
        total=total_opt_steps,
        desc="10k-Hr Stream Progress",
        unit="step",
        dynamic_ncols=True,
        mininterval=5.0,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(start_epoch, total_epochs):
        epoch_start = time.time()
        offset = resume_batch_idx if epoch == start_epoch else 0
        if streaming_enabled:
            stream_ds.set_epoch_and_offset(epoch, offset)
        else:
            train_sampler.set_epoch_and_offset(epoch, offset)

        accum_loss = 0.0
        accum_audio_sec = 0.0
        step_timer = time.time()

        for local_idx, batch in enumerate(train_loader):
            batch_idx = offset + local_idx
            features = batch["features"].to(device, non_blocking=True)
            feature_lengths = batch["feature_lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                log_probs, out_lengths = model(features, feature_lengths)
                log_probs_t = log_probs.transpose(0, 1)
                loss = criterion(log_probs_t, targets, out_lengths, target_lengths)
                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()
            accum_loss += loss.item()
            accum_audio_sec += batch["batch_duration"]

            is_update_step = ((batch_idx + 1) % grad_accum == 0) or ((batch_idx + 1) >= total_batches_per_epoch)
            if is_update_step:
                lr_scale = get_lr_scale(global_step, t_cfg["warmup_steps"], total_opt_steps)
                current_lr = t_cfg["lr"] * lr_scale
                for param_group in optimizer.param_groups:
                    param_group["lr"] = current_lr

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["max_grad_norm"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                pbar.update(1)

                if stop_requested["flag"]:
                    state = build_checkpoint_state(epoch, batch_idx + 1, global_step, model, optimizer, scaler, best_wer, cfg)
                    atomic_save_checkpoint(state, latest_ckpt_path)
                    writer.flush()
                    writer.close()
                    pbar.close()
                    print(f"[Train] Emergency checkpoint safely written at Step {global_step}. Exiting cleanly.", flush=True)
                    sys.exit(0)

                if global_step % t_cfg["log_every_steps"] == 0:
                    elapsed = max(1e-5, time.time() - step_timer)
                    audio_hours_per_wall_hour = (accum_audio_sec / 3600.0) / (elapsed / 3600.0)
                    vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0

                    with torch.no_grad():
                        slice_hyps = tokenizer.greedy_decode(log_probs[:8].detach(), out_lengths[:8])
                        slice_refs = batch["texts"][:8]
                        b_metrics = compute_asr_metrics(slice_refs, slice_hyps)

                    avg_step_loss = accum_loss / max(1, t_cfg["log_every_steps"] * grad_accum)
                    writer.add_scalar("Train/CTC_Loss", avg_step_loss, global_step)
                    writer.add_scalar("Train/Learning_Rate", current_lr, global_step)
                    writer.add_scalar("Train/Audio_Hours_Per_Wall_Hour", audio_hours_per_wall_hour, global_step)
                    writer.add_scalar("Train/VRAM_Usage_GB", vram_gb, global_step)
                    writer.add_scalar("Train/Batch_WER", b_metrics["wer"], global_step)
                    writer.add_scalar("Train/Batch_CER", b_metrics["cer"], global_step)
                    writer.add_scalar("Train/Batch_Char_Accuracy", b_metrics["char_acc"], global_step)
                    writer.add_scalar("Train/Epoch", epoch + (batch_idx + 1) / total_batches_per_epoch, global_step)
                    writer.flush()

                    pbar.set_postfix({
                        "Ep": f"{epoch+1}/{total_epochs}",
                        "Loss": f"{avg_step_loss:.3f}",
                        "WER": f"{b_metrics['wer']:.1f}%",
                        "CER": f"{b_metrics['cer']:.1f}%",
                        "RT": f"{audio_hours_per_wall_hour:.0f}x"
                    })
                    print(
                        f"\n[10k-Stream] Epoch [{epoch+1}/{total_epochs}] Step [{global_step}/{total_opt_steps}] | "
                        f"Loss: {avg_step_loss:.4f} | WER: {b_metrics['wer']:.2f}% | "
                        f"CER: {b_metrics['cer']:.2f}% | CharAcc: {b_metrics['char_acc']:.2f}% | "
                        f"Speed: {audio_hours_per_wall_hour:.1f}x RT | VRAM: {vram_gb:.2f} GB",
                        flush=True
                    )
                    accum_loss = 0.0
                    accum_audio_sec = 0.0
                    step_timer = time.time()

                if global_step % t_cfg["save_every_steps"] == 0:
                    state = build_checkpoint_state(epoch, batch_idx + 1, global_step, model, optimizer, scaler, best_wer, cfg)
                    atomic_save_checkpoint(state, latest_ckpt_path)

                if global_step % t_cfg["val_every_steps"] == 0:
                    best_wer = run_validation(
                        model, val_loaders, criterion, tokenizer, device, use_amp,
                        writer, global_step, epoch, batch_idx + 1, best_wer,
                        best_ckpt_path, latest_ckpt_path, optimizer, scaler, cfg
                    )

        resume_batch_idx = 0
        best_wer = run_validation(
            model, val_loaders, criterion, tokenizer, device, use_amp,
            writer, global_step, epoch + 1, 0, best_wer,
            best_ckpt_path, latest_ckpt_path, optimizer, scaler, cfg
        )
        print(f"\n=== Finished Epoch {epoch+1}/{total_epochs} in {(time.time() - epoch_start)/60.0:.1f} mins ===", flush=True)

    pbar.close()
    writer.close()

def run_validation(model, val_loaders, criterion, tokenizer, device, use_amp, writer, global_step, epoch, batch_idx, best_wer, best_ckpt_path, latest_ckpt_path, optimizer, scaler, cfg):
    for split_name, loader in val_loaders.items():
        tag = "Val_Clean" if "clean" in split_name else "Val_Other"
        metrics, samples = evaluate_split(model, loader, criterion, tokenizer, device, use_amp)
        writer.add_scalar(f"{tag}/CTC_Loss", metrics["loss"], global_step)
        writer.add_scalar(f"{tag}/WER", metrics["wer"], global_step)
        writer.add_scalar(f"{tag}/CER", metrics["cer"], global_step)
        writer.add_scalar(f"{tag}/Word_Accuracy", metrics["word_acc"], global_step)
        writer.add_scalar(f"{tag}/Char_Accuracy", metrics["char_acc"], global_step)

        md_table = "| Ground Truth | Model Prediction |\n|---|---|\n"
        for ref, hyp in samples:
            md_table += f"| {ref} | {hyp} |\n"
        writer.add_text(f"{tag}/Predictions", md_table, global_step)
        writer.flush()

        print(f"\n[{tag} @ Step {global_step}] Loss: {metrics['loss']:.4f} | WER: {metrics['wer']:.2f}% | CER: {metrics['cer']:.2f}% | CharAcc: {metrics['char_acc']:.2f}%", flush=True)
        if "clean" in split_name and metrics["wer"] < best_wer:
            best_wer = metrics["wer"]
            state = build_checkpoint_state(epoch, batch_idx, global_step, model, optimizer, scaler, best_wer, cfg)
            atomic_save_checkpoint(state, best_ckpt_path)
            print(f"*** New Best dev-clean WER: {best_wer:.2f}% saved to {best_ckpt_path} ***\n", flush=True)

    state = build_checkpoint_state(epoch, batch_idx, global_step, model, optimizer, scaler, best_wer, cfg)
    atomic_save_checkpoint(state, latest_ckpt_path)
    return best_wer

if __name__ == "__main__":
    main()
