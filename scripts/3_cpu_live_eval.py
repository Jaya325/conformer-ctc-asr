import os
# Force strictly CPU execution before importing torch so GPU training is NEVER touched
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import time
import json
import random
import argparse
import torch
import torchaudio
import soundfile as sf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import load_config
from src.tokenizer import CharTokenizer
from src.model import TinyCTCModel
from src.dataset import AudioFeatureExtractor
from src.metrics import compute_asr_metrics

def load_cpu_model(ckpt_path: str, cfg: dict):
    torch.set_num_threads(4)
    device = torch.device("cpu")
    m_cfg = cfg["model"]
    model = TinyCTCModel(
        n_mels=m_cfg["n_mels"],
        conv_channels=m_cfg["conv_channels"],
        d_model=m_cfg["d_model"],
        nhead=m_cfg["nhead"],
        num_layers=m_cfg["num_layers"],
        dim_feedforward=m_cfg["dim_feedforward"],
        dropout=0.0,
        vocab_size=m_cfg["vocab_size"],
        encoder_type=m_cfg["encoder_type"],
    ).to(device)

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[CPU-Eval] Loaded checkpoint '{ckpt_path}' (Epoch: {ckpt.get('epoch')}, Step: {ckpt.get('global_step')}, Best WER: {ckpt.get('best_wer', 'N/A')})")
    else:
        print(f"[CPU-Eval] WARNING: Checkpoint '{ckpt_path}' not found! Running with random untrained weights.")

    model.eval()
    return model

@torch.no_grad()
def transcribe_file(audio_path: str, model, extractor, tokenizer, sample_rate: int = 16000):
    t0 = time.time()
    audio_data, sr = sf.read(audio_path, dtype="float32")
    waveform = torch.from_numpy(audio_data)
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    else:
        waveform = waveform.mean(dim=-1, keepdim=True).transpose(0, 1)
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)

    features = extractor(waveform).unsqueeze(0)  # (1, T, 80)
    feat_len = torch.tensor([features.size(1)], dtype=torch.long)
    log_probs, out_len = model(features, feat_len)
    pred_text = tokenizer.greedy_decode(log_probs, out_len)[0]
    latency_ms = (time.time() - t0) * 1000.0
    return pred_text, latency_ms

def main():
    parser = argparse.ArgumentParser(description="Zero-GPU-Interruption CPU Live Evaluator")
    parser.add_argument("--config", type=str, default="configs/config_1000h.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/latest_step.pt")
    parser.add_argument("--random_val", type=int, default=0, help="Evaluate N random validation utterances on CPU")
    parser.add_argument("--split", type=str, default="dev-clean")
    parser.add_argument("--audio_file", type=str, default=None, help="Path to custom .wav/.flac file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tokenizer = CharTokenizer()
    d_cfg = cfg["data"]
    extractor = AudioFeatureExtractor(
        sample_rate=d_cfg["sample_rate"],
        n_mels=d_cfg["n_mels"],
        win_length=d_cfg["win_length"],
        hop_length=d_cfg["hop_length"],
        n_fft=d_cfg["n_fft"],
    )
    model = load_cpu_model(args.checkpoint, cfg)

    if args.audio_file:
        pred, latency = transcribe_file(args.audio_file, model, extractor, tokenizer, d_cfg["sample_rate"])
        print("\n------------------------------------------------------------")
        print(f"Audio File   : {args.audio_file}")
        print(f"Prediction   : {pred}")
        print(f"CPU Latency  : {latency:.1f} ms")
        print("------------------------------------------------------------\n")

    if args.random_val > 0:
        manifest_path = os.path.join(d_cfg["manifest_dir"], f"{args.split}.jsonl")
        if not os.path.exists(manifest_path):
            print(f"[CPU-Eval] Manifest {manifest_path} not found yet. Run 1_prepare_data.py first.")
            return
        with open(manifest_path, "r", encoding="utf-8") as f:
            entries = [json.loads(line) for line in f]
        chosen = random.sample(entries, min(args.random_val, len(entries)))
        refs, hyps = [], []
        print(f"\n[CPU-Eval] Testing {len(chosen)} random samples from {args.split} on CPU...")
        for i, item in enumerate(chosen, 1):
            pred, latency = transcribe_file(item["audio_filepath"], model, extractor, tokenizer, d_cfg["sample_rate"])
            m = compute_asr_metrics([item["text"]], [pred])
            refs.append(item["text"])
            hyps.append(pred)
            print(f"\nSample #{i} ({item['duration']}s | CPU Latency: {latency:.1f} ms)")
            print(f"  Ground Truth : {item['text']}")
            print(f"  Prediction   : {pred}")
            print(f"  WER: {m['wer']:.1f}% | CER: {m['cer']:.1f}% | CharAcc: {m['char_acc']:.1f}%")

        overall = compute_asr_metrics(refs, hyps)
        print("\n============================================================")
        print(f"Summary on {len(chosen)} samples -> WER: {overall['wer']:.2f}% | CER: {overall['cer']:.2f}% | CharAcc: {overall['char_acc']:.2f}%")
        print("============================================================\n")

if __name__ == "__main__":
    main()
