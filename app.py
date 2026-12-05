import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import math
import time
import difflib
import numpy as np
import torch
import torchaudio
import soundfile as sf
import gradio as gr

from src.utils import load_config
from src.tokenizer import CharTokenizer
from src.model import TinyCTCModel
from src.dataset import AudioFeatureExtractor
from src.metrics import compute_asr_metrics

torch.set_num_threads(4)
DEVICE = torch.device("cpu")
CONFIG_PATH = "configs/config_1000h.yaml"

cfg = load_config(CONFIG_PATH)
tokenizer = CharTokenizer()
d_cfg = cfg["data"]
extractor = AudioFeatureExtractor(
    sample_rate=d_cfg["sample_rate"],
    n_mels=d_cfg["n_mels"],
    win_length=d_cfg["win_length"],
    hop_length=d_cfg["hop_length"],
    n_fft=d_cfg["n_fft"],
)

# Load English Word Lexicon for WER Reduction
LEXICON = {}
if os.path.exists("checkpoints/vocab_lexicon.json"):
    with open("checkpoints/vocab_lexicon.json", "r") as f:
        LEXICON = json.load(f)
LEXICON_SET = set(LEXICON.keys())
# Group words by length for ultra-fast <2ms closest-word lookup
WORDS_BY_LEN = {}
for w, count in list(LEXICON.items())[:25000]:
    WORDS_BY_LEN.setdefault(len(w), []).append((w, count))

MODEL_STATE = {
    "model": None,
    "ckpt_info": "Not loaded",
    "ckpt_mtime": 0.0,
    "ckpt_choice": "checkpoints/best_wer_model.pt",
}

def build_and_load_model(ckpt_path: str, force: bool = False) -> str:
    if not os.path.exists(ckpt_path):
        fallback = "checkpoints/latest_step.pt"
        if os.path.exists(fallback):
            ckpt_path = fallback
        else:
            return f"⚠️ Checkpoint not found at {ckpt_path}"

    mtime = os.path.getmtime(ckpt_path)
    if not force and MODEL_STATE["model"] is not None and MODEL_STATE["ckpt_mtime"] == mtime and MODEL_STATE["ckpt_choice"] == ckpt_path:
        return MODEL_STATE["ckpt_info"]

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
    ).to(DEVICE)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    epoch = ckpt.get("epoch", "?")
    step = ckpt.get("global_step", "?")
    best_wer = ckpt.get("best_wer", 999.0)
    params_m = model.count_parameters() / 1e6

    info_str = (
        f"✅ Loaded: {ckpt_path} | Arch: {m_cfg['encoder_type'].upper()} ({params_m:.2f}M params) | "
        f"Epoch: {epoch}/50 | Step: {step:,} | Best Val WER: {best_wer:.2f}% | Lexicon: {len(LEXICON_SET):,} words"
    )
    MODEL_STATE["model"] = model
    MODEL_STATE["ckpt_info"] = info_str
    MODEL_STATE["ckpt_mtime"] = mtime
    MODEL_STATE["ckpt_choice"] = ckpt_path
    return info_str

def lexicon_snap_word(word: str) -> str:
    if not word or word in LEXICON_SET or len(word) <= 2:
        return word
    candidates = []
    for L in (len(word) - 1, len(word), len(word) + 1):
        for cand, freq in WORDS_BY_LEN.get(L, []):
            if cand[0] == word[0] or cand[-1] == word[-1]:
                ratio = difflib.SequenceMatcher(None, word, cand).ratio()
                if ratio >= 0.80:
                    score = ratio + 0.03 * math.log10(max(1, freq))
                    candidates.append((score, cand))
    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]
    return word

def ctc_prefix_beam_lexicon_decode(log_probs: torch.Tensor, input_lengths: torch.Tensor, beam_width: int = 25, use_lexicon: bool = True) -> str:
    def lse(a, b):
        return max(a, b) + math.log1p(math.exp(-abs(a - b))) if max(a, b) > -float("inf") else -float("inf")

    T = int(input_lengths[0].item())
    lp = log_probs[0, :T].cpu().tolist()
    space_id = tokenizer.char_to_id[" "]
    beams = {(): (0.0, -float("inf"))}

    for t in range(T):
        next_beams = {}
        frame = lp[t]
        top_tokens = sorted(range(len(frame)), key=lambda i: frame[i], reverse=True)[:8]
        for prefix, (p_b, p_nb) in beams.items():
            p_tot = lse(p_b, p_nb)
            for c in top_tokens:
                p_c = frame[c]
                if c == tokenizer.blank_id:
                    b0, nb0 = next_beams.get(prefix, (-float("inf"), -float("inf")))
                    next_beams[prefix] = (lse(b0, p_tot + p_c), nb0)
                else:
                    end_t = prefix[-1] if prefix else None
                    new_p = prefix + (c,)
                    # Apply lexicon word bonus when a space is emitted
                    lm_bonus = 0.0
                    if use_lexicon and c == space_id and prefix:
                        last_space = -1
                        for idx in range(len(prefix) - 1, -1, -1):
                            if prefix[idx] == space_id:
                                last_space = idx
                                break
                        last_word_ids = prefix[last_space + 1:]
                        if last_word_ids:
                            w_str = tokenizer.decode_ids(list(last_word_ids))
                            if w_str in LEXICON_SET:
                                lm_bonus = 0.35 + 0.05 * math.log10(max(1, LEXICON[w_str]))
                            elif len(w_str) > 2:
                                lm_bonus = -0.60

                    if c == end_t:
                        b0, nb0 = next_beams.get(prefix, (-float("inf"), -float("inf")))
                        next_beams[prefix] = (b0, lse(nb0, p_nb + p_c))
                        b1, nb1 = next_beams.get(new_p, (-float("inf"), -float("inf")))
                        next_beams[new_p] = (b1, lse(nb1, p_b + p_c + lm_bonus))
                    else:
                        b1, nb1 = next_beams.get(new_p, (-float("inf"), -float("inf")))
                        next_beams[new_p] = (b1, lse(nb1, p_tot + p_c + lm_bonus))

        beams = dict(sorted(next_beams.items(), key=lambda kv: lse(kv[1][0], kv[1][1]), reverse=True)[:beam_width])

    best_seq = max(beams.items(), key=lambda kv: lse(kv[1][0], kv[1][1]))[0]
    raw_beam_text = tokenizer.decode_ids(list(best_seq)).strip()
    if use_lexicon and LEXICON_SET:
        corrected_words = [lexicon_snap_word(w) for w in raw_beam_text.split()]
        return " ".join(corrected_words)
    return raw_beam_text

def trim_silence(waveform: torch.Tensor, threshold_db: float = -38.0, sample_rate: int = 16000) -> torch.Tensor:
    if waveform.numel() == 0:
        return waveform
    energy = waveform.abs().squeeze(0)
    peak = energy.max()
    if peak < 1e-5:
        return waveform
    thresh = peak * (10.0 ** (threshold_db / 20.0))
    active_idx = torch.where(energy > thresh)[0]
    if active_idx.numel() == 0:
        return waveform
    pad = int(0.15 * sample_rate)
    start = max(0, int(active_idx[0].item()) - pad)
    end = min(waveform.size(1), int(active_idx[-1].item()) + pad)
    return waveform[:, start:end]

@torch.no_grad()
def transcribe_audio(audio_filepath: str, ckpt_choice: str, auto_trim: bool, reference_text: str = ""):
    if audio_filepath is None:
        return "⚠️ Please record from microphone or upload an audio file first.", "", ""

    status_info = build_and_load_model(ckpt_choice, force=False)
    model = MODEL_STATE["model"]
    if model is None:
        return status_info, "", ""

    t0 = time.time()
    audio_data, orig_sr = sf.read(audio_filepath, dtype="float32")
    waveform = torch.from_numpy(audio_data)

    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    else:
        waveform = waveform.mean(dim=-1, keepdim=True).transpose(0, 1)

    target_sr = d_cfg["sample_rate"]
    if orig_sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, orig_sr, target_sr)

    raw_duration = waveform.size(1) / float(target_sr)

    if auto_trim:
        waveform = trim_silence(waveform, threshold_db=-38.0, sample_rate=target_sr)

    proc_duration = waveform.size(1) / float(target_sr)
    if proc_duration < 0.1:
        return "⚠️ Audio is too short or silent. Please speak clearly into the microphone.", "", status_info

    peak = waveform.abs().max()
    if peak > 1e-4:
        waveform = waveform / peak * 0.9

    features = extractor(waveform).unsqueeze(0)
    feat_len = torch.tensor([features.size(1)], dtype=torch.long)

    log_probs, out_len = model(features, feat_len)
    greedy_text = tokenizer.greedy_decode(log_probs, out_len)[0]
    beam_text = ctc_prefix_beam_lexicon_decode(log_probs, out_len, beam_width=25, use_lexicon=True)
    latency_ms = (time.time() - t0) * 1000.0

    stats = (
        f"⏱️ Audio Duration  : {proc_duration:.2f}s (Resampled {orig_sr}Hz -> 16000Hz Mono) | CPU Latency: {latency_ms:.1f} ms\n"
        f"🔹 Raw Greedy      : {greedy_text}\n"
        f"✨ Beam-25+Lexicon : {beam_text}"
    )

    if reference_text and reference_text.strip():
        norm_ref = tokenizer.normalize(reference_text)
        m_greedy = compute_asr_metrics([norm_ref], [greedy_text])
        m_beam = compute_asr_metrics([norm_ref], [beam_text])
        stats += (
            f"\n🎯 Ground Truth    : {norm_ref}\n"
            f"📉 Greedy Metrics  : WER: {m_greedy['wer']:.2f}% | CER: {m_greedy['cer']:.2f}% | CharAcc: {m_greedy['char_acc']:.2f}%\n"
            f"🏆 Beam-25 Metrics : WER: {m_beam['wer']:.2f}% | CER: {m_beam['cer']:.2f}% | WordAcc: {m_beam['word_acc']:.2f}% | CharAcc: {m_beam['char_acc']:.2f}%"
        )

    return beam_text, stats, status_info

init_status = build_and_load_model("checkpoints/best_wer_model.pt", force=True)

with gr.Blocks(title="ConformerCTC-20M Final Voice Test (Beam-25 + Lexicon)") as demo:
    gr.Markdown(
        """
        # 🎙️ ConformerCTC-20M — Final Voice Testing App (`Beam Width 25 + Lexicon Rescoring`)
        **Test Plan:** 5 Short (3–4 words) + 5 Medium (5–8 words) + 5 Long (10–14 words).
        Paste the sentence you are speaking into the **Reference Text** box to see **Greedy WER vs. Beam-25+Lexicon WER** live!
        """
    )

    with gr.Row():
        ckpt_dropdown = gr.Dropdown(
            choices=["checkpoints/best_wer_model.pt", "checkpoints/latest_step.pt"],
            value="checkpoints/best_wer_model.pt",
            label="Select Checkpoint",
            scale=3,
        )
        reload_btn = gr.Button("🔄 Reload Checkpoint", scale=1)

    status_box = gr.Textbox(value=init_status, label="Active Model & Lexicon Status", interactive=False)
    reload_btn.click(fn=lambda p: build_and_load_model(p, force=True), inputs=[ckpt_dropdown], outputs=[status_box])

    with gr.Tabs():
        with gr.TabItem("🎙️ Option 1: Live Microphone Recording"):
            with gr.Row():
                mic_input = gr.Audio(sources=["microphone"], type="filepath", label="Record from Laptop Microphone")
                with gr.Column():
                    mic_trim = gr.Checkbox(value=True, label="Auto-trim leading/trailing silence & normalize volume")
                    mic_ref = gr.Textbox(
                        placeholder="Paste the exact sentence you are reading here to see live WER & CER...",
                        label="Reference Text (Ground Truth for WER/CER)",
                    )
                    mic_btn = gr.Button("🚀 Transcribe Microphone (Beam-25 + Lexicon)", variant="primary")

            mic_pred = gr.Textbox(label="Final Predicted Transcription (Beam-25 + Lexicon)", lines=2)
            mic_stats = gr.Textbox(label="Greedy vs. Beam-25+Lexicon WER & CER Diagnostics", lines=6)

            mic_btn.click(
                fn=transcribe_audio,
                inputs=[mic_input, ckpt_dropdown, mic_trim, mic_ref],
                outputs=[mic_pred, mic_stats, status_box],
            )

        with gr.TabItem("📁 Option 2: Upload Audio File"):
            with gr.Row():
                file_input = gr.Audio(sources=["upload"], type="filepath", label="Upload Audio File")
                with gr.Column():
                    file_trim = gr.Checkbox(value=False, label="Auto-trim leading/trailing silence")
                    file_ref = gr.Textbox(
                        placeholder="Paste ground truth transcript here to compute WER & CER...",
                        label="Reference Text (Ground Truth)",
                    )
                    file_btn = gr.Button("🚀 Transcribe Uploaded File (Beam-25 + Lexicon)", variant="primary")

            file_pred = gr.Textbox(label="Final Predicted Transcription (Beam-25 + Lexicon)", lines=2)
            file_stats = gr.Textbox(label="Greedy vs. Beam-25+Lexicon WER & CER Diagnostics", lines=6)

            file_btn.click(
                fn=transcribe_audio,
                inputs=[file_input, ckpt_dropdown, file_trim, file_ref],
                outputs=[file_pred, file_stats, status_box],
            )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
