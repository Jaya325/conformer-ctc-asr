<div align="center">

<img src="assets/logo.svg" alt="Conformer-CTC ASR" width="350" />

<h1>Conformer-CTC ASR (From Scratch)</h1>

<h3>
An experimental 21.55M-parameter Conformer-CTC English Speech-to-Text model built from scratch in PyTorch on a single 12 GB RTX 3060, clearly crediting inspiration from NVIDIA NeMo's <a href="https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/stt_en_conformer_ctc_small_ls/">stt_en_conformer_ctc_small_ls</a>. Pairs 9 Macaron Conformer blocks (4× Conv2d subsampling @ 25 Hz) with a zero-GPU CPU Prefix Beam-25 + 40k LibriSpeech lexicon decoder reaching 6.07% test-clean / 15.51% test-other WER at 60.6× real-time.
</h3>

<p>
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache--2.0-brightgreen?style=flat" alt="License Apache-2.0" /></a>
  <a href="https://huggingface.co/JaiJaya/conformer-ctc-asr"><img src="https://img.shields.io/badge/Params-21.55M%20(253%20MB)-orange?style=flat" alt="Parameters" /></a>
  <a href="https://huggingface.co/JaiJaya/conformer-ctc-asr"><img src="https://img.shields.io/badge/Best%20WER%20%7C%20CER-6.07%25%20%7C%201.99%25-emerald?style=flat" alt="Best WER and CER" /></a>
</p>

<p>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.x%20AMP-EE4C2C?logo=pytorch&logoColor=white&style=flat" alt="PyTorch" /></a>
  <a href="https://huggingface.co/JaiJaya/conformer-ctc-asr"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-yellow?logo=huggingface&style=flat" alt="Hugging Face Weights" /></a>
  <img src="https://img.shields.io/badge/Status-Experimental-amber?style=flat" alt="Experimental Status" />
</p>

</div>

---

## Features

- **Pure PyTorch Scratch Build**: Implements `Conv2dSubsampling` (4× time/freq reduction → 25 Hz), sinusoidal positional encoding, Macaron half-step SiLU FFNs (`0.5 * FFN`), Multi-Head Self-Attention, and Pointwise-GLU + Depthwise `Conv1d(k=15)` + `BatchNorm1d` from scratch in [`src/model.py`](src/model.py).
- **78.3% Relative Greedy WER Drop Over Transformer Baseline**: Upgrading from an 8-layer `6.50M` Pre-LN Transformer baseline (`32.11% test-clean / 49.71% test-other`, stopped at epoch 6) to the `21.55M` 9-block Conformer trained for 50 epochs (`394,350` steps) cut unified Greedy WER to **`6.97%` `test-clean` / `17.41%` `test-other`** (`2.10%` / `6.51%` CER).
- **60.6× Real-Time CPU Beam-25 + Lexicon Decoder**: [`app.py`](app.py) runs CPU-only 4-thread Prefix CTC Beam-25 search scored with a 40,000-word LibriSpeech unigram frequency bonus (`+0.35 + 0.05·log10(freq)` on space emission) and length-bucketed `difflib` snapping (`>= 0.80`), pushing test WER to **`6.07%` `test-clean` / `15.51%` `test-other`**.
- **Single-GPU Budget**: Peak **2.94 GB VRAM** on RTX 3060 12GB (`max_batch_duration: 150.0s`, `grad_accum_steps: 2`, FP16 AMP, `26.00h` active TensorBoard training span).

---

## Training Curves & Diagnostic Plots

![Conformer-CTC 50-Epoch Training Curves](assets/conformer_training_curves.png)

![Internal Decoding Ablation & NVIDIA NeMo Reference Comparison](assets/internal_and_nemo_comparison.png)

![Log-Mel Spectrogram & 25 Hz CTC Posterior Diagnostic](assets/asr_spectrogram_ctc_diagnostic.png)

---

## Architecture & NVIDIA NeMo Comparison

This experimental scratch project draws direct architectural inspiration from NVIDIA NeMo [`stt_en_conformer_ctc_small_ls`](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/stt_en_conformer_ctc_small_ls/). Comparing every structural and empirical metric highlights both what worked on a single consumer GPU and why NeMo's deeper narrower BPE model outperforms it:

| Model / Decode Variant | Params | Encoder Stack | Vocab / Rate | Training Data | `test-clean` WER (CER) | `test-other` WER (CER) | CPU RTF |
| :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: |
| **Transformer Baseline (Ours, Ep 6)** | `6.50M` | `8L × d=256`, `FFN=1024` GELU | 29 ASCII @ 25 Hz | ~632.3h local LS (`<=15s`) + stream | `32.11%` (`10.01%`) | `49.71%` (`19.36%`) | `0.00229` (`437.5×`) |
| **Conformer-CTC Greedy (Ours, Ep 48)** | `21.55M` | `9L × d=320`, `FFN=1280`, `k=15` | 29 ASCII @ 25 Hz | ~632.3h local LS (`<=15s`) + stream | `6.97%` (`2.10%`) | `17.41%` (`6.51%`) | `0.00659` (`151.8×`) |
| **Conformer + Beam-25 (No Lex)** | `21.55M` | `9L × d=320`, `k=15` | 29 ASCII @ 25 Hz | Same `best_wer_model.pt` | `6.90%` (`2.08%`) | `17.16%` (`6.44%`) | — |
| **Conformer + Beam-25 + 40k Lex (No Snap)** | `21.55M` | `9L × d=320`, `k=15` | 29 ASCII + 40k Unigram | Same + LibriSpeech 40k dict | `6.34%` (**`1.99%`**) | `16.29%` (**`6.30%`**) | — |
| **Conformer + Beam-25 + Lex + Snap (`app.py`)** | `21.55M` | `9L × d=320`, `k=15` | 29 ASCII + `difflib >=0.80` | Same + `app.py` snap | **`6.07%`** (`2.08%`) | **`15.51%`** (`6.44%`) | `0.01651` (`60.6×`) |
| **NVIDIA NeMo `stt_en_conformer_ctc_small_ls`** | `~13M` | **`16L × d=176`**, RelPos PE, **`k=31`** | **128 BPE** @ 25 Hz | Full `960h` LibriSpeech | `~3.4%` (`~2.4%` w/ LM) | `~8.8%` (`~5.8%` w/ LM) | Reference |

*Internal unified evaluation across all `2,382` `test-clean` (4.10h) and `2,768` `test-other` (4.44h) utterances (`<=15s` manifests) in FP32 (`6.97%` Greedy FP32 = `7.00%` FP16 AMP). CPU RTF measured after warmup across 30 `test-clean` clips (`154.65s` total audio, 4 threads).*

---

## Quickstart Inference

### 1. Clone & Install

```bash
git clone https://github.com/Jaya325/conformer-ctc-asr.git
cd conformer-ctc-asr
pip install -r requirements.txt
pip install huggingface_hub gradio datasets
```

### 2. Download Weights & Lexicon from Hugging Face

```bash
mkdir -p checkpoints
python3 -c "
from huggingface_hub import hf_hub_download
for fn in ('best_wer_model.pt', 'vocab_lexicon.json'):
    hf_hub_download('JaiJaya/conformer-ctc-asr', fn, local_dir='checkpoints')
"
```

### 3. Run CPU Single-File Inference or Gradio Voice App

```bash
# Single-file greedy inference on CPU (zero GPU required)
python3 scripts/3_cpu_live_eval.py \
  --config configs/config_1000h.yaml \
  --checkpoint checkpoints/best_wer_model.pt \
  --audio_file path/to/speech.wav

# Launch Gradio UI with Beam-25 + 40k Lexicon + difflib snapping on CPU
python3 app.py
```

---

## Dataset & Reproducibility

1. **Prepare LibriSpeech Manifests** (`configs/config_1000h.yaml` sets `max_duration: 20.0`; see Experimental Findings below regarding our actual `<=15.0s` local run):
   ```bash
   python3 scripts/1_prepare_data.py --config configs/config_1000h.yaml
   ```
2. **Train Conformer-CTC From Scratch (AMP, RTX 3060 12GB)**:
   ```bash
   python3 scripts/2_train.py --config configs/config_1000h.yaml --fresh
   ```
3. **Hyperparameters (`configs/config_1000h.yaml`)**: `AdamW` (`lr=4e-4`, `weight_decay=0.01`, `warmup_steps=5000` -> cosine `5%` floor `2e-5`), `max_batch_duration=150.0s`, `grad_accum_steps=2`, `epochs=50` (`7,887` steps/epoch), SpecAugment (`2×F=15`, `2×T=35` capped at `15%`), `n_mels=80` (`win=400`, `hop=160`, `n_fft=400`).

---

## Honest Experimental Findings & Audit Notes

1. **Actual Parameter Count (`21.55M` vs `"~20.38M"` Comment)**: `configs/config_1000h.yaml` and training runner scripts displayed a hardcoded string `~20.38M`, while auditing `best_wer_model.pt` tensors shows **21,551,037 trainable parameters** (`253.12 MiB` checkpoint with optimizer state).
2. **Duration Filter & Streaming Reality**: Although `configs/config_1000h.yaml` reads `max_duration: 20.0` and `target_total_hours: 10000`, `scripts/1_prepare_data.py` was originally run with `max_duration=15.0` (keeping **`205,773` local utterances = `632.30h`** across `train-clean-100/360` and `train-other-500`, skipping `75,468` longer utterances). In [`src/streaming_dataset.py`](src/streaming_dataset.py), Hugging Face streaming (including `openslr/librispeech_asr`, `edinburghcstr/ami`, and `distil-whisper/earnings21` `split="test"`) only initializes inside `worker_id == 0` with a `0.25` random sample probability (`<=12.5%` overall at `num_workers=2`).
3. **Architecture Defects vs NeMo `stt_en_conformer_ctc_small_ls`**:
   - **29-Char ASCII vs 128 BPE @ 25 Hz**: Fast words run out of 40 ms character slots when blank separators are required, whereas BPE emits whole subwords per step.
   - **Missing Padding Mask in `ConformerConvModule`**: `ConformerBlock.forward` passes unmasked `x` into `Conv1d(k=15)` + `BatchNorm1d`, allowing tail zero-padding to influence convolution boundaries and BN statistics.
   - **Double `LayerNorm` & Absolute SinPE**: Each `ConformerBlock` ends with `self.final_norm(x)` immediately before the next block's Pre-LN and `TinyCTCModel.final_norm`, and attention uses fixed front-end `SinusoidalPositionalEncoding` rather than Relative Positional Self-Attention.
   - **`9×320` vs `16×176` (`k=15` vs `k=31`)**: Wide/shallow layers cost more parameters (`21.55M` vs `~13M`) while capturing shorter temporal context than NeMo's deep 16-layer `d=176` backbone.
4. **Decoder Precision Tradeoff (`difflib` Snap & Homophones)**: Adding `difflib` string snapping (`>=0.80`) on top of Beam-25 + 40k Lexicon achieves our best WER (`6.07%` / `15.51%`), **but slightly degrades CER** (`1.99% → 2.08%` clean, `6.30% → 6.44%` other) via rare over-snaps, while unigram frequencies cannot resolve valid homophones (`"their"` vs `"there"` on `test-other`).

---

## License & Acknowledgments

- **License**: [Apache-2.0](LICENSE)
- **Inspiration**: [NVIDIA NeMo `stt_en_conformer_ctc_small_ls`](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/stt_en_conformer_ctc_small_ls/)
- **Dataset**: [OpenSLR LibriSpeech ASR (`openslr/librispeech_asr`)](https://huggingface.co/datasets/openslr/librispeech_asr)
