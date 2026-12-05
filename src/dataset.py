import json
import random
from typing import List, Dict
import torch
import torch.nn as nn
from torch.utils.data import Dataset, Sampler
import torchaudio
import soundfile as sf

class AudioFeatureExtractor(nn.Module):
    def __init__(self, sample_rate=16000, n_mels=80, win_length=400, hop_length=160, n_fft=400):
        super().__init__()
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: (1, N) -> mel: (1, n_mels, T) -> log_mel: (T, n_mels)
        mel = self.mel_spec(waveform)
        log_mel = torch.log(mel.clamp(min=1e-9)).squeeze(0).transpose(0, 1)
        # Utterance-level mean/std normalization
        mean = log_mel.mean(dim=0, keepdim=True)
        std = log_mel.std(dim=0, keepdim=True).clamp(min=1e-5)
        return (log_mel - mean) / std

class SpecAugment(nn.Module):
    def __init__(self, freq_masks=2, freq_width=15, time_masks=2, time_width=35):
        super().__init__()
        self.freq_masks = freq_masks
        self.freq_width = freq_width
        self.time_masks = time_masks
        self.time_width = time_width

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        # spec: (T, F)
        spec = spec.clone()
        T, F = spec.shape
        for _ in range(self.freq_masks):
            f = random.randint(0, min(self.freq_width, F - 1))
            f0 = random.randint(0, F - f)
            spec[:, f0:f0 + f] = 0.0
        for _ in range(self.time_masks):
            max_t = min(self.time_width, max(1, int(T * 0.15)))
            t = random.randint(0, max_t)
            t0 = random.randint(0, max(0, T - t))
            spec[t0:t0 + t, :] = 0.0
        return spec

class LibriSpeechManifestDataset(Dataset):
    def __init__(self, manifest_paths: List[str], tokenizer, config: dict, is_train: bool = True):
        self.entries = []
        for path in manifest_paths:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    self.entries.append(json.loads(line))
        self.tokenizer = tokenizer
        self.is_train = is_train
        d_cfg = config["data"]
        a_cfg = config["augmentation"]
        self.sample_rate = d_cfg["sample_rate"]
        self.extractor = AudioFeatureExtractor(
            sample_rate=d_cfg["sample_rate"],
            n_mels=d_cfg["n_mels"],
            win_length=d_cfg["win_length"],
            hop_length=d_cfg["hop_length"],
            n_fft=d_cfg["n_fft"],
        )
        self.spec_aug = SpecAugment(
            freq_masks=a_cfg["freq_mask_num"],
            freq_width=a_cfg["freq_mask_width"],
            time_masks=a_cfg["time_mask_num"],
            time_width=a_cfg["time_mask_width"],
        ) if is_train else None

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict:
        item = self.entries[idx]
        audio_data, sr = sf.read(item["audio_filepath"], dtype="float32")
        waveform = torch.from_numpy(audio_data)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        else:
            waveform = waveform.mean(dim=-1, keepdim=True).transpose(0, 1)

        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)

        features = self.extractor(waveform)  # (T, 80)
        if self.is_train and self.spec_aug is not None:
            features = self.spec_aug(features)

        norm_text = self.tokenizer.normalize(item["text"])
        target_ids = torch.tensor(self.tokenizer.encode(norm_text), dtype=torch.long)

        return {
            "features": features,
            "feature_length": features.size(0),
            "targets": target_ids,
            "target_length": target_ids.size(0),
            "text": norm_text,
            "duration": item["duration"],
            "audio_filepath": item["audio_filepath"],
        }

class DynamicDurationBatchSampler(Sampler):
    """Groups utterances of similar duration and caps total seconds per batch."""
    def __init__(self, dataset: LibriSpeechManifestDataset, max_batch_duration: float = 160.0, shuffle: bool = True):
        self.dataset = dataset
        self.max_batch_duration = max_batch_duration
        self.shuffle = shuffle
        self.batches = self._create_batches()

    def _create_batches(self):
        indices_durations = [(i, entry["duration"]) for i, entry in enumerate(self.dataset.entries)]
        if self.shuffle:
            # Bucket sort with noise for randomness + padding efficiency
            indices_durations.sort(key=lambda x: x[1] + random.uniform(-0.5, 0.5))
        else:
            indices_durations.sort(key=lambda x: x[1])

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

        if self.shuffle:
            random.shuffle(batches)
        return batches

    def __iter__(self):
        self.batches = self._create_batches()
        for batch in self.batches:
            yield batch

    def __len__(self):
        return len(self.batches)

def ctc_collate_fn(batch: List[Dict]) -> Dict:
    batch_size = len(batch)
    max_feat_len = max(x["feature_length"] for x in batch)
    n_mels = batch[0]["features"].size(1)

    padded_features = torch.zeros(batch_size, max_feat_len, n_mels, dtype=torch.float32)
    feature_lengths = torch.zeros(batch_size, dtype=torch.long)
    target_lengths = torch.zeros(batch_size, dtype=torch.long)
    targets_list = []
    texts = []
    total_duration = 0.0

    for i, item in enumerate(batch):
        f_len = item["feature_length"]
        padded_features[i, :f_len, :] = item["features"]
        feature_lengths[i] = f_len
        target_lengths[i] = item["target_length"]
        targets_list.append(item["targets"])
        texts.append(item["text"])
        total_duration += item["duration"]

    concat_targets = torch.cat(targets_list, dim=0)
    return {
        "features": padded_features,
        "feature_lengths": feature_lengths,
        "targets": concat_targets,
        "target_lengths": target_lengths,
        "texts": texts,
        "batch_duration": total_duration,
    }
