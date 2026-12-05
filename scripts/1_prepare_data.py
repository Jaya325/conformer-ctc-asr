import os
import sys
import json
import argparse
from pathlib import Path
from tqdm import tqdm
import soundfile as sf
import torchaudio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import load_config
from src.tokenizer import CharTokenizer

def build_manifest_for_split(raw_dir: str, split: str, manifest_path: str, min_dur: float, max_dur: float, tokenizer: CharTokenizer):
    split_root = Path(raw_dir) / "LibriSpeech" / split
    os.makedirs(raw_dir, exist_ok=True)

    if not split_root.exists():
        print(f"\n[DataPrep] Downloading & Extracting LibriSpeech split: {split} ...", flush=True)
        _ = torchaudio.datasets.LIBRISPEECH(root=raw_dir, url=split, download=True)
        # Remove the .tar.gz file after successful extraction to save ~60GB of disk space
        archive_file = Path(raw_dir) / f"{split}.tar.gz"
        if archive_file.exists():
            print(f"[DataPrep] Removing archive {archive_file} to save disk space...", flush=True)
            archive_file.unlink()
    else:
        print(f"\n[DataPrep] Split already extracted at {split_root}, skipping download.", flush=True)

    trans_files = list(split_root.rglob("*.trans.txt"))
    kept_count = 0
    skipped_dur = 0
    total_hours = 0.0

    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as out_f:
        for trans_file in tqdm(trans_files, desc=f"Scanning {split}"):
            parent_dir = trans_file.parent
            with open(trans_file, "r", encoding="utf-8") as tf:
                for line in tf:
                    parts = line.strip().split(" ", 1)
                    if len(parts) != 2:
                        continue
                    utt_id, transcript = parts
                    audio_path = parent_dir / f"{utt_id}.flac"
                    if not audio_path.exists():
                        continue
                    info = sf.info(str(audio_path))
                    duration = float(info.duration)
                    if duration < min_dur or duration > max_dur:
                        skipped_dur += 1
                        continue
                    norm_text = tokenizer.normalize(transcript)
                    if not norm_text:
                        continue
                    entry = {
                        "audio_filepath": str(audio_path.resolve()),
                        "duration": round(duration, 3),
                        "text": norm_text,
                    }
                    out_f.write(json.dumps(entry) + "\n")
                    kept_count += 1
                    total_hours += duration / 3600.0

    print(f"[DataPrep] Completed {split}: Kept {kept_count} utterances ({total_hours:.2f} hours), Skipped {skipped_dur} by duration filter.", flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config_1000h.yaml")
    parser.add_argument("--splits", nargs="*", default=None, help="Optional override of splits to prepare")
    args = parser.parse_args()

    cfg = load_config(args.config)
    d_cfg = cfg["data"]
    tokenizer = CharTokenizer()

    all_splits = args.splits if args.splits else (d_cfg["train_splits"] + d_cfg["val_splits"] + d_cfg["test_splits"])
    for split in all_splits:
        manifest_path = os.path.join(d_cfg["manifest_dir"], f"{split}.jsonl")
        build_manifest_for_split(
            raw_dir=d_cfg["raw_dir"],
            split=split,
            manifest_path=manifest_path,
            min_dur=d_cfg["min_duration"],
            max_dur=d_cfg["max_duration"],
            tokenizer=tokenizer,
        )
    print("\n[DataPrep] ALL SPLITS DOWNLOADED AND MANIFESTS READY!", flush=True)

if __name__ == "__main__":
    main()
