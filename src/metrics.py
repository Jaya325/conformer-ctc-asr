from typing import List, Dict
from jiwer import wer, cer

def compute_asr_metrics(references: List[str], hypotheses: List[str]) -> Dict[str, float]:
    valid_pairs = [(r, h) for r, h in zip(references, hypotheses) if len(r.strip()) > 0]
    if not valid_pairs:
        return {"wer": 100.0, "cer": 100.0, "word_acc": 0.0, "char_acc": 0.0}
    refs, hyps = zip(*valid_pairs)
    refs, hyps = list(refs), list(hyps)
    w_err = wer(refs, hyps) * 100.0
    c_err = cer(refs, hyps) * 100.0
    word_acc = max(0.0, 100.0 - w_err)
    char_acc = max(0.0, 100.0 - c_err)
    return {
        "wer": w_err,
        "cer": c_err,
        "word_acc": word_acc,
        "char_acc": char_acc,
    }
