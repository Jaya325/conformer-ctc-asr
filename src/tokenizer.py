import re
from typing import List
import torch

class CharTokenizer:
    """
    29-class character tokenizer for CTC:
    0: <blank>
    1..26: a..z
    27: '
    28: ' ' (space)
    """
    def __init__(self):
        self.blank_id = 0
        chars = ["<blank>"] + [chr(i) for i in range(ord('a'), ord('z') + 1)] + ["'", " "]
        self.id_to_char = {i: c for i, c in enumerate(chars)}
        self.char_to_id = {c: i for i, c in enumerate(chars)}
        self.vocab_size = len(chars)
        assert self.vocab_size == 29, f"Expected 29 classes, got {self.vocab_size}"

    def normalize(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z' ]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def encode(self, text: str) -> List[int]:
        norm_text = self.normalize(text)
        return [self.char_to_id[c] for c in norm_text if c in self.char_to_id]

    def decode_ids(self, ids: List[int]) -> str:
        return "".join(self.id_to_char[i] for i in ids if i != self.blank_id and i in self.id_to_char)

    def greedy_decode(self, logits: torch.Tensor, input_lengths: torch.Tensor = None) -> List[str]:
        """
        logits: (B, T, V)
        input_lengths: (B,) optional valid lengths after subsampling
        """
        preds = torch.argmax(logits, dim=-1)  # (B, T)
        batch_texts = []
        for b in range(preds.size(0)):
            seq = preds[b]
            if input_lengths is not None:
                seq = seq[:input_lengths[b]]
            collapsed = []
            prev = -1
            for token_id in seq.tolist():
                if token_id != prev:
                    if token_id != self.blank_id:
                        collapsed.append(token_id)
                    prev = token_id
            batch_texts.append(self.decode_ids(collapsed))
        return batch_texts
