import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]

class Conv2dSubsampling(nn.Module):
    """4x reduction in time and frequency."""
    def __init__(self, n_mels: int = 80, channels: int = 32, d_model: int = 256, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        reduced_freq = ((n_mels + 2 * 1 - 3) // 2 + 1)
        reduced_freq = ((reduced_freq + 2 * 1 - 3) // 2 + 1)
        self.out_proj = nn.Linear(channels * reduced_freq, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        # x: (B, T, F) -> (B, 1, T, F)
        x = x.unsqueeze(1)
        x = self.conv(x)  # (B, C, T', F')
        b, c, t, f = x.size()
        x = x.transpose(1, 2).contiguous().view(b, t, c * f)
        x = self.out_proj(x)
        x = self.pos_enc(x)
        x = self.dropout(x)
        # Compute subsampled lengths
        lengths = ((lengths + 2 * 1 - 3) // 2 + 1)
        lengths = ((lengths + 2 * 1 - 3) // 2 + 1)
        return x, lengths

class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.pointwise1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size,
            padding=kernel_size // 2, groups=d_model
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()
        self.pointwise2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.layer_norm(x).transpose(1, 2)
        x = self.glu(self.pointwise1(x))
        x = self.act(self.batch_norm(self.depthwise(x)))
        x = self.dropout(self.pointwise2(x)).transpose(1, 2)
        return residual + x

class ConformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.ffn1_norm = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.attn_dropout = nn.Dropout(dropout)
        self.conv_module = ConformerConvModule(d_model, dropout=dropout)
        self.ffn2_norm = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))
        norm_x = self.attn_norm(x)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.attn_dropout(attn_out)
        x = self.conv_module(x)
        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        return self.final_norm(x)

class TinyCTCModel(nn.Module):
    def __init__(
        self,
        n_mels: int = 80,
        conv_channels: int = 32,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        vocab_size: int = 29,
        encoder_type: str = "transformer",
    ):
        super().__init__()
        self.subsampling = Conv2dSubsampling(n_mels, conv_channels, d_model, dropout)
        self.encoder_type = encoder_type.lower()

        if self.encoder_type == "transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        elif self.encoder_type == "conformer":
            self.encoder = nn.ModuleList([
                ConformerBlock(d_model, nhead, dim_feedforward, dropout)
                for _ in range(num_layers)
            ])
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")

        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, vocab_size)

    def forward(self, features: torch.Tensor, feature_lengths: torch.Tensor):
        """
        features: (B, T, n_mels)
        feature_lengths: (B,)
        Returns:
          log_probs: (B, T', vocab_size)
          out_lengths: (B,)
        """
        x, out_lengths = self.subsampling(features, feature_lengths)
        max_len = x.size(1)
        device = x.device
        padding_mask = torch.arange(max_len, device=device).unsqueeze(0) >= out_lengths.unsqueeze(1)

        if self.encoder_type == "transformer":
            x = self.encoder(x, src_key_padding_mask=padding_mask)
        else:
            for layer in self.encoder:
                x = layer(x, key_padding_mask=padding_mask)

        x = self.final_norm(x)
        logits = self.classifier(x)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs, out_lengths

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
