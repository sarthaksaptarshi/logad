"""Compact Transformer encoder for window classification (matches main.tex:
L=3, d_model=128, heads=4, FFN=256, mean-pool + linear head)."""
import torch
import torch.nn as nn

import config as C


class LogTransformer(nn.Module):
    def __init__(self, vocab, d=C.D_MODEL, heads=C.N_HEADS, ff=C.FFN_DIM,
                 layers=C.N_LAYERS, ell=C.WINDOW_LEN, n_classes=2):
        super().__init__()
        self.emb = nn.Embedding(vocab + 2, d, padding_idx=0)   # +OOV, +PAD(0)
        self.pos = nn.Parameter(torch.zeros(1, ell, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=ff,
            batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        h = self.emb(x) + self.pos[:, :x.size(1)]
        h = self.enc(h)
        h = h.mean(dim=1)              # mean-pool over the window
        return self.head(h)


def param_count_millions(model):
    return sum(p.numel() for p in model.parameters()) / 1e6
