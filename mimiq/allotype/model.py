"""The allotype model architecture.

The live path is fuse == pre_pool: the groove vector is broadcast to every
register, concatenated to the per-register peptide features, scored per register,
then combined with logsumexp. post_pool pools the peptide arm first, which makes
the pooled representation groove-independent -- a different model, kept for the
ablation.
"""
import torch
import torch.nn as nn

from ..esm2 import EMB_DIM, EMB_MAXLEN

CORE = 9                              # 9-mer binding core
NREG = EMB_MAXLEN - CORE + 1          # 17 binding registers in a 25-mer
ALLOWED_SOURCES = {"observed", "generated", "other_allotype"}


class TwoBranch(nn.Module):
    def __init__(self, gin=EMB_DIM, gdim=64, nconv=256, hid=(256, 128), drop=0.3,
                 fuse="pre_pool"):
        super().__init__()
        self.fuse = fuse
        self.conv = nn.Conv1d(EMB_DIM, nconv, CORE)
        self.groove = nn.Sequential(nn.Linear(gin, 128), nn.ReLU(), nn.Dropout(0.1),
                                    nn.Linear(128, gdim), nn.ReLU())
        layers, prev = [], nconv + gdim
        for h in hid:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(drop)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, x, regmask, g):
        h = torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)   # (B, NREG, nconv)
        gg = self.groove(g)                                            # (B, gdim)
        if self.fuse == "pre_pool":
            s = self.head(torch.cat([h, gg.unsqueeze(1).expand(-1, h.shape[1], -1)],
                                    -1)).squeeze(-1)                   # (B, NREG)
            return torch.logsumexp(s.masked_fill(~regmask, -1e4), dim=1)
        hp = h.masked_fill(~regmask.unsqueeze(-1), -1e4).max(1).values  # (B, nconv)
        return self.head(torch.cat([hp, gg], -1)).squeeze(-1)
