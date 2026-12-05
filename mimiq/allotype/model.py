"""provides the allotype model architecture, with pre_pool fusion as the live path and post_pool kept for the ablation."""
import torch
import torch.nn as nn

from ..esm2 import EMB_DIM, EMB_MAXLEN

CORE = 9
NREG = EMB_MAXLEN - CORE + 1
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
        h = torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        gg = self.groove(g)
        if self.fuse == "pre_pool":
            s = self.head(torch.cat([h, gg.unsqueeze(1).expand(-1, h.shape[1], -1)],
                                    -1)).squeeze(-1)
            return torch.logsumexp(s.masked_fill(~regmask, -1e4), dim=1)
        hp = h.masked_fill(~regmask.unsqueeze(-1), -1e4).max(1).values
        return self.head(torch.cat([hp, gg], -1)).squeeze(-1)
