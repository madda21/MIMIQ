"""Non-negative PU (nnPU) losses and the Lee & Liu selection metric.

Four things here because they are shared across models:

  NNPULoss   single-source nnPU, used by the presentation model (PANQ).
  nnpu       single-source nnPU, functional form.
  nnpu2      two-source nnPU, used by the allotype model (GROOVEQ).
  lee_liu    Lee & Liu (2003) epoch-selection metric, used by PANQ.

NNPULoss weights by
realised class counts inside the batch and uses sigmoid surrogates; nnpu uses
softplus and plain means. 
"""
import numpy as np
import torch
import torch.nn as nn


class NNPULoss(nn.Module):
    """Single-source nnPU (Kiryo et al. 2017). The presentation model's objective."""

    def __init__(self, prior, beta=0.0, gamma=1.0):
        super().__init__()
        self.prior, self.beta, self.gamma = prior, beta, gamma

    def forward(self, logits, y):
        pos, unl = (y == 1).float(), (y == 0).float()
        n_pos = max(1.0, pos.sum().item())
        n_unl = max(1.0, unl.sum().item())
        lp, ln = torch.sigmoid(-logits), torch.sigmoid(logits)
        positive_risk = torch.sum(self.prior * pos / n_pos * lp)
        negative_risk = torch.sum((unl / n_unl - self.prior * pos / n_pos) * ln)
        if negative_risk.item() < -self.beta:
            return -self.gamma * negative_risk
        return positive_risk + negative_risk


def prior_free_zero(t):
    return t.sum() * 0


def nnpu(pos_logit, unl_logit, prior, beta=0.0, gamma=1.0):
    """Single-source nnPU (Kiryo et al. 2017), functional form."""
    sp = nn.functional.softplus
    rp_pos = sp(-pos_logit).mean() if len(pos_logit) else pos_logit.sum()
    rp_neg = sp(pos_logit).mean() if len(pos_logit) else pos_logit.sum()
    ru_neg = sp(unl_logit).mean() if len(unl_logit) else unl_logit.sum()
    neg = ru_neg - prior * rp_neg
    if neg < -beta:
        return -gamma * neg, True
    return prior * rp_pos + neg, False


def nnpu2(pos_logit, gen_logit, oth_logit, pi_g, pi_o, beta=0.0, gamma=1.0):
    sp = nn.functional.softplus
    rp_pos = sp(-pos_logit).mean() if len(pos_logit) else pos_logit.sum() * 0
    rp_neg = sp(pos_logit).mean() if len(pos_logit) else pos_logit.sum() * 0
    n_g, n_o = len(gen_logit), len(oth_logit)
    if n_g + n_o == 0:
        return prior_free_zero(pos_logit), False
    w_g, w_o = n_g / (n_g + n_o), n_o / (n_g + n_o)
    r_g = sp(gen_logit).mean() if n_g else pos_logit.sum() * 0
    r_o = sp(oth_logit).mean() if n_o else pos_logit.sum() * 0
    pi = w_g * pi_g + w_o * pi_o
    neg = w_g * (r_g - pi_g * rp_neg) + w_o * (r_o - pi_o * rp_neg)
    if neg < -beta:
        return -gamma * neg, True
    return pi * rp_pos + neg, False


def lee_liu(scores, labels, min_pred_frac=0.005):
    """Lee & Liu (2003) r^2 / P(predict positive), computed on LOGITS."""
    best = 0.0
    pos = labels == 1
    if pos.sum() == 0:
        return 0.0
    for t in np.quantile(scores, np.linspace(0.50, 0.999, 80)):
        pred = scores >= t
        pr = pred.mean()
        if pr < min_pred_frac:
            continue
        r = pred[pos].mean()
        best = max(best, float(r * r / pr))
    return best
