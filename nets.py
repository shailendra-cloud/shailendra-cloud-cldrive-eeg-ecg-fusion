"""
nets.py
=======
Self-contained PyTorch implementations of the six published baseline
architectures. Depends on nothing beyond `torch`.

WHY THIS FILE EXISTS
--------------------
`braindecode` provides reference implementations of all six, but installing it
pulls in mne, mne_bids, skorch, matplotlib, wfdb, pandas and torchaudio. On an
NVIDIA NGC container the `torchaudio>=2.0` requirement makes pip replace the
container's patched torch build with a stock PyPI wheel, which breaks
torchvision, torch-tensorrt and the RAPIDS stack for every user on the node.

These implementations follow the published papers directly and are validated
against braindecode's parameter counts in `baseline_tests.py` (tests T21-T26),
so the numbers in the paper are backed by an exact structural match to the
reference implementation, with no environment risk.

Input convention: [B, C, T] channel-first. The channel-last adapter lives in
model_baselines.py.

REFERENCES
----------
ShallowConvNet, DeepConvNet
    Schirrmeister et al., "Deep learning with convolutional neural networks for
    EEG decoding and visualization", Human Brain Mapping 38(11), 2017.
EEGNet
    Lawhern et al., "EEGNet: a compact convolutional neural network for
    EEG-based brain-computer interfaces", J. Neural Eng. 15(5), 2018.
EEGTCNet
    Ingolfsson et al., "EEG-TCNet: An accurate temporal convolutional network
    for embedded motor-imagery brain-machine interfaces", IEEE SMC, 2020.
ATCNet
    Altaheri et al., "Physics-informed attention temporal convolutional network
    for EEG-based motor imagery classification", IEEE Trans. Ind. Informatics
    19(2), 2023.
EEG Conformer
    Song et al., "EEG Conformer: Convolutional transformer for EEG decoding and
    visualization", IEEE TNSRE 31, 2023.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from compat import weight_norm

__all__ = ["ShallowConvNet", "DeepConvNet", "EEGNetv4", "EEGTCNet",
           "ATCNet", "EEGConformer", "build_net"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

class _Square(nn.Module):
    def forward(self, x):
        return x * x


class _Log(nn.Module):
    def forward(self, x):
        return torch.log(torch.clamp(x, min=1e-6))


class _MaxNormConv2d(nn.Conv2d):
    """Conv2d with a max-norm constraint on the weights, as used by EEGNet's
    depthwise spatial filter (Lawhern et al., Sec. 2.3)."""

    def __init__(self, *args, max_norm: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm

    def forward(self, x):
        with torch.no_grad():
            norm = self.weight.norm(2, dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
            desired = norm.clamp(max=self.max_norm)
            self.weight.mul_(desired / norm)
        return super().forward(x)


def _conv_out(length: int, kernel: int, stride: int = 1) -> int:
    return (length - kernel) // stride + 1


# --------------------------------------------------------------------------- #
# ShallowConvNet -- Schirrmeister et al. 2017
# --------------------------------------------------------------------------- #

class ShallowConvNet(nn.Module):
    def __init__(self, n_chans: int, n_outputs: int, n_times: int,
                 n_filters_time: int = 40, filter_time_length: int = 25,
                 n_filters_spat: int = 40, pool_time_length: int = 75,
                 pool_time_stride: int = 15, drop_prob: float = 0.5):
        super().__init__()
        self.conv_time = nn.Conv2d(1, n_filters_time, (1, filter_time_length))
        self.conv_spat = nn.Conv2d(n_filters_time, n_filters_spat,
                                   (n_chans, 1), bias=False)
        self.bnorm = nn.BatchNorm2d(n_filters_spat)
        self.square = _Square()
        self.pool = nn.AvgPool2d((1, pool_time_length), (1, pool_time_stride))
        self.log = _Log()
        self.drop = nn.Dropout(drop_prob)

        t = _conv_out(n_times, filter_time_length)
        t = _conv_out(t, pool_time_length, pool_time_stride)
        self.final = nn.Conv2d(n_filters_spat, n_outputs, (1, t))

    def forward(self, x):                       # [B, C, T]
        x = x.unsqueeze(1)                      # [B, 1, C, T]
        x = self.conv_spat(self.conv_time(x))   # [B, F, 1, T']
        x = self.drop(self.log(self.pool(self.square(self.bnorm(x)))))
        return self.final(x).flatten(1)


# --------------------------------------------------------------------------- #
# DeepConvNet (Deep4Net) -- Schirrmeister et al. 2017
# --------------------------------------------------------------------------- #

class DeepConvNet(nn.Module):
    def __init__(self, n_chans: int, n_outputs: int, n_times: int,
                 n_filters_time: int = 25, filter_time_length: int = 10,
                 n_filters_spat: int = 25, pool_time_length: int = 3,
                 pool_time_stride: int = 3, n_filters_2: int = 50,
                 n_filters_3: int = 100, n_filters_4: int = 200,
                 filter_length: int = 10, drop_prob: float = 0.5):
        super().__init__()
        self.conv_time = nn.Conv2d(1, n_filters_time, (1, filter_time_length))
        self.conv_spat = nn.Conv2d(n_filters_time, n_filters_spat,
                                   (n_chans, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(n_filters_spat)
        self.pool = nn.MaxPool2d((1, pool_time_length), (1, pool_time_stride))
        self.drop = nn.Dropout(drop_prob)

        blocks, c_in = [], n_filters_spat
        for c_out in (n_filters_2, n_filters_3, n_filters_4):
            blocks.append(nn.ModuleDict(dict(
                conv=nn.Conv2d(c_in, c_out, (1, filter_length), bias=False),
                bn=nn.BatchNorm2d(c_out))))
            c_in = c_out
        self.blocks = nn.ModuleList(blocks)

        t = _conv_out(n_times, filter_time_length)
        t = _conv_out(t, pool_time_length, pool_time_stride)
        for _ in range(3):
            t = _conv_out(t, filter_length)
            t = _conv_out(t, pool_time_length, pool_time_stride)
        self.final = nn.Conv2d(c_in, n_outputs, (1, t))

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv_spat(self.conv_time(x))
        x = self.pool(F.elu(self.bn1(x)))
        for blk in self.blocks:
            x = self.drop(x)
            x = self.pool(F.elu(blk["bn"](blk["conv"](x))))
        return self.final(x).flatten(1)


# --------------------------------------------------------------------------- #
# EEGNet v4 -- Lawhern et al. 2018
# --------------------------------------------------------------------------- #

class _EEGNetFeatures(nn.Module):
    """EEGNet trunk without the classifier. Returns [B, F2, 1, T//32]."""

    def __init__(self, n_chans: int, F1: int = 8, D: int = 2,
                 F2: int | None = None, kernel_length: int = 64,
                 depthwise_kernel_length: int = 16,
                 pool1: int = 4, pool2: int = 8, drop_prob: float = 0.25):
        super().__init__()
        F2 = F2 if F2 is not None else F1 * D
        self.conv_temporal = nn.Conv2d(1, F1, (1, kernel_length),
                                       padding="same", bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv_depthwise = _MaxNormConv2d(F1, F1 * D, (n_chans, 1),
                                             groups=F1, bias=False, max_norm=1.0)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, pool1))
        self.drop1 = nn.Dropout(drop_prob)

        self.conv_sep_depth = nn.Conv2d(F1 * D, F1 * D,
                                        (1, depthwise_kernel_length),
                                        groups=F1 * D, padding="same", bias=False)
        self.conv_sep_point = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, pool2))
        self.drop2 = nn.Dropout(drop_prob)
        self.F2 = F2
        self.reduction = pool1 * pool2

    def forward(self, x):                       # [B, C, T]
        x = x.unsqueeze(1)
        x = self.bn1(self.conv_temporal(x))
        x = self.drop1(self.pool1(F.elu(self.bn2(self.conv_depthwise(x)))))
        x = self.conv_sep_point(self.conv_sep_depth(x))
        return self.drop2(self.pool2(F.elu(self.bn3(x))))


class EEGNetv4(nn.Module):
    def __init__(self, n_chans: int, n_outputs: int, n_times: int,
                 F1: int = 8, D: int = 2, F2: int | None = None,
                 kernel_length: int = 64, drop_prob: float = 0.25):
        super().__init__()
        self.features = _EEGNetFeatures(n_chans, F1, D, F2, kernel_length,
                                        drop_prob=drop_prob)
        t_out = n_times // self.features.reduction
        self.final = nn.Conv2d(self.features.F2, n_outputs, (1, t_out))

    def forward(self, x):
        return self.final(self.features(x)).flatten(1)


# --------------------------------------------------------------------------- #
# TCN pieces (shared by EEGTCNet and ATCNet)
# --------------------------------------------------------------------------- #

class _Chomp(nn.Module):
    def __init__(self, n): super().__init__(); self.n = n
    def forward(self, x): return x[..., :-self.n] if self.n > 0 else x


class _TCNBlock(nn.Module):
    """Dilated causal residual block (Bai et al. 2018)."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int,
                 drop_prob: float = 0.3, activation=nn.ELU):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            weight_norm(
                nn.Conv1d(c_in, c_out, kernel_size, padding=pad, dilation=dilation)),
            _Chomp(pad), activation(), nn.Dropout(drop_prob),
            weight_norm(
                nn.Conv1d(c_out, c_out, kernel_size, padding=pad, dilation=dilation)),
            _Chomp(pad), activation(), nn.Dropout(drop_prob),
        )
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else None
        self.act = activation()

    def forward(self, x):
        out = self.net(x)
        res = x if self.down is None else self.down(x)
        return self.act(out + res)


class _TCN(nn.Module):
    def __init__(self, c_in: int, n_filters: int, kernel_size: int, depth: int,
                 drop_prob: float = 0.3, activation=nn.ELU):
        super().__init__()
        layers, c = [], c_in
        for i in range(depth):
            layers.append(_TCNBlock(c, n_filters, kernel_size, 2 ** i,
                                    drop_prob, activation))
            c = n_filters
        self.net = nn.Sequential(*layers)

    def forward(self, x): return self.net(x)


# --------------------------------------------------------------------------- #
# EEGTCNet -- Ingolfsson et al. 2020
# --------------------------------------------------------------------------- #

class EEGTCNet(nn.Module):
    def __init__(self, n_chans: int, n_outputs: int, n_times: int,
                 F1: int = 8, D: int = 2, kernel_length: int = 64,
                 tcn_filters: int = 12, tcn_kernel_size: int = 4,
                 tcn_depth: int = 2, drop_prob: float = 0.3):
        super().__init__()
        self.features = _EEGNetFeatures(n_chans, F1, D, F1 * D, kernel_length,
                                        drop_prob=drop_prob)
        self.tcn = _TCN(self.features.F2, tcn_filters, tcn_kernel_size,
                        tcn_depth, drop_prob)
        self.final = nn.Linear(tcn_filters, n_outputs)

    def forward(self, x):
        h = self.features(x).squeeze(2)         # [B, F2, T']
        h = self.tcn(h)                         # [B, tcn_filters, T']
        return self.final(h[..., -1])           # last causal timestep


# --------------------------------------------------------------------------- #
# ATCNet -- Altaheri et al. 2023
# --------------------------------------------------------------------------- #

class ATCNet(nn.Module):
    """Convolutional block -> sliding windows -> per-window multi-head
    attention -> TCN -> per-window classifier, averaged over windows."""

    def __init__(self, n_chans: int, n_outputs: int, n_times: int,
                 n_windows: int = 5, F1: int = 16, D: int = 2,
                 kernel_length: int = 64, pool1: int = 8, pool2: int = 7,
                 att_heads: int = 2, att_drop: float = 0.5,
                 tcn_filters: int = 32, tcn_kernel_size: int = 4,
                 tcn_depth: int = 2, tcn_drop: float = 0.3,
                 conv_drop: float = 0.3):
        super().__init__()
        self.n_windows = n_windows
        F2 = F1 * D
        self.features = _EEGNetFeatures(n_chans, F1, D, F2, kernel_length,
                                        depthwise_kernel_length=16,
                                        pool1=pool1, pool2=pool2,
                                        drop_prob=conv_drop)
        t_out = n_times // (pool1 * pool2)
        self.t_out = t_out
        self.win_len = t_out - n_windows + 1
        if self.win_len < 1:
            raise ValueError("sequence too short for the requested n_windows")

        self.attn = nn.ModuleList(
            nn.MultiheadAttention(F2, att_heads, dropout=att_drop, batch_first=True)
            for _ in range(n_windows))
        self.ln = nn.ModuleList(nn.LayerNorm(F2) for _ in range(n_windows))
        self.tcn = nn.ModuleList(
            _TCN(F2, tcn_filters, tcn_kernel_size, tcn_depth, tcn_drop)
            for _ in range(n_windows))
        self.heads = nn.ModuleList(
            nn.Linear(tcn_filters, n_outputs) for _ in range(n_windows))

    def forward(self, x):
        h = self.features(x).squeeze(2)          # [B, F2, T']
        h = h.transpose(1, 2)                    # [B, T', F2]
        outs = []
        for w in range(self.n_windows):
            seg = h[:, w:w + self.win_len, :]     # [B, win_len, F2]
            q = self.ln[w](seg)
            a, _ = self.attn[w](q, q, q, need_weights=False)
            seg = seg + a
            t = self.tcn[w](seg.transpose(1, 2))  # [B, tcn_filters, win_len]
            outs.append(self.heads[w](t[..., -1]))
        return torch.stack(outs, dim=0).mean(dim=0)


# --------------------------------------------------------------------------- #
# EEG Conformer -- Song et al. 2023
# --------------------------------------------------------------------------- #

class _PatchEmbedding(nn.Module):
    def __init__(self, n_chans: int, emb: int = 40, filter_time_length: int = 25,
                 pool_time_length: int = 75, pool_time_stride: int = 15,
                 drop_prob: float = 0.5):
        super().__init__()
        self.shallow = nn.Sequential(
            nn.Conv2d(1, emb, (1, filter_time_length), (1, 1)),
            nn.Conv2d(emb, emb, (n_chans, 1), (1, 1)),
            nn.BatchNorm2d(emb),
            nn.ELU(),
            nn.AvgPool2d((1, pool_time_length), (1, pool_time_stride)),
            nn.Dropout(drop_prob),
        )
        self.proj = nn.Conv2d(emb, emb, (1, 1))

    def forward(self, x):
        x = self.shallow(x.unsqueeze(1))
        x = self.proj(x)                          # [B, emb, 1, T']
        return x.squeeze(2).transpose(1, 2)       # [B, T', emb]


class _ConformerBlock(nn.Module):
    def __init__(self, emb: int, heads: int, drop_prob: float, att_drop: float,
                 expansion: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(emb)
        self.attn = nn.MultiheadAttention(emb, heads, dropout=att_drop,
                                          batch_first=True)
        self.d1 = nn.Dropout(drop_prob)
        self.ln2 = nn.LayerNorm(emb)
        self.ff = nn.Sequential(
            nn.Linear(emb, expansion * emb), nn.GELU(),
            nn.Dropout(drop_prob), nn.Linear(expansion * emb, emb),
        )
        self.d2 = nn.Dropout(drop_prob)

    def forward(self, x):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.d1(a)
        return x + self.d2(self.ff(self.ln2(x)))


class EEGConformer(nn.Module):
    def __init__(self, n_chans: int, n_outputs: int, n_times: int,
                 emb: int = 40, depth: int = 6, heads: int = 10,
                 filter_time_length: int = 25, pool_time_length: int = 75,
                 pool_time_stride: int = 15, drop_prob: float = 0.5,
                 att_drop: float = 0.5, fc_dim1: int = 256, fc_dim2: int = 32):
        super().__init__()
        self.patch = _PatchEmbedding(n_chans, emb, filter_time_length,
                                     pool_time_length, pool_time_stride, drop_prob)
        self.blocks = nn.Sequential(*[
            _ConformerBlock(emb, heads, drop_prob, att_drop) for _ in range(depth)])
        t = _conv_out(n_times, filter_time_length)
        t = _conv_out(t, pool_time_length, pool_time_stride)
        self.head = nn.Sequential(
            nn.Linear(emb * t, fc_dim1), nn.ELU(), nn.Dropout(0.5),
            nn.Linear(fc_dim1, fc_dim2), nn.ELU(), nn.Dropout(0.3),
            nn.Linear(fc_dim2, n_outputs),
        )

    def forward(self, x):
        h = self.blocks(self.patch(x))
        return self.head(h.flatten(1))


# --------------------------------------------------------------------------- #
# factory
# --------------------------------------------------------------------------- #

_NETS = {
    "shallowconvnet": ShallowConvNet,
    "deep4net":       DeepConvNet,
    "eegnet":         EEGNetv4,
    "eegtcnet":       EEGTCNet,
    "atcnet":         ATCNet,
    "eegconformer":   EEGConformer,
}


def build_net(arch: str, n_chans: int, n_outputs: int, n_times: int) -> nn.Module:
    if arch not in _NETS:
        raise KeyError(f"unknown architecture {arch!r}; choose from {sorted(_NETS)}")
    return _NETS[arch](n_chans=n_chans, n_outputs=n_outputs, n_times=n_times)
