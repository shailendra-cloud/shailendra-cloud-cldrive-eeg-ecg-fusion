"""
model_baselines.py
==================
Published-method baselines for the CL-Drive EEG-ECG benchmark.

Mirrors the API of `model_ablations.py` exactly, so `train_baseline.py` can be a
thin wrapper over `train.py` in the same way `train_ablation.py` is:

    BASELINE_REGISTRY          name -> class
    build_baseline_model(name, num_classes) -> nn.Module
    baseline_modality(name)    "eeg" | "ecg" | "both"

CALLING CONVENTION (identical to CognitiveLoadFusionModel)
----------------------------------------------------------
    forward(eeg, ecg) -> logits [B, num_classes]
        eeg : [B, 2560, 4]   10 s @ 256 Hz, Muse S      (batch, time, channel)
        ecg : [B, 5120, 3]   10 s @ 512 Hz, Shimmer     (batch, time, channel)

Every model accepts BOTH tensors even when it uses only one. This keeps the
training loop in train.py byte-identical across the full model, the ablations
and these baselines, which is what makes the comparison table defensible.

BASELINES
---------
Unimodal, implemented in nets.py directly from the published papers:

    shallowconvnet_eeg / _ecg   Schirrmeister et al., Hum. Brain Mapp. 2017
    deep4net_eeg      / _ecg    Schirrmeister et al., Hum. Brain Mapp. 2017
    eegnet_eeg        / _ecg    Lawhern et al., J. Neural Eng. 2018
    eegtcnet_eeg      / _ecg    Ingolfsson et al., IEEE SMC 2020
    atcnet_eeg        / _ecg    Altaheri et al., IEEE Trans. Ind. Inf. 2023
    eegconformer_eeg  / _ecg    Song et al., IEEE TNSRE 2023

Fusion, sharing one encoder trunk so that only the fusion block differs:

    early_fusion    resample + channel concat, single trunk
    late_fusion     independent trunks, logit averaging
    gmu_fusion      Arevalo et al., Neural Networks 2020
    mult_fusion     Tsai et al., ACL 2019 (bidirectional crossmodal transformer)

`mult_fusion` is the single most important row in the table: the proposed
model's headline mechanism is bidirectional cross-attention, and MulT is the
canonical published method for exactly that. It is cited as [26] in the paper
without a numerical comparison.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=UserWarning, module="braindecode")

# Self-contained implementations. No braindecode, no new dependencies.
#
# braindecode ships reference versions of all six, but installing it drags in
# mne, mne_bids, skorch, matplotlib, wfdb, pandas and torchaudio. On an NVIDIA
# NGC container the torchaudio requirement makes pip replace the container's
# patched torch with a stock PyPI wheel built for a newer CUDA than the driver
# supports, which silently disables the GPU and breaks torchvision,
# torch-tensorrt and RAPIDS for every user on the node.
#
# nets.py implements the six architectures directly from the published papers.
# Parameter counts are verified against braindecode in baseline_tests.py
# (T21-T26): five of six match exactly on both modalities.
from nets import build_net


__all__ = [
    "BASELINE_REGISTRY",
    "build_baseline_model",
    "baseline_modality",
    "is_fusion_baseline",
    "MODALITY_SPEC",
    "UNIMODAL_NAMES",
    "FUSION_NAMES",
]


# --------------------------------------------------------------------------- #
# Dataset geometry (matches data/X_eeg.npy and data/X_ecg.npy)
# --------------------------------------------------------------------------- #

MODALITY_SPEC = {
    "eeg": dict(n_chans=4, n_times=2560, sfreq=256.0),
    "ecg": dict(n_chans=3, n_times=5120, sfreq=512.0),
}


# --------------------------------------------------------------------------- #
# Unimodal wrapper: adapts channel-last input to channel-first backbones
# --------------------------------------------------------------------------- #


class _UnimodalBaseline(nn.Module):
    """Wrap a braindecode backbone into the (eeg, ecg) calling convention.

    The backbone expects [B, C, T]; the pipeline supplies [B, T, C]. The
    transpose happens here so that nothing in train.py has to change.

    The unused modality is accepted and ignored. It is NOT touched, so no
    gradient flows to it and the parameter count stays honest.
    """

    def __init__(self, backbone: nn.Module, modality: str):
        super().__init__()
        if modality not in ("eeg", "ecg"):
            raise ValueError(f"modality must be 'eeg' or 'ecg', got {modality!r}")
        self.backbone = backbone
        self.modality = modality

    def forward(self, eeg: torch.Tensor, ecg: torch.Tensor) -> torch.Tensor:
        x = eeg if self.modality == "eeg" else ecg
        return self.backbone(x.transpose(1, 2).contiguous())


def _make_backbone(arch: str, modality: str, num_classes: int) -> nn.Module:
    spec = MODALITY_SPEC[modality]
    return build_net(arch, n_chans=spec["n_chans"], n_outputs=num_classes,
                     n_times=spec["n_times"])


def _unimodal_factory(arch: str, modality: str):
    def _build(num_classes: int = 2) -> nn.Module:
        return _UnimodalBaseline(_make_backbone(arch, modality, num_classes),
                                 modality)
    _build.__name__ = f"{arch}_{modality}"
    return _build


# --------------------------------------------------------------------------- #
# Shared trunk for the fusion baselines
# --------------------------------------------------------------------------- #


class _ConvTrunk(nn.Module):
    """Strided conv encoder: [B, T, C] -> [B, out_seq_len, embed_dim].

    Deliberately plain and identical across all four fusion baselines, so any
    difference in the results table is attributable to the fusion mechanism
    and not to encoder capacity. Output geometry (128 x 64) matches the
    proposed model's FeatureExtractor so the fusion blocks operate on
    comparable representations.
    """

    def __init__(self, in_channels: int, embed_dim: int = 64,
                 out_seq_len: int = 128, widths=(32, 64, 64),
                 kernel_size: int = 7, dropout: float = 0.1):
        super().__init__()
        layers, c_in = [], in_channels
        for c_out in widths:
            layers += [
                nn.Conv1d(c_in, c_out, kernel_size, stride=2,
                          padding=kernel_size // 2, bias=False),
                nn.InstanceNorm1d(c_out, affine=True),
                nn.SiLU(),
                nn.Dropout(dropout),
            ]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(out_seq_len)
        self.proj = nn.Conv1d(c_in, embed_dim, kernel_size=1)
        self.embed_dim = embed_dim
        self.out_seq_len = out_seq_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2).contiguous()          # [B, T, C] -> [B, C, T]
        h = self.proj(self.pool(self.conv(x)))      # [B, D, L]
        return h.transpose(1, 2).contiguous()       # [B, L, D]


class _Head(nn.Module):
    """Two-layer classifier, shared by every fusion baseline."""

    def __init__(self, d_in: int, num_classes: int, d_hidden: int = 128,
                 dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, num_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# --------------------------------------------------------------------------- #
# Fusion baselines
# --------------------------------------------------------------------------- #


class EarlyFusionModel(nn.Module):
    """Input-level fusion: ECG resampled onto the EEG grid, channels concatenated
    (4 + 3 = 7), single trunk. The floor that any fusion claim must clear."""

    def __init__(self, num_classes: int = 2, embed_dim: int = 64,
                 out_seq_len: int = 128, target_len: int = 2560):
        super().__init__()
        self.target_len = target_len
        n_total = MODALITY_SPEC["eeg"]["n_chans"] + MODALITY_SPEC["ecg"]["n_chans"]
        self.trunk = _ConvTrunk(n_total, embed_dim, out_seq_len)
        self.head = _Head(embed_dim, num_classes)

    @staticmethod
    def _resample_tc(x: torch.Tensor, length: int) -> torch.Tensor:
        if x.shape[1] == length:
            return x
        x = x.transpose(1, 2)
        x = F.interpolate(x, size=length, mode="linear", align_corners=False)
        return x.transpose(1, 2)

    def forward(self, eeg: torch.Tensor, ecg: torch.Tensor) -> torch.Tensor:
        eeg = self._resample_tc(eeg, self.target_len)
        ecg = self._resample_tc(ecg, self.target_len)
        h = self.trunk(torch.cat([eeg, ecg], dim=2))
        return self.head(h.mean(dim=1))


class LateFusionModel(nn.Module):
    """Decision-level fusion: independent trunks and heads, logits averaged."""

    def __init__(self, num_classes: int = 2, embed_dim: int = 64,
                 out_seq_len: int = 128, learnable_weights: bool = False):
        super().__init__()
        self.trunk_eeg = _ConvTrunk(MODALITY_SPEC["eeg"]["n_chans"],
                                    embed_dim, out_seq_len)
        self.trunk_ecg = _ConvTrunk(MODALITY_SPEC["ecg"]["n_chans"],
                                    embed_dim, out_seq_len)
        self.head_eeg = _Head(embed_dim, num_classes)
        self.head_ecg = _Head(embed_dim, num_classes)
        if learnable_weights:
            self.w = nn.Parameter(torch.zeros(2))
        else:
            self.register_buffer("w", torch.zeros(2))

    def forward(self, eeg: torch.Tensor, ecg: torch.Tensor) -> torch.Tensor:
        l_eeg = self.head_eeg(self.trunk_eeg(eeg).mean(dim=1))
        l_ecg = self.head_ecg(self.trunk_ecg(ecg).mean(dim=1))
        a = torch.softmax(self.w, dim=0)
        return a[0] * l_eeg + a[1] * l_ecg


class GMUFusionModel(nn.Module):
    """Gated Multimodal Unit, Arevalo et al., Neural Networks 2020.

        h_e = tanh(W_e z_e);  h_c = tanh(W_c z_c)
        g   = sigmoid(W_g [z_e ; z_c])
        h   = g * h_e + (1 - g) * h_c

    Per-dimension learned modality selection. The cheapest credible
    alternative to attention fusion.
    """

    def __init__(self, num_classes: int = 2, embed_dim: int = 64,
                 out_seq_len: int = 128):
        super().__init__()
        self.trunk_eeg = _ConvTrunk(MODALITY_SPEC["eeg"]["n_chans"],
                                    embed_dim, out_seq_len)
        self.trunk_ecg = _ConvTrunk(MODALITY_SPEC["ecg"]["n_chans"],
                                    embed_dim, out_seq_len)
        self.fc_eeg = nn.Linear(embed_dim, embed_dim)
        self.fc_ecg = nn.Linear(embed_dim, embed_dim)
        self.gate = nn.Linear(2 * embed_dim, embed_dim)
        self.head = _Head(embed_dim, num_classes)

    def forward(self, eeg: torch.Tensor, ecg: torch.Tensor) -> torch.Tensor:
        z_e = self.trunk_eeg(eeg).mean(dim=1)
        z_c = self.trunk_ecg(ecg).mean(dim=1)
        h_e = torch.tanh(self.fc_eeg(z_e))
        h_c = torch.tanh(self.fc_ecg(z_c))
        g = torch.sigmoid(self.gate(torch.cat([z_e, z_c], dim=-1)))
        return self.head(g * h_e + (1.0 - g) * h_c)


class _CrossmodalBlock(nn.Module):
    """One MulT crossmodal transformer layer: target attends to source."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                          batch_first=True)
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, tgt: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        q, kv = self.ln_q(tgt), self.ln_kv(src)
        a, _ = self.attn(q, kv, kv, need_weights=False)
        tgt = tgt + self.drop(a)
        return tgt + self.drop(self.ff(self.ln_ff(tgt)))


class MulTFusionModel(nn.Module):
    """Multimodal Transformer, Tsai et al., ACL 2019.

    Stacked bidirectional crossmodal attention: EEG queries attend to ECG and
    ECG queries attend to EEG, with residual connections at every layer.

    Direct published competitor to the proposed bidirectional cross-attention
    fusion module.
    """

    def __init__(self, num_classes: int = 2, embed_dim: int = 64,
                 out_seq_len: int = 128, n_heads: int = 4, n_layers: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.trunk_eeg = _ConvTrunk(MODALITY_SPEC["eeg"]["n_chans"],
                                    embed_dim, out_seq_len)
        self.trunk_ecg = _ConvTrunk(MODALITY_SPEC["ecg"]["n_chans"],
                                    embed_dim, out_seq_len)
        self.pos = nn.Parameter(torch.zeros(1, out_seq_len, embed_dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.eeg_from_ecg = nn.ModuleList(
            _CrossmodalBlock(embed_dim, n_heads, dropout) for _ in range(n_layers))
        self.ecg_from_eeg = nn.ModuleList(
            _CrossmodalBlock(embed_dim, n_heads, dropout) for _ in range(n_layers))
        self.head = _Head(2 * embed_dim, num_classes)

    def forward(self, eeg: torch.Tensor, ecg: torch.Tensor) -> torch.Tensor:
        h_e = self.trunk_eeg(eeg) + self.pos
        h_c = self.trunk_ecg(ecg) + self.pos
        t_e, t_c = h_e, h_c
        for blk_e, blk_c in zip(self.eeg_from_ecg, self.ecg_from_eeg):
            t_e, t_c = blk_e(t_e, h_c), blk_c(t_c, h_e)
        return self.head(torch.cat([t_e.mean(dim=1), t_c.mean(dim=1)], dim=-1))


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

_UNIMODAL_ARCHS = [
    ("shallowconvnet", 2017),
    ("deep4net",       2017),
    ("eegnet",         2018),
    ("eegtcnet",       2020),
    ("atcnet",         2023),
    ("eegconformer",   2023),
]

BASELINE_REGISTRY: dict = {}
for _arch, _year in _UNIMODAL_ARCHS:
    for _mod in ("eeg", "ecg"):
        BASELINE_REGISTRY[f"{_arch}_{_mod}"] = _unimodal_factory(_arch, _mod)

BASELINE_REGISTRY.update({
    "early_fusion": EarlyFusionModel,
    "late_fusion":  LateFusionModel,
    "gmu_fusion":   GMUFusionModel,
    "mult_fusion":  MulTFusionModel,
})

UNIMODAL_NAMES = tuple(f"{a}_{m}" for a, _ in _UNIMODAL_ARCHS for m in ("eeg", "ecg"))
FUSION_NAMES = ("early_fusion", "late_fusion", "gmu_fusion", "mult_fusion")

BASELINE_YEAR = {f"{a}_{m}": y for a, y in _UNIMODAL_ARCHS for m in ("eeg", "ecg")}
BASELINE_YEAR.update({"early_fusion": None, "late_fusion": None,
                      "gmu_fusion": 2020, "mult_fusion": 2019})

BASELINE_CITATION = {
    "shallowconvnet": "Schirrmeister et al., Hum. Brain Mapp. 2017",
    "deep4net":       "Schirrmeister et al., Hum. Brain Mapp. 2017",
    "eegnet":         "Lawhern et al., J. Neural Eng. 2018",
    "eegtcnet":       "Ingolfsson et al., IEEE SMC 2020",
    "atcnet":         "Altaheri et al., IEEE Trans. Ind. Inf. 2023",
    "eegconformer":   "Song et al., IEEE TNSRE 2023",
    "early_fusion":   "input-level concatenation",
    "late_fusion":    "decision-level averaging",
    "gmu_fusion":     "Arevalo et al., Neural Networks 2020",
    "mult_fusion":    "Tsai et al., ACL 2019",
}


def build_baseline_model(name: str, num_classes: int = 2) -> nn.Module:
    """Instantiate a baseline by registry name."""
    if name not in BASELINE_REGISTRY:
        raise ValueError(
            f"Unknown baseline '{name}'. Options: {sorted(BASELINE_REGISTRY)}")
    return BASELINE_REGISTRY[name](num_classes=num_classes)


def baseline_modality(name: str) -> str:
    """Return 'eeg', 'ecg' or 'both'."""
    if name in FUSION_NAMES:
        return "both"
    if name.endswith("_eeg"):
        return "eeg"
    if name.endswith("_ecg"):
        return "ecg"
    raise ValueError(f"cannot infer modality for {name!r}")


def is_fusion_baseline(name: str) -> bool:
    return name in FUSION_NAMES


if __name__ == "__main__":
    print(f"{'Baseline':<24s}{'Year':>6s}{'Modality':>10s}{'Params':>12s}  Reference")
    print("-" * 96)
    for _name in BASELINE_REGISTRY:
        _m = build_baseline_model(_name, num_classes=2)
        _n = "{:,}".format(sum(p.numel() for p in _m.parameters()))
        _arch = _name.rsplit("_", 1)[0] if _name not in FUSION_NAMES else _name
        _yr = BASELINE_YEAR.get(_name)
        print(f"  {_name:<22s}{str(_yr or '-'):>6s}{baseline_modality(_name):>10s}"
              f"{_n:>12s}  {BASELINE_CITATION.get(_arch, '')}")
