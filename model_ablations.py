"""
Reviewer-strict ablation model variants for CL-Drive enhanced.

Design principles
-----------------
1. One variable at a time. Each ablation removes or replaces exactly one
   component of the full architecture.
2. Parameter-matched controls where feasible. Where perfect matching is
   impossible (A5: BiGRU cannot match TCN capacity), we report the mismatch
   honestly and frame the result accordingly.
3. Same training protocol as baseline (handled in train_ablation.py).
4. Same seeds and folds across baseline and all ablations so paired
   statistical tests are valid.

Ablations
---------
A1 eeg_only        — Drop ECG branch + all cross-attention paths involving
                     ECG. Retain EEG-side pipeline exactly as in the full
                     model (extractor + positional encoding + self-attn).
A2 ecg_only        — Symmetric to A1.
A3 concat_no_attn  — Replace attention fusion (75K params) with a small
                     concat + linear projection module. Report param delta.
A4 no_cross_attn   — Remove cross-attention. Add extra self-attention block
                     per modality to keep the fusion module's parameter
                     count roughly matched (within ~10%).
A5 tcn_to_bigru    — Replace TCN with single-layer BiGRU (as in original
                     Park et al. paper). Params: TCN=1.58M, BiGRU=790K.
                     Report honestly: if TCN still wins, the gain is
                     architectural despite the parameter disadvantage; if
                     BiGRU wins with less capacity, our TCN choice is wrong.
A6 no_mixup_no_weights (training-only) — Full model, mixup + class-weights
                     both disabled. Handled by train_ablation.py flags.

Testing
-------
Every ablation model is unit-tested in ablation_tests.py to verify:
  - Forward pass produces correct output shape
  - Backward pass produces finite gradients on all parameters
  - A1 output is invariant to ECG input (ECG branch truly disconnected)
  - A2 output is invariant to EEG input (EEG branch truly disconnected)
  - A3 does not compute any attention weights
  - Parameter counts match documented values within tolerance
"""

from __future__ import annotations

import torch
import torch.nn as nn

from model import (
    CognitiveLoadFusionModel,
    FeatureExtractor,
    ModalityFusionModule,
    SelfAttentionBlock,
    Classifier,
    TCN,
)


# --------------------------------------------------------------------------- #
# A1: EEG only
# --------------------------------------------------------------------------- #

class EEGOnlyModel(nn.Module):
    """A1 — EEG-only model.

    Structure: EEG extractor → positional encoding → self-attention →
    classifier. Deliberately mirrors the EEG-side pipeline of the full model
    (which also applies positional encoding + self-attention per modality
    before cross-attention). We do NOT add extra components to "compensate"
    for the missing ECG side.
    """

    def __init__(self, num_classes: int = 2, embed_dim: int = 64,
                 num_heads: int = 4, common_seq_len: int = 128,
                 tcn_hidden: int = 128, fc_dim: int = 128):
        super().__init__()
        # Same EEG extractor as the full model
        self.eeg_extractor = FeatureExtractor(
            in_channels=4, kernel_sizes=(5, 11), num_resnet_blocks=9,
            embed_dim=embed_dim, out_seq_len=common_seq_len)

        # Positional encoding + self-attention (per-modality pipeline from
        # the full model, applied to the surviving modality)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, common_seq_len, embed_dim) * 0.02)
        self.self_attn = SelfAttentionBlock(embed_dim, num_heads, dropout=0.1)

        # Classifier — fused_dim = embed_dim (single modality)
        self.classifier = Classifier(
            fused_dim=embed_dim, tcn_hidden=tcn_hidden, fc_dim=fc_dim,
            num_classes=num_classes)

    def forward(self, eeg: torch.Tensor, ecg: torch.Tensor = None) -> torch.Tensor:
        # ecg is accepted for API compatibility with the batch iterator but
        # NOT used. Verified by test t_a1_output_invariant_to_ecg.
        eeg = eeg.transpose(1, 2)              # [B, C, T]
        feat = self.eeg_extractor(eeg)         # [B, T, embed_dim]
        feat = feat + self.pos_embedding
        feat = self.self_attn(feat)
        return self.classifier(feat)


# --------------------------------------------------------------------------- #
# A2: ECG only (symmetric)
# --------------------------------------------------------------------------- #

class ECGOnlyModel(nn.Module):
    """A2 — ECG-only, mirror of A1."""

    def __init__(self, num_classes: int = 2, embed_dim: int = 64,
                 num_heads: int = 4, common_seq_len: int = 128,
                 tcn_hidden: int = 128, fc_dim: int = 128):
        super().__init__()
        self.ecg_extractor = FeatureExtractor(
            in_channels=3, kernel_sizes=(3, 9), num_resnet_blocks=8,
            embed_dim=embed_dim, out_seq_len=common_seq_len)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, common_seq_len, embed_dim) * 0.02)
        self.self_attn = SelfAttentionBlock(embed_dim, num_heads, dropout=0.1)
        self.classifier = Classifier(
            fused_dim=embed_dim, tcn_hidden=tcn_hidden, fc_dim=fc_dim,
            num_classes=num_classes)

    def forward(self, eeg: torch.Tensor, ecg: torch.Tensor) -> torch.Tensor:
        # eeg accepted for API compatibility, NOT used.
        ecg = ecg.transpose(1, 2)
        feat = self.ecg_extractor(ecg)
        feat = feat + self.pos_embedding
        feat = self.self_attn(feat)
        return self.classifier(feat)


# --------------------------------------------------------------------------- #
# A3: Concat + linear projection (no attention fusion)
# --------------------------------------------------------------------------- #

class ConcatFusion(nn.Module):
    """Replaces the attention fusion module with a lightweight concat+MLP.

    Full fusion has ~75K params. This variant has ~50K params (2 linear
    layers). The classifier expects fused_dim = 4 * embed_dim = 256 to keep
    the classifier structure unchanged; we project 2 * embed_dim -> 256
    through a small MLP to match that input width.
    """

    def __init__(self, embed_dim: int = 64, common_seq_len: int = 128):
        super().__init__()
        # Pool over time first (both modalities → [B, embed_dim])
        # Then concat → project to full classifier input width (4 * embed_dim)
        # Keep the time dimension by using per-timestep projection instead of
        # pooling: this preserves the classifier's TCN input shape [B, T, D].
        in_dim = 2 * embed_dim
        out_dim = 4 * embed_dim
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
        )

    def forward(self, eeg_feat: torch.Tensor,
                ecg_feat: torch.Tensor) -> torch.Tensor:
        # Both inputs: [B, T, embed_dim]
        concat = torch.cat([eeg_feat, ecg_feat], dim=-1)   # [B, T, 2*embed_dim]
        return self.proj(concat)                            # [B, T, 4*embed_dim]


class ConcatNoAttnModel(nn.Module):
    """A3 — full extractors + concat fusion + full classifier."""

    def __init__(self, num_classes: int = 2, embed_dim: int = 64,
                 common_seq_len: int = 128, tcn_hidden: int = 128,
                 fc_dim: int = 128):
        super().__init__()
        self.eeg_extractor = FeatureExtractor(
            in_channels=4, kernel_sizes=(5, 11), num_resnet_blocks=9,
            embed_dim=embed_dim, out_seq_len=common_seq_len)
        self.ecg_extractor = FeatureExtractor(
            in_channels=3, kernel_sizes=(3, 9), num_resnet_blocks=8,
            embed_dim=embed_dim, out_seq_len=common_seq_len)
        self.fusion = ConcatFusion(embed_dim=embed_dim,
                                    common_seq_len=common_seq_len)
        self.classifier = Classifier(
            fused_dim=4 * embed_dim, tcn_hidden=tcn_hidden, fc_dim=fc_dim,
            num_classes=num_classes)

    def forward(self, eeg: torch.Tensor, ecg: torch.Tensor) -> torch.Tensor:
        eeg = eeg.transpose(1, 2)
        ecg = ecg.transpose(1, 2)
        eeg_feat = self.eeg_extractor(eeg)
        ecg_feat = self.ecg_extractor(ecg)
        fused = self.fusion(eeg_feat, ecg_feat)
        return self.classifier(fused)


# --------------------------------------------------------------------------- #
# A4: No cross-attention (self-attention only, param-matched)
# --------------------------------------------------------------------------- #

class SelfAttnOnlyFusion(nn.Module):
    """Fusion with self-attention only, no cross-attention.

    Full fusion module = 2 self-attn + 2 cross-attn + positional encoding
                       = 4 attention blocks + 8K pos = ~75K params
    This variant     = 4 self-attn + positional encoding
                       = 4 attention blocks + 8K pos = ~75K params (matched)

    Each modality gets TWO self-attention blocks applied sequentially before
    the concatenation, keeping parameter count equal to the full fusion.
    Output dim = 4 * embed_dim (concat of 2 modalities × 2 self-attn outputs).

    Actually we want the classifier's fused_dim to stay = 4 * embed_dim so
    that the classifier is identical. We concat: [self1_eeg, self2_eeg,
    self1_ecg, self2_ecg] — mirroring the [self, cross] structure of the
    full model but with all four being self-attention outputs.
    """

    def __init__(self, embed_dim: int = 64, num_heads: int = 4,
                 dropout: float = 0.1, common_seq_len: int = 128):
        super().__init__()
        self.pos_embedding = nn.Parameter(
            torch.randn(1, common_seq_len, embed_dim) * 0.02)
        # Two self-attn blocks per modality (matched to 2 self + 2 cross in full)
        self.self_attn_eeg_1 = SelfAttentionBlock(embed_dim, num_heads, dropout)
        self.self_attn_eeg_2 = SelfAttentionBlock(embed_dim, num_heads, dropout)
        self.self_attn_ecg_1 = SelfAttentionBlock(embed_dim, num_heads, dropout)
        self.self_attn_ecg_2 = SelfAttentionBlock(embed_dim, num_heads, dropout)

    def forward(self, eeg_feat: torch.Tensor,
                ecg_feat: torch.Tensor) -> torch.Tensor:
        eeg_feat = eeg_feat + self.pos_embedding
        ecg_feat = ecg_feat + self.pos_embedding

        eeg_s1 = self.self_attn_eeg_1(eeg_feat)
        eeg_s2 = self.self_attn_eeg_2(eeg_s1)
        ecg_s1 = self.self_attn_ecg_1(ecg_feat)
        ecg_s2 = self.self_attn_ecg_2(ecg_s1)

        # Match full model's concat structure: [eeg_self, ecg_self,
        # eeg_cross, ecg_cross] → here [eeg_s1, ecg_s1, eeg_s2, ecg_s2]
        return torch.cat([eeg_s1, ecg_s1, eeg_s2, ecg_s2], dim=-1)


class NoCrossAttnModel(nn.Module):
    """A4 — full model but fusion has no cross-attention (self-attn only)."""

    def __init__(self, num_classes: int = 2, embed_dim: int = 64,
                 num_heads: int = 4, common_seq_len: int = 128,
                 tcn_hidden: int = 128, fc_dim: int = 128):
        super().__init__()
        self.eeg_extractor = FeatureExtractor(
            in_channels=4, kernel_sizes=(5, 11), num_resnet_blocks=9,
            embed_dim=embed_dim, out_seq_len=common_seq_len)
        self.ecg_extractor = FeatureExtractor(
            in_channels=3, kernel_sizes=(3, 9), num_resnet_blocks=8,
            embed_dim=embed_dim, out_seq_len=common_seq_len)
        self.fusion = SelfAttnOnlyFusion(embed_dim, num_heads,
                                          common_seq_len=common_seq_len)
        self.classifier = Classifier(
            fused_dim=4 * embed_dim, tcn_hidden=tcn_hidden, fc_dim=fc_dim,
            num_classes=num_classes)

    def forward(self, eeg: torch.Tensor, ecg: torch.Tensor) -> torch.Tensor:
        eeg = eeg.transpose(1, 2)
        ecg = ecg.transpose(1, 2)
        eeg_feat = self.eeg_extractor(eeg)
        ecg_feat = self.ecg_extractor(ecg)
        fused = self.fusion(eeg_feat, ecg_feat)
        return self.classifier(fused)


# --------------------------------------------------------------------------- #
# A5: TCN → BiGRU (original Park et al. paper's temporal module)
# --------------------------------------------------------------------------- #
# HONEST NOTE: BiGRU with hidden=256 has ~790K params vs TCN's ~1.58M.
# Perfect parameter matching is not possible without either using a 2-layer
# BiGRU (which changes the architecture more than 1-layer) or nerfing the
# TCN. We use single-layer BiGRU as in the original Park et al. paper and
# report the parameter delta transparently.
# --------------------------------------------------------------------------- #

class BiGRUClassifier(nn.Module):
    """Classifier with BiGRU replacing TCN. Same head structure as Classifier."""

    def __init__(self, fused_dim: int, gru_hidden: int = 256,
                 fc_dim: int = 128, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.gru = nn.GRU(input_size=fused_dim, hidden_size=gru_hidden,
                          num_layers=1, batch_first=True, bidirectional=True)
        gru_out_dim = gru_hidden * 2

        # Same head structure as Classifier: concat(temporal, attn) → FC
        self.fc1 = nn.Linear(gru_out_dim + fused_dim, fc_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(fc_dim, num_classes)

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        gru_out, _ = self.gru(fused)               # [B, T, 2*gru_hidden]
        gru_pooled = gru_out.mean(dim=1)           # [B, 2*gru_hidden]
        attn_pooled = fused.mean(dim=1)            # [B, fused_dim]
        x = torch.cat([gru_pooled, attn_pooled], dim=-1)
        x = self.act(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


class BiGRUModel(nn.Module):
    """A5 — full architecture but BiGRU replaces TCN in the classifier."""

    def __init__(self, num_classes: int = 2, embed_dim: int = 64,
                 num_heads: int = 4, common_seq_len: int = 128,
                 gru_hidden: int = 256, fc_dim: int = 128):
        super().__init__()
        self.eeg_extractor = FeatureExtractor(
            in_channels=4, kernel_sizes=(5, 11), num_resnet_blocks=9,
            embed_dim=embed_dim, out_seq_len=common_seq_len)
        self.ecg_extractor = FeatureExtractor(
            in_channels=3, kernel_sizes=(3, 9), num_resnet_blocks=8,
            embed_dim=embed_dim, out_seq_len=common_seq_len)
        self.fusion = ModalityFusionModule(embed_dim, num_heads,
                                            common_seq_len=common_seq_len)
        self.classifier = BiGRUClassifier(
            fused_dim=4 * embed_dim, gru_hidden=gru_hidden, fc_dim=fc_dim,
            num_classes=num_classes)

    def forward(self, eeg: torch.Tensor, ecg: torch.Tensor) -> torch.Tensor:
        eeg = eeg.transpose(1, 2)
        ecg = ecg.transpose(1, 2)
        eeg_feat = self.eeg_extractor(eeg)
        ecg_feat = self.ecg_extractor(ecg)
        fused = self.fusion(eeg_feat, ecg_feat)
        return self.classifier(fused)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #

ABLATION_REGISTRY = {
    "full":                 CognitiveLoadFusionModel,   # baseline
    "eeg_only":             EEGOnlyModel,
    "ecg_only":             ECGOnlyModel,
    "concat_no_attn":       ConcatNoAttnModel,
    "no_cross_attn":        NoCrossAttnModel,
    "tcn_to_bigru":         BiGRUModel,
    # A6 uses the full model but with training flags off
    "no_mixup_no_weights":  CognitiveLoadFusionModel,
}


def build_ablation_model(name: str, num_classes: int = 2) -> nn.Module:
    """Instantiate an ablation model by name."""
    if name not in ABLATION_REGISTRY:
        raise ValueError(f"Unknown ablation '{name}'. "
                         f"Options: {list(ABLATION_REGISTRY.keys())}")
    return ABLATION_REGISTRY[name](num_classes=num_classes)


def is_training_only_ablation(name: str) -> bool:
    """A6 doesn't change the model — it disables mixup and class weights."""
    return name == "no_mixup_no_weights"


def get_training_flags(name: str) -> dict:
    """Return training flag overrides for training-only ablations."""
    if name == "no_mixup_no_weights":
        return {"use_mixup": False, "use_class_weights": False}
    return {}


if __name__ == "__main__":
    # Parameter budget for the paper
    print(f"{'Ablation':<25s} {'Params':>12s}  Note")
    print("-" * 65)
    for name in ABLATION_REGISTRY:
        m = build_ablation_model(name, num_classes=2)
        n = sum(p.numel() for p in m.parameters())
        note = ""
        if name == "no_mixup_no_weights":
            note = "(training-only ablation)"
        print(f"  {name:<23s}  {n:>12,d}  {note}")
