"""
Model architecture for "Efficient Modality Fusion Framework for Driver
Cognitive Load Classification" (Park, Wang, Jeong - ICTC 2025).

Enhanced with targeted improvements backed by published research:
  - InstanceNorm in early layers (IBN-Net, Pan et al., ECCV 2018)
  - Dilated convolutions in ResNet blocks (RDPNet, MDPI 2025)
  - Learnable positional encoding (Vaswani et al., NeurIPS 2017)
  - TCN replacing BiGRU (Bai et al., arXiv 2018)

Pipeline per modality (EEG, ECG):
    raw signal [B, C_in, T]
      -> parallel Conv1D (2 kernel sizes) -> concat -> SiLU
      -> stack of ResNet blocks w/ CBAM attention + cycling dilations
      -> adaptive pool to common temporal length
      -> project to embed_dim (64)

Fusion:
    EEG_feat, ECG_feat [B, T, 64]
      -> learnable positional encoding
      -> self-attention (per modality)
      -> bidirectional cross-attention (EEG<->ECG)
      -> concat [self_eeg, self_ecg, cross_eeg, cross_ecg] -> [B, T, 4*64]

Classification:
    fused -> TCN(hidden=128) -> concat w/ pooled attention feats
      -> FC(128) -> SiLU -> FC(num_classes)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #

class ParallelConv1D(nn.Module):
    """Two parallel Conv1D branches with different kernel sizes (short/long
    time window), concatenated channel-wise, followed by SiLU.
    Uses InstanceNorm for subject-invariant normalization (IBN-Net, ECCV 2018)."""

    def __init__(self, in_channels, out_channels, kernel_sizes):
        super().__init__()
        assert len(kernel_sizes) == 2, "paper uses exactly 2 kernel sizes per modality"
        branch_channels = out_channels // 2
        self.branches = nn.ModuleList([
            nn.Conv1d(in_channels, branch_channels, kernel_size=k,
                      padding=k // 2, bias=False)
            for k in kernel_sizes
        ])
        # InstanceNorm in early layers removes subject-specific style/bias
        self.bn = nn.InstanceNorm1d(branch_channels * 2, affine=True)
        self.act = nn.SiLU()

    def forward(self, x):
        # x: [B, C_in, T]
        feats = [branch(x) for branch in self.branches]
        out = torch.cat(feats, dim=1)  # [B, out_channels, T]
        return self.act(self.bn(out))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (channel + spatial/temporal)."""

    def __init__(self, channels, reduction=8, spatial_kernel=7):
        super().__init__()
        # Channel attention
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.mlp = nn.Sequential(
            nn.Conv1d(channels, channels // reduction, 1, bias=False),
            nn.SiLU(),
            nn.Conv1d(channels // reduction, channels, 1, bias=False),
        )
        # Spatial (temporal) attention
        self.spatial_conv = nn.Conv1d(2, 1, kernel_size=spatial_kernel,
                                       padding=spatial_kernel // 2, bias=False)

    def forward(self, x):
        # Channel attention
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        ch_att = torch.sigmoid(avg_out + max_out)
        x = x * ch_att

        # Temporal (spatial) attention
        avg_t = torch.mean(x, dim=1, keepdim=True)
        max_t, _ = torch.max(x, dim=1, keepdim=True)
        sp_att = torch.sigmoid(self.spatial_conv(torch.cat([avg_t, max_t], dim=1)))
        x = x * sp_att
        return x


class ResNetBlock(nn.Module):
    """1D residual block with CBAM attention.
    Supports dilated convolutions and configurable normalization (BN vs IN)."""

    def __init__(self, channels, kernel_size=3, dilation=1, use_instance_norm=False):
        super().__init__()
        # Compute padding for 'same' output length with dilation
        padding = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size,
                                padding=padding, dilation=dilation, bias=False)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size,
                                padding=padding, dilation=dilation, bias=False)
        # IBN-Net: InstanceNorm in early blocks, BatchNorm in deep blocks
        if use_instance_norm:
            self.bn1 = nn.InstanceNorm1d(channels, affine=True)
            self.bn2 = nn.InstanceNorm1d(channels, affine=True)
        else:
            self.bn1 = nn.BatchNorm1d(channels)
            self.bn2 = nn.BatchNorm1d(channels)
        self.act = nn.SiLU()
        self.cbam = CBAM(channels)

    def forward(self, x):
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.cbam(out)
        out = out + identity
        return self.act(out)


class FeatureExtractor(nn.Module):
    """Per-modality feature extractor: parallel conv -> N resnet blocks
    (with cycling dilations) -> adaptive pool to common length -> project
    to embed_dim."""

    def __init__(self, in_channels, kernel_sizes, num_resnet_blocks,
                 conv_out_channels=64, embed_dim=64, out_seq_len=128,
                 n_instance_norm_blocks=3):
        super().__init__()
        self.parallel_conv = ParallelConv1D(in_channels, conv_out_channels, kernel_sizes)

        # Cycling dilation rates for multi-scale receptive fields (RDPNet, MDPI 2025)
        dilation_cycle = [1, 2, 4, 8]
        dilations = [dilation_cycle[i % len(dilation_cycle)]
                     for i in range(num_resnet_blocks)]

        self.resnet_blocks = nn.Sequential(*[
            ResNetBlock(conv_out_channels, dilation=dilations[i],
                        use_instance_norm=(i < n_instance_norm_blocks))
            for i in range(num_resnet_blocks)
        ])
        self.out_seq_len = out_seq_len
        self.pool = nn.AdaptiveAvgPool1d(out_seq_len)
        self.proj = nn.Linear(conv_out_channels, embed_dim)

    def forward(self, x):
        # x: [B, C_in, T]
        x = self.parallel_conv(x)          # [B, conv_out_channels, T]
        x = self.resnet_blocks(x)          # [B, conv_out_channels, T]
        x = self.pool(x)                   # [B, conv_out_channels, out_seq_len]
        x = x.transpose(1, 2)              # [B, out_seq_len, conv_out_channels]
        x = self.proj(x)                   # [B, out_seq_len, embed_dim]
        return x


# --------------------------------------------------------------------------- #
# Attention / fusion
# --------------------------------------------------------------------------- #

class SelfAttentionBlock(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim, num_heads,
                                          dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        attn_out, _ = self.mha(x, x, x)
        return self.norm(x + attn_out)


class CrossAttentionBlock(nn.Module):
    """query modality attends to key/value modality."""

    def __init__(self, embed_dim=64, num_heads=4, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim, num_heads,
                                          dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, query_seq, kv_seq):
        attn_out, _ = self.mha(query_seq, kv_seq, kv_seq)
        return self.norm(query_seq + attn_out)


class ModalityFusionModule(nn.Module):
    """Self-attention per modality + bidirectional cross-attention,
    then concat all four representations.
    Includes learnable positional encoding (Vaswani et al., NeurIPS 2017)."""

    def __init__(self, embed_dim=64, num_heads=4, dropout=0.1,
                 common_seq_len=128):
        super().__init__()
        # Learnable positional encoding — essential for temporal ordering
        self.pos_embedding = nn.Parameter(
            torch.randn(1, common_seq_len, embed_dim) * 0.02)

        self.self_attn_eeg = SelfAttentionBlock(embed_dim, num_heads, dropout)
        self.self_attn_ecg = SelfAttentionBlock(embed_dim, num_heads, dropout)
        self.cross_eeg_to_ecg = CrossAttentionBlock(embed_dim, num_heads, dropout)
        self.cross_ecg_to_eeg = CrossAttentionBlock(embed_dim, num_heads, dropout)

    def forward(self, eeg_feat, ecg_feat):
        # Add positional encoding before attention
        eeg_feat = eeg_feat + self.pos_embedding
        ecg_feat = ecg_feat + self.pos_embedding

        eeg_self = self.self_attn_eeg(eeg_feat)
        ecg_self = self.self_attn_ecg(ecg_feat)

        eeg_cross = self.cross_eeg_to_ecg(eeg_self, ecg_self)  # EEG queries ECG
        ecg_cross = self.cross_ecg_to_eeg(ecg_self, eeg_self)  # ECG queries EEG

        fused = torch.cat([eeg_self, ecg_self, eeg_cross, ecg_cross], dim=-1)
        return fused  # [B, T, 4*embed_dim]


# --------------------------------------------------------------------------- #
# Temporal Convolutional Network (TCN)
# Replaces BiGRU — proven superior for sequence modeling
# (Bai et al., "An Empirical Evaluation of Generic Convolutional and
#  Recurrent Networks for Sequence Modeling", arXiv 2018, 5000+ citations)
# --------------------------------------------------------------------------- #

class TemporalBlock(nn.Module):
    """Single TCN block: dilated conv -> BN -> SiLU -> dropout -> residual."""

    def __init__(self, in_channels, out_channels, kernel_size=3,
                 dilation=1, dropout=0.1):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               padding=padding, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               padding=padding, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.residual = (nn.Conv1d(in_channels, out_channels, 1, bias=False)
                         if in_channels != out_channels else nn.Identity())

    def forward(self, x):
        # x: [B, C, T]
        out = self.act(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.dropout(out)
        return self.act(out + self.residual(x))


class TCN(nn.Module):
    """Temporal Convolutional Network with exponentially increasing dilations.
    Captures both local and long-range temporal dependencies."""

    def __init__(self, in_channels, out_channels, num_layers=4,
                 kernel_size=3, dropout=0.1):
        super().__init__()
        layers = []
        for i in range(num_layers):
            dilation = 2 ** i
            in_ch = in_channels if i == 0 else out_channels
            layers.append(TemporalBlock(in_ch, out_channels, kernel_size,
                                        dilation, dropout))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # x: [B, T, C] (batch_first) -> transpose for Conv1d
        x = x.transpose(1, 2)   # [B, C, T]
        x = self.network(x)     # [B, out_channels, T]
        x = x.transpose(1, 2)   # [B, T, out_channels]
        return x


# --------------------------------------------------------------------------- #
# Classifier
# --------------------------------------------------------------------------- #

class Classifier(nn.Module):
    def __init__(self, fused_dim, tcn_hidden=128, fc_dim=128,
                 num_classes=2, dropout=0.3):
        super().__init__()
        # TCN replaces BiGRU — output dim = tcn_hidden*2 to match
        # original BiGRU bidirectional output dimension
        tcn_out_dim = tcn_hidden * 2
        self.tcn = TCN(fused_dim, tcn_out_dim, num_layers=4,
                       kernel_size=3, dropout=0.1)

        # pooled attention features (mean over time of fused reps) get concatenated
        self.fc1 = nn.Linear(tcn_out_dim + fused_dim, fc_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(fc_dim, num_classes)

    def forward(self, fused):
        tcn_out = self.tcn(fused)              # [B, T, tcn_out_dim]
        tcn_pooled = tcn_out.mean(dim=1)       # [B, tcn_out_dim]
        attn_pooled = fused.mean(dim=1)        # [B, fused_dim]

        x = torch.cat([tcn_pooled, attn_pooled], dim=-1)
        x = self.act(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x)
        return logits


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #

class CognitiveLoadFusionModel(nn.Module):
    def __init__(self,
                 eeg_channels=4, ecg_channels=3,
                 eeg_kernels=(5, 11), ecg_kernels=(3, 9),
                 eeg_resnet_blocks=9, ecg_resnet_blocks=8,
                 embed_dim=64, num_heads=4, common_seq_len=128,
                 tcn_hidden=128, fc_dim=128, num_classes=2):
        super().__init__()
        self.eeg_extractor = FeatureExtractor(
            eeg_channels, eeg_kernels, eeg_resnet_blocks,
            embed_dim=embed_dim, out_seq_len=common_seq_len)
        self.ecg_extractor = FeatureExtractor(
            ecg_channels, ecg_kernels, ecg_resnet_blocks,
            embed_dim=embed_dim, out_seq_len=common_seq_len)

        self.fusion = ModalityFusionModule(embed_dim, num_heads,
                                           common_seq_len=common_seq_len)
        self.classifier = Classifier(fused_dim=4 * embed_dim,
                                      tcn_hidden=tcn_hidden, fc_dim=fc_dim,
                                      num_classes=num_classes)

    def forward(self, eeg, ecg):
        # eeg: [B, T_eeg, C_eeg]  ecg: [B, T_ecg, C_ecg]  (raw signals, batch_first)
        eeg = eeg.transpose(1, 2)  # -> [B, C_eeg, T_eeg] for Conv1d
        ecg = ecg.transpose(1, 2)

        eeg_feat = self.eeg_extractor(eeg)  # [B, common_seq_len, embed_dim]
        ecg_feat = self.ecg_extractor(ecg)  # [B, common_seq_len, embed_dim]

        fused = self.fusion(eeg_feat, ecg_feat)  # [B, common_seq_len, 4*embed_dim]
        logits = self.classifier(fused)          # [B, num_classes]
        return logits


if __name__ == "__main__":
    # quick smoke test
    model = CognitiveLoadFusionModel(num_classes=2)
    eeg = torch.randn(4, 2560, 4)   # 10s @ 256Hz, 4 channels
    ecg = torch.randn(4, 5120, 3)   # 10s @ 512Hz, 3 channels
    out = model(eeg, ecg)
    print("Output shape:", out.shape)  # expect [4, 2]
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {n_params:,}")
