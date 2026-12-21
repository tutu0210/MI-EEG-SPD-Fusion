import torch
import torch.nn as nn

from model.mlm import mlm_mask


class MIRepNetRiemannianConcat(nn.Module):
    """
    Dual-branch model:
    1) MIRepNet branch: EEG -> MIRepNet pooled feature, shape [B, emb_size]
    2) Riemannian branch: offline riem feature -> MLP feature, shape [B, emb_size]
    Fusion: concat([MIRepNet feature, Riemannian feature]) -> classifier

    For AlexMI 16 channels:
        riem_dim = 16 * 17 // 2 = 136
    """
    def __init__(
        self,
        emb_size=256,
        depth=6,
        n_classes=2,
        riem_dim=1035,
        pretrain=None,
        freeze_backbone=False,
        riem_dropout=0.3,
        fusion_dropout=0.5,
    ):
        super().__init__()

        self.backbone = mlm_mask(
            emb_size=emb_size,
            depth=depth,
            n_classes=n_classes,
            pretrain=pretrain,
            pretrainmode=False,
        )

        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if "embedding" in name or "transformer" in name:
                    param.requires_grad = False

        self.riem_branch = nn.Sequential(
            nn.Linear(riem_dim, 256),
            nn.BatchNorm1d(256),
            nn.ELU(),
            nn.Dropout(riem_dropout),
            nn.Linear(256, emb_size),
            nn.BatchNorm1d(emb_size),
            nn.ELU(),
        )

        self.fusion_head = nn.Sequential(
            nn.LayerNorm(emb_size * 2),
            nn.Dropout(fusion_dropout),
            nn.Linear(emb_size * 2, n_classes),
        )

    def forward(self, x, riem_feat):
        """
        x:         [B, 45, T] after EA + channel-template interpolation
        riem_feat: [B, 136] offline Riemannian features from original 16 channels
        """
        h_mirep, _ = self.backbone(x)
        h_riem = self.riem_branch(riem_feat)

        h = torch.cat([h_mirep, h_riem], dim=1)
        logits = self.fusion_head(h)

        # Keep the original train/validate interface: return feature, logits.
        return h, logits
