import torch
import torch.nn as nn

from model.mlm import mlm_mask


class MIRepNetRiemCrossSubjectConcat(nn.Module):
    """
    EEG deep branch:
        EEG 45 channels -> MIRepNet -> h_deep

    Riem branch:
        original-channel riem feature, 210 dim -> LayerNorm MLP -> h_riem

    Fusion:
        concat(h_deep, h_riem) -> classifier
    """

    def __init__(
        self,
        emb_size=256,
        depth=6,
        n_classes=3,
        riem_dim=210,
        pretrain=None,
        freeze_backbone=False,
        dropout=0.5,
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
            nn.LayerNorm(riem_dim),
            nn.Linear(riem_dim, 256),
            nn.ELU(),
            nn.Dropout(0.3),

            nn.LayerNorm(256),
            nn.Linear(256, emb_size),
            nn.ELU(),
            nn.Dropout(0.3),

            nn.LayerNorm(emb_size),
        )

        self.fusion_head = nn.Sequential(
            nn.LayerNorm(emb_size * 2),
            nn.Dropout(dropout),
            nn.Linear(emb_size * 2, n_classes),
        )

    def forward(self, x, riem_feat):
        """
        x: [B, 45, T]
        riem_feat: [B, 210]
        """

        h_deep, _ = self.backbone(x)
        h_riem = self.riem_branch(riem_feat)

        h = torch.cat([h_deep, h_riem], dim=1)
        logits = self.fusion_head(h)

        return h, logits
