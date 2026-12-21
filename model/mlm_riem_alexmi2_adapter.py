import torch
import torch.nn as nn

from model.mlm import mlm_mask


class MIRepNetRiemannianAdapter(nn.Module):
    """
    Riemannian-guided adapter model, without final concat.

    Riemannian features generate a gate to modulate MIRepNet features.
    The final classifier uses only the guided MIRepNet feature.
    """

    def __init__(
        self,
        emb_size=256,
        depth=6,
        n_classes=2,
        riem_dim=136,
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

        # gate = 2 * sigmoid(W h_riem)
        # Zero init makes the initial gate exactly 1, so training starts
        # from the original MIRepNet representation.
        self.gate_proj = nn.Linear(emb_size, emb_size)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

        # No concat: input is emb_size, not emb_size * 2.
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(emb_size),
            nn.Dropout(fusion_dropout),
            nn.Linear(emb_size, n_classes),
        )

    def forward(self, x, riem_feat):
        h_mirep, _ = self.backbone(x)             # [B, emb_size]
        h_riem = self.riem_branch(riem_feat)      # [B, emb_size]

        gate = 2.0 * torch.sigmoid(self.gate_proj(h_riem))  # [B, emb_size]
        h_guided = h_mirep * gate                           # [B, emb_size]

        logits = self.fusion_head(h_guided)
        return h_guided, logits
