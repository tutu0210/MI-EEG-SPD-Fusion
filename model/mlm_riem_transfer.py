import torch
import torch.nn as nn

from model.mlm import mlm_mask


class MIRepNetRiemTransfer(nn.Module):
    """
    Cross-dataset dual-feature transfer model.

    EEG branch:
        x -> MIRepNet encoder -> h_deep [B, emb_size]

    Riemannian branch:
        riem_feat_45 [B, 1035] -> Riem MLP -> h_riem [B, emb_size]

    Fusion:
        concat(h_deep, h_riem) -> h_fuse [B, emb_size*2]
        h_fuse -> classifier

    Source stage:
        classifier: 512 -> num_classes_A

    Target stage:
        discard source classifier
        replace with classifier: 512 -> num_classes_B
    """

    def __init__(
        self,
        emb_size=256,
        depth=6,
        n_classes=3,
        riem_dim=1035,
        pretrain=None,
        freeze_backbone=False,
        riem_dropout=0.3,
        fusion_dropout=0.5,
    ):
        super().__init__()

        self.emb_size = emb_size
        self.riem_dim = riem_dim
        self.n_classes = n_classes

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

        self.fusion_norm = nn.LayerNorm(emb_size * 2)
        self.fusion_dropout = nn.Dropout(fusion_dropout)

        self.classifier = nn.Linear(emb_size * 2, n_classes)

    def extract_features(self, x, riem_feat):
        """
        x:
            [B, 45, T], after EA and channel-template interpolation

        riem_feat:
            [B, 1035], 45-channel template log-Euclidean covariance features

        return:
            h_fuse [B, 512] if emb_size=256
        """
        h_deep, _ = self.backbone(x)
        h_riem = self.riem_branch(riem_feat)

        h_fuse = torch.cat([h_deep, h_riem], dim=1)
        h_fuse = self.fusion_norm(h_fuse)
        h_fuse = self.fusion_dropout(h_fuse)

        return h_fuse

    def forward(self, x, riem_feat):
        h_fuse = self.extract_features(x, riem_feat)
        logits = self.classifier(h_fuse)
        return h_fuse, logits
