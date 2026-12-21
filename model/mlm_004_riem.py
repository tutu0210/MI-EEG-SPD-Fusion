import torch
import torch.nn as nn
import torch.nn.functional as F

from model.mlm import mlm_mask



class MIRepNetRiemannianConcat(nn.Module):
    def __init__(
        self,
        emb_size=128,
        depth=6,
        n_classes=2,
        riem_dim=6,
        pretrain=None,
        freeze_backbone=False
    ):
        """
        x: [B, 45, T]
        riem_feat: [B, riem_dim]
        BNCI2014004: riem_dim = 6
        3ClassMI: riem_dim = 210
        """

        super().__init__()

        # 原始 MIRepNet，保持 mean pooling 不变
        self.backbone = mlm_mask(
            emb_size=emb_size,
            depth=depth,
            n_classes=n_classes,
            pretrain=pretrain,
            pretrainmode=False
        )

        # 可选：冻结 MIRepNet 主干，先不建议冻结
        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if "embedding" in name or "transformer" in name:
                    param.requires_grad = False

        # 黎曼特征分支：210 -> 128
        self.riem_branch = nn.Sequential(
            nn.Linear(riem_dim, 256),
            nn.BatchNorm1d(256),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(256, emb_size),
            nn.BatchNorm1d(emb_size),
            nn.ELU()
        )

        # 融合分类头：128 + 128 -> 3
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(emb_size * 2),
            nn.Dropout(0.5),
            nn.Linear(emb_size * 2, n_classes)
        )

    def forward(self, x, riem_feat):
        """
        x: [B, 45, T]
        riem_feat: [B, 210]
        """

        # 原始 MIRepNet forward 返回 pooled, cls_output
        h_deep, _ = self.backbone(x)

        h_riem = self.riem_branch(riem_feat)

        h = torch.cat([h_deep, h_riem], dim=1)

        logits = self.fusion_head(h)

        # 为了兼容你原来的训练代码，仍然返回 feature, logits
        return h, logits
