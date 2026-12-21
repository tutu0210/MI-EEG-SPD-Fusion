import torch
import torch.nn as nn
import torch.nn.functional as F

from model.mlm import mlm_mask
class MIRepNetRiemannianConcat(nn.Module):
    def __init__(
        self,
        emb_size=128,
        depth=6,
        n_classes=3,
        riem_dim=210,
        pretrain=None,
        freeze_backbone=False
    ):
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

# class MIRepNetRiemannianGatedResidual(nn.Module):
#     """
#     MIRepNet-RGF / RCF:
#     Riemannian-Guided Gated Residual Fusion.
#
#     Deep branch:
#         EEG -> MIRepNet backbone -> h_deep
#
#     Riemannian branch:
#         offline riem feature -> MLP -> h_riem
#
#     Fusion:
#         gate = sigmoid(W [h_deep ; h_riem])
#         h_fused = h_deep + gate * h_riem
#     """
#
#     def __init__(
#         self,
#         emb_size=256,
#         depth=6,
#         n_classes=3,
#         riem_dim=210,
#         pretrain=None,
#         freeze_backbone=False,
#         dropout=0.5
#     ):
#         super().__init__()
#
#         self.emb_size = emb_size
#         self.riem_dim = riem_dim
#
#         # MIRepNet backbone
#         self.backbone = mlm_mask(
#             emb_size=emb_size,
#             depth=depth,
#             n_classes=n_classes,
#             pretrain=pretrain,
#             pretrainmode=False
#         )
#
#         # 可选冻结 MIRepNet 主干
#         if freeze_backbone:
#             for name, param in self.backbone.named_parameters():
#                 if "embedding" in name or "transformer" in name:
#                     param.requires_grad = False
#
#         # Riemannian branch: 210 -> 256
#         # 这里用 LayerNorm，比 BatchNorm 在小 batch 下更稳
#         self.riem_branch = nn.Sequential(
#             nn.Linear(riem_dim, 256),
#             nn.LayerNorm(256),
#             nn.ELU(),
#             nn.Dropout(0.3),
#
#             nn.Linear(256, emb_size),
#             nn.LayerNorm(emb_size),
#             nn.ELU()
#         )
#
#         # gate 生成器：根据 deep 和 riem 两个特征动态生成门控权重
#         self.gate = nn.Sequential(
#             nn.Linear(emb_size * 2, emb_size),
#             nn.Sigmoid()
#         )
#
#         # 融合后的分类头：emb_size -> n_classes
#         self.fused_norm = nn.LayerNorm(emb_size)
#         self.classifier = nn.Sequential(
#             nn.Dropout(dropout),
#             nn.Linear(emb_size, n_classes)
#         )
#
#     def forward(self, x, riem_feat):
#         """
#         x: [B, 45, T]
#         riem_feat: [B, 210] for 3ClassMI
#         """
#
#         if riem_feat.dim() != 2:
#             raise ValueError(
#                 f"Expected riem_feat shape [B, {self.riem_dim}], "
#                 f"but got {riem_feat.shape}"
#             )
#
#         if riem_feat.shape[1] != self.riem_dim:
#             raise ValueError(
#                 f"Riemannian feature dim mismatch: "
#                 f"expected {self.riem_dim}, got {riem_feat.shape[1]}"
#             )
#
#         # MIRepNet feature
#         h_deep, _ = self.backbone(x)
#
#         # Riemannian feature
#         h_riem = self.riem_branch(riem_feat)
#
#         # Gated residual fusion
#         gate = self.gate(torch.cat([h_deep, h_riem], dim=1))
#
#         # 核心：不是 concat，而是黎曼特征作为残差修正项
#         h_fused = h_deep + gate * h_riem
#         h_fused = self.fused_norm(h_fused)
#
#         logits = self.classifier(h_fused)
#
#         # 保持和原训练代码兼容：return feature, logits
#         return h_fused, logits

class MIRepNetRiemannianGatedResidual(nn.Module):
    def __init__(
        self,
        emb_size=256,
        depth=6,
        n_classes=3,
        riem_dim=210,
        pretrain=None,
        freeze_backbone=False,
        dropout=0.5,
        alpha_init=0.0
    ):
        super().__init__()

        self.backbone = mlm_mask(
            emb_size=emb_size,
            depth=depth,
            n_classes=n_classes,
            pretrain=pretrain,
            pretrainmode=False
        )

        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if "embedding" in name or "transformer" in name:
                    param.requires_grad = False

        # 建议不用 BatchNorm，少样本下 LayerNorm 更稳
        self.riem_branch = nn.Sequential(
            nn.Linear(riem_dim, emb_size),
            nn.LayerNorm(emb_size),
            nn.ELU(),
            nn.Dropout(0.3),

            nn.Linear(emb_size, emb_size),
            nn.LayerNorm(emb_size),
            nn.ELU()
        )

        # gate 控制每个维度引入多少 riem 信息
        self.gate = nn.Sequential(
            nn.Linear(emb_size * 2, emb_size),
            nn.Sigmoid()
        )

        self.norm = nn.LayerNorm(emb_size)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(emb_size, n_classes)
        )

        # 关键：保守残差系数，初始为 0 表示一开始完全退化为 MIRepNet 表示
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, x, riem_feat):
        """
        x: [B, 45, T]
        riem_feat: [B, 210]
        """
        h_deep, _ = self.backbone(x)
        h_riem = self.riem_branch(riem_feat)

        gate = self.gate(torch.cat([h_deep, h_riem], dim=1))

        # 保守门控残差：先不破坏 MIRepNet 表示
        h = h_deep + self.alpha * gate * h_riem
        h = self.norm(h)

        logits = self.classifier(h)

        return h, logits

