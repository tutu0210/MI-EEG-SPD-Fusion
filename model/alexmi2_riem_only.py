import torch
import torch.nn as nn


class RiemannianOnlyNet(nn.Module):
    def __init__(self, riem_dim=136, n_classes=2):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(riem_dim, 256),
            nn.BatchNorm1d(256),
            nn.ELU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ELU(),
            nn.Dropout(0.3),

            nn.Linear(128, n_classes)
        )

    def forward(self, data, riem_feat):
        """
        data: 这里不用，只是为了兼容原来的 train/validate 写法
        riem_feat: [B, 136]
        """
        logits = self.net(riem_feat)

        # 保持和 MIRepNet 代码一致：return feature, logits
        return riem_feat, logits
