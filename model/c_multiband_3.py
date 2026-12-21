import torch
import torch.nn as nn


class MultiBandMIRepNet(nn.Module):
    def __init__(self, backbone, num_bands=5):
        super().__init__()
        self.backbone = backbone
        self.band_logits_weight = nn.Parameter(torch.ones(num_bands))

    def _get_logits(self, output):
        # 兼容 backbone 返回 logits 或 (feature, logits)
        if isinstance(output, tuple):
            return output[-1]
        return output

    def forward(self, x):
        """
        x: [B, F, C, T]
        """
        if x.dim() == 3:
            # 兼容原始输入 [B, C, T]
            return self.backbone(x)

        B, F, C, T = x.shape

        # 把频段维度合并进 batch，避免 for 循环跑 F 次
        x = x.reshape(B * F, C, T)

        out = self.backbone(x)
        logits = self._get_logits(out)          # [B*F, num_classes]
        logits = logits.reshape(B, F, -1)       # [B, F, num_classes]

        weights = torch.softmax(self.band_logits_weight, dim=0)  # [F]
        fused_logits = (logits * weights[None, :, None]).sum(dim=1)

        # 返回形式保持和原 MIRepNet 兼容
        return None, fused_logits
