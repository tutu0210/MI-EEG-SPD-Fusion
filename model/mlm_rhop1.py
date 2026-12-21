"""MIRepNet main path + RHOP tapped immediately after shared temporal conv1."""
from collections.abc import Mapping
import torch
from torch import nn
from torch.nn import functional as F
from model.mlm import mlm_mask
from cov_pooling.pooling_rhop1 import SmallRHOP


class SingletonSafeBatchNorm1d(nn.BatchNorm1d):
    """Use running statistics for a singleton training tail; never drop trials."""
    def forward(self, x):
        if self.training and x.shape[0] == 1:
            return F.batch_norm(x, self.running_mean, self.running_var,
                                self.weight, self.bias, False, 0.0, self.eps)
        return super().forward(x)


class MIRepNetRHOP1(nn.Module):
    def __init__(self, emb_size=256, depth=6, n_classes=3, pretrain=None,
                 segments=5, k1=1, k2=1, fm_iterations=1, matrix_dtype="double",
                 sice_iterations=3, sqrt_iterations=7, sparsity=0.07, sice_lr=5.0):
        super().__init__()
        if emb_size % 8:
            raise ValueError("emb_size must be divisible by 8 attention heads")
        self.backbone = mlm_mask(emb_size=emb_size, depth=depth,
                                 n_classes=n_classes, pretrain=None, pretrainmode=False)
        self.pretrain_report = {"path": None, "loaded_tensors": 0}
        if pretrain is not None:
            self.load_backbone(pretrain)
        # These original components are not part of the feature path.
        self.backbone.clshead = nn.Identity()
        self.backbone.embedding.chan_embed.requires_grad_(False)
        self.rhop = SmallRHOP(segments, k1, k2, fm_iterations,
                              matrix_dtype=matrix_dtype, sice_iterations=sice_iterations,
                              sqrt_iterations=sqrt_iterations, sparsity=sparsity, sice_lr=sice_lr)
        self.rhop_projection = nn.Sequential(
            nn.Linear(self.rhop.output_dim, 256), SingletonSafeBatchNorm1d(256),
            nn.ELU(), nn.Dropout(0.3), nn.Linear(256, emb_size),
            SingletonSafeBatchNorm1d(emb_size), nn.ELU())
        self.fusion_head = nn.Sequential(nn.LayerNorm(2 * emb_size), nn.Dropout(0.5),
                                          nn.Linear(2 * emb_size, n_classes))

    def load_backbone(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("state_dict", "model_state_dict", "model"):
            if isinstance(checkpoint, Mapping) and key in checkpoint and isinstance(checkpoint[key], Mapping):
                checkpoint = checkpoint[key]
                break
        if not isinstance(checkpoint, Mapping):
            raise ValueError("Expected a state-dict checkpoint")
        current = self.backbone.state_dict()
        selected = {}
        for name, tensor in checkpoint.items():
            if name.startswith("module."):
                name = name[7:]
            if name.startswith("backbone."):
                name = name[9:]
            if name.startswith("clshead."):
                continue  # Always train a fresh fusion head for this task.
            if name in current and torch.is_tensor(tensor) and tensor.shape == current[name].shape:
                selected[name] = tensor
        required = [name for name in current if
                    (name.startswith("embedding.") and not name.startswith("embedding.chan_embed."))
                    or name.startswith("transformer.")]
        missing = [name for name in required if name not in selected]
        if missing:
            raise ValueError(f"Pretrained backbone is incomplete/incompatible: {missing[:12]}")
        self.backbone.load_state_dict(selected, strict=False)
        self.pretrain_report = {"path": str(path), "loaded_tensors": len(selected),
                                "required_tensors": len(required), "missing_required": missing}

    def deep_features(self, x):
        if x.ndim != 3 or x.shape[1] != 45 or x.shape[2] < 99:
            raise ValueError("Expected [B,45,T], with T >= 99")
        e = self.backbone.embedding
        shared = e.conv1(x.unsqueeze(1))
        # Exactly the original embedding after conv1; shared is not detached.
        z = e.conv2(shared)
        z = e.bn(z)
        z = e.elu(z)
        z = e.pool(z)
        z = e.dropout(z)
        tokens = self.backbone.transformer(e.projection(z))
        return tokens.mean(1), shared

    def forward(self, x):
        deep, shared = self.deep_features(x)
        geometric = self.rhop_projection(self.rhop(shared))
        fused = torch.cat((deep, geometric), dim=1)
        return fused, self.fusion_head(fused)
