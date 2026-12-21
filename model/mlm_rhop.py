import torch
import torch.nn as nn

from model.mlm_1 import mlm_mask
from cov_pooling.RiemCovariance import RiemCovariance
from cov_pooling.SICE import SICE


class MIRepNetRHOP(nn.Module):
    def __init__(
        self,
        emb_size=256,
        depth=6,
        n_classes=3,
        pretrain=None,
        rhop_win=4,
        rhop_stride=2,
        k1=1,
        k2=3,
        sice_iter_num=3,
        sqrtm_iter_num=7,
        sparsity_val=0.07,
        sice_lrate=5.0,
    ):
        super().__init__()

        self.backbone = mlm_mask(
            emb_size=emb_size,
            depth=depth,
            n_classes=n_classes,
            pretrainmode=False,
            pretrain=None,  # 这里先不要让 mlm.py 自己 load
        )

        if pretrain is not None:
            self._load_backbone_pretrained(pretrain)



        self.rhop_win = rhop_win
        self.rhop_stride = rhop_stride

        self.riem = RiemCovariance(
            remove_mean=True,
            dimension_reduction=None,
            trace_normalization=True,
            corr=True,
            k1=k1,
            k2=k2,
            c=1,
            t=rhop_win,
        )

        q_dim = (rhop_win + k1) * (rhop_win + k1 + 1) // 2
        spd_dim = q_dim + k2
        rhop_dim = spd_dim * (spd_dim + 1) // 2

        self.sice = SICE(
            iter_num=sice_iter_num,
            sqrtm_iter_num=sqrtm_iter_num,
            is_sqrt=True,
            is_vec=True,
            input_dim=spd_dim,
            dimension_reduction=None,
            sparsity_val=sparsity_val,
            sice_lrate=sice_lrate,
        )

        self.clshead = nn.Linear(emb_size + rhop_dim, n_classes)

    def _load_backbone_pretrained(self, pretrained_path):
        pretrained_dict = torch.load(pretrained_path, map_location='cpu')
        model_dict = self.backbone.state_dict()

        pretrained_dict = {
            k: v for k, v in pretrained_dict.items()
            if k in model_dict and v.shape == model_dict[k].shape
        }

        model_dict.update(pretrained_dict)
        self.backbone.load_state_dict(model_dict, strict=True)

        print(f"[MIRepNetRHOP] Loaded {len(pretrained_dict)}/{len(model_dict)} parameters from pretrained model")

    def _make_token_windows(self, tokens):
        """
        tokens: [B, H, D]
        return: [B, N, T, D]
        """
        B, H, D = tokens.shape

        if H < self.rhop_win + self.rhop_stride:
            pad_len = self.rhop_win + self.rhop_stride - H
            pad = tokens[:, -1:, :].expand(B, pad_len, D)
            tokens = torch.cat([tokens, pad], dim=1)

        windows = tokens.unfold(
            dimension=1,
            size=self.rhop_win,
            step=self.rhop_stride,
        )  # [B, N, D, T]

        windows = windows.permute(0, 1, 3, 2).contiguous()  # [B, N, T, D]
        return windows

    def forward(self, x):
        original_x = self.backbone.embedding(x)          # [B, H, D]
        tokens = self.backbone.transformer(original_x)   # [B, H, D]

        v = tokens.mean(dim=1)                           # [B, D]

        windows = self._make_token_windows(tokens)       # [B, N, T, D]

        device_type = "cuda" if windows.is_cuda else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            y = self.riem._q_gaussian_embedding(windows.float())
            G = self.riem.riem_gaussian_embedding(y.float())
            g = self.sice(G.float()).flatten(1)

        g = g.to(v.dtype)

        fused = torch.cat([v, g], dim=1)
        logits = self.clshead(fused)

        return fused, logits
