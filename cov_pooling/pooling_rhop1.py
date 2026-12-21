"""Small RHOP on pre-spatial-convolution features, adapted from RiemCovariance.

Input [B,F,C,S]: F temporal filters, C electrodes, S time positions.
Statistics stay within each trial. No dataset-level mean or cached features.
Reuses the repository's spectral derivatives and iSICE without modifying them.
"""
import torch
from torch import nn
from torch.nn import functional as F
from cov_pooling import functional as spd
from cov_pooling.SICE import SICE


def sym(x):
    return (x + x.transpose(-1, -2)) * 0.5


def trace(x):
    return x.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]


def svec(x):
    i, j = torch.tril_indices(x.shape[-1], x.shape[-1], device=x.device)
    scale = torch.where(i == j, 1.0, 2.0 ** 0.5).to(x.dtype)
    return x[..., i, j] * scale


class SmallRHOP(nn.Module):
    def __init__(self, segments=5, k1=1, k2=1, fm_iterations=1,
                 jitter=1e-3, absolute_jitter=1e-6, matrix_dtype="double",
                 sice_iterations=3, sqrt_iterations=7, sparsity=0.07,
                 sice_lr=5.0):
        super().__init__()
        if min(segments, k1, k2, fm_iterations) < 1:
            raise ValueError("segments, k1, k2 and fm_iterations must be positive")
        if jitter <= 0 or absolute_jitter <= 0:
            raise ValueError("Regularization must be positive")
        if matrix_dtype not in ("float", "double"):
            raise ValueError("matrix_dtype must be float or double")
        if sice_iterations < 2 or sqrt_iterations < 2:
            raise ValueError("Use at least two iSICE and inverse-square-root iterations")
        self.segments, self.k1, self.k2 = segments, k1, k2
        self.fm_iterations = fm_iterations
        self.jitter, self.absolute_jitter = jitter, absolute_jitter
        self.matrix_dtype = torch.float64 if matrix_dtype == "double" else torch.float32
        self.first_dim = segments + k1
        self.tangent_dim = self.first_dim * (self.first_dim + 1) // 2
        self.spd_dim = self.tangent_dim + k2
        self.output_dim = self.spd_dim * (self.spd_dim + 1) // 2
        self.sice = SICE(iter_num=sice_iterations, sqrtm_iter_num=sqrt_iterations,
                         input_dim=self.spd_dim, is_vec=True,
                         sparsity_val=sparsity, sice_lrate=sice_lr)

    def quotient_embedding(self, z):
        # z: [B,F,T,C]. Estimate temporal covariance across electrodes.
        mu = z.mean(-1, keepdim=True)
        centered = z - mu
        cov = centered @ centered.transpose(-1, -2) / (z.shape[-1] - 1)
        eye = torch.eye(self.segments, device=z.device, dtype=z.dtype)
        cov = cov / trace(cov).clamp_min(self.absolute_jitter) + self.jitter * eye
        sd = cov.diagonal(dim1=-2, dim2=-1).sqrt().unsqueeze(-1)
        cor = sym(cov / (sd @ sd.transpose(-1, -2)))
        mu = mu * 0.01  # Match the supplied RHOP implementation.
        mean_block = mu.expand(*mu.shape[:-1], self.k1)
        identity = torch.eye(self.k1, device=z.device, dtype=z.dtype)
        identity = identity.expand(*z.shape[:2], self.k1, self.k1)
        upper = torch.cat((cor + self.k1 * (mu @ mu.transpose(-1, -2)), mean_block), -1)
        lower = torch.cat((mean_block.transpose(-1, -2), identity), -1)
        block = torch.cat((upper, lower), -2)
        chol = torch.linalg.cholesky(cor)
        logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        scale = torch.exp(-logdet / self.first_dim)[..., None, None]
        eye = torch.eye(self.first_dim, device=z.device, dtype=z.dtype)
        return sym(scale * block) + self.jitter * eye

    def riemannian_embedding(self, y):
        mean = spd.spd_mean_kracher_flow(y, None, self.fm_iterations, 1)
        sq, invsq = spd.sym_invsqrtm2.apply(sym(mean))
        centered = sq @ spd.sym_logm.apply(sym(invsq @ y @ invsq)) @ sq
        vectors = svec(sym(centered)).transpose(-1, -2)
        # Same uncentered tangent second moment as the supplied RHOP code.
        cov = sym(vectors @ vectors.transpose(-1, -2) / (y.shape[1] - 1))
        eye = torch.eye(self.tangent_dim, device=y.device, dtype=y.dtype)
        # Absolute floor also handles identical/constant filter descriptors.
        cov = cov + (self.jitter * trace(cov) + self.absolute_jitter) * eye
        factor = torch.linalg.cholesky(cov)
        mean_vector = svec(spd.sym_logm.apply(sym(mean))).transpose(-1, -2)
        mean_block = (0.1 * mean_vector).expand(-1, -1, self.k2)
        identity = torch.eye(self.k2, device=y.device, dtype=y.dtype)
        identity = identity.expand(y.shape[0], self.k2, self.k2)
        upper = torch.cat((factor, torch.zeros_like(mean_block)), -1)
        lower = torch.cat((mean_block.transpose(-1, -2), identity), -1)
        a = torch.cat((upper, lower), -2)
        g = sym(a @ a.transpose(-1, -2))
        # A further tiny diagonal floor protects the iSICE input.
        return g + self.absolute_jitter * torch.eye(self.spd_dim, device=y.device, dtype=y.dtype)

    def descriptor(self, features):
        if features.ndim != 4 or min(features.shape[1:3]) < 2:
            raise ValueError("RHOP expects [B,F,C,S], with F,C >= 2")
        if features.shape[-1] < self.segments:
            raise ValueError("More RHOP segments than temporal positions")
        # Disable autocast only for geometry; retain differentiability to conv1.
        with torch.autocast(device_type=features.device.type, enabled=False):
            z = F.adaptive_avg_pool2d(features.to(self.matrix_dtype),
                                     (features.shape[2], self.segments))
            y = self.quotient_embedding(z.transpose(-1, -2))
            return self.riemannian_embedding(y)

    def forward(self, features):
        with torch.autocast(device_type=features.device.type, enabled=False):
            g = self.descriptor(features)
            result = self.sice(g).flatten(1)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Non-finite RHOP/iSICE output; inspect data and numerical settings")
        return result.to(features.dtype)
