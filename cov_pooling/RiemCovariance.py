"""Author: Chen Hu"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from cov_pooling import functional

def lower_triangle(x):
    """Vectorize a symmetric matrix with sqrt(2)-scaled off-diagonals."""

    C = x.shape[-1]
    lower_triangle_without_diagonal = torch.tril(x, diagonal=-1)
    scaled_lower_triangle_without_diagonal = (2.0 ** 0.5) * lower_triangle_without_diagonal
    diagonals = torch.diagonal(x, dim1=-2, dim2=-1)
    diagonal_matrix = torch.diag_embed(diagonals)
    lower_triangle_matrix = scaled_lower_triangle_without_diagonal + diagonal_matrix
    rows, cols = torch.tril_indices(C, C)
    return lower_triangle_matrix[..., rows, cols]


class RiemCovariance(nn.Module):
    """
    RIEMANNIAN HIGH-ORDER POOLING CORE.

    This module turns token features into geometry-aware SPD descriptors in two stages:
    1) Quotient Gaussian embedding at token level:
       - compute token-wise mean and covariance,
       - normalize covariance to correlation form (scale-invariant),
       - jointly encode mean + second-order structure into an SPD block.
    2) Riemannian Gaussian embedding across tokens:
       - estimate manifold mean on SPD space,
       - build tangent-space covariance of token descriptors,
       - re-embed mean/covariance into a final SPD representation.

    Expected input in forward:
    - x: [B, C*T, L], where C is channel groups, T is temporal segments, L is token length.
    Output:
    - SPD descriptor used by downstream covariance-based classifier heads.
    """
    def __init__(self, remove_mean=True, 
                 dimension_reduction=None, 
                 trace_normalization=True, 
                 corr=True,
                 k1=1,
                 k2=3, 
                 c=23, 
                 t=10):

        super(RiemCovariance, self).__init__()
        self.remove_mean = remove_mean
        self.dr = dimension_reduction
        self.trace_normalization = trace_normalization
        self.W = torch.nn.Parameter(torch.zeros(int(t + k1), int(t + k1)))
        self.corr = corr
        self.k1 = k1
        self.k2 = k2
        self.c = c
        self.t = t
        if self.dr is not None:
            self.dr_block = nn.Sequential(
                nn.Linear(t, dimension_reduction)
                # nn.LayerNorm(input_dim),
            )

    @staticmethod
    def _tr_norm(x):
        """Trace normalization to reduce scale variance between SPD matrices."""
        trace = x.diagonal(offset=0, dim1=-1, dim2=-2).sum(-1, keepdim=True).unsqueeze(-1)
        return x / trace

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _sym_log(self, x):
        return functional.sym_logm.apply(x)


    def _q_gaussian_embedding(self, x):
        """
        Build token-level quotient Gaussian embeddings.

        Steps:
        - estimate token mean/covariance,
        - stabilize covariance and map to correlation matrix,
        - append a mean block to form an SPD embedding that jointly carries
          first-order and second-order statistics.
        """
        b, c, t, l = x.shape
        x_mean = x.mean(-1, keepdim=True)
        x_center = x - x_mean
        cov = x_center @ x_center.transpose(-1, -2) / (l - 1)
        # Scale the mean term to keep it from overwhelming second-order structure.
        # This keeps the joint mean/covariance embedding numerically stable.
        x_mean = 1e-2 * x_mean
        mu_mu_t = x_mean @ x_mean.transpose(-1, -2)
        if self.trace_normalization:
            cov = self._tr_norm(cov) + (1e-3 * torch.eye(t, device=x.device, dtype=x.dtype))
        cor = self.cov2corr(cov)
        # cor = cov
        if self.k1 == 0:
            return cor

        if self.k1 > 0: # gaussian embedding]
            det_cor = torch.linalg.det(cor).pow(-1/ (self.k1+cor.shape[-1])).unsqueeze(-1).unsqueeze(-1)
            eye = torch.eye(self.k1, device=x.device, dtype=x.dtype).expand(b, c, self.k1, self.k1)
            mean_block = x_mean.expand(-1, -1, -1, self.k1)
            upper = torch.cat([cor + mu_mu_t * self.k1, mean_block], dim=-1)
            lower = torch.cat([mean_block.transpose(-1, -2), eye], dim=-1)
            gaussian = torch.cat([upper, lower], dim=-2)  # Final shape: (b, c, t+k, t+k)
            # if self.trace_normalization:
            #     gaussian = self._tr_norm(gaussian) + (1e-3 * torch.eye(t+self.k1, device=x.device, dtype=x.dtype))
            gaussian = det_cor * gaussian + (1e-3 * torch.eye(t + self.k1, device=x.device, dtype=x.dtype))
            return gaussian

    @staticmethod
    def aim_transport_via_identity(x, a, b):
        """Parallel transport from tangent space at a to tangent space at b."""
        b_sq_a_inv_sq = functional.sym_sqrtm.apply(b) @ functional.sym_invsqrtm.apply(a)
        return b_sq_a_inv_sq @ x @ b_sq_a_inv_sq.transpose(-1, -2)

    @staticmethod
    def aim_log_map(x, u):
        """Affine-invariant log map: map SPD point u to tangent space at x."""
        sqrt_x, inv_sqrt_x = functional.sym_invsqrtm2.apply(x)
        return sqrt_x @ functional.sym_logm.apply(inv_sqrt_x @ u @ inv_sqrt_x) @ sqrt_x

    def riem_gaussian_embedding(self, x):
        """
        Aggregate token SPD descriptors via a Riemannian Gaussian representation.

        - Compute manifold mean (Frechet/Karcher style).
        - Map descriptors to tangent space at the mean.
        - Estimate tangent covariance and stabilize it for Cholesky.
        - Reconstruct an SPD block combining covariance factor + mean term.
        """
        *shape, _, _ = x.shape
        # W_pt = functional.sym_expm.apply(functional.ensure_sym(self.W))
        x_mean = functional.spd_mean_kracher_flow(x, None, 1, 1)

        # x_center = self.aim_transport_via_identity(self.aim_log_map(x_mean, x), x_mean, W_pt)
        x_center = self.aim_log_map(x_mean, x)

        x_center = lower_triangle(x_center).transpose(-1, -2)
        cov = x_center @ x_center.transpose(-1, -2) / (shape[-1] - 1)
        # det_cov = torch.linalg.det(cov).pow()
        x_mean = lower_triangle(self._sym_log(x_mean)).transpose(-1, -2) #.squeeze(-1)

        if self.k2 == 0:
            if self.trace_normalization:
                cov = self._tr_norm(cov) + 1e-3 * torch.eye(cov.shape[-1], device=x.device, dtype=x.dtype)
            return cov
        trace = cov.diagonal(offset=0, dim1=-1, dim2=-2).sum(-1, keepdim=True).unsqueeze(-1)
        # print(trace.max(), trace.min())
        # if self.trace_normalization:
        #     cov = self._tr_norm(cov) + 1e-3 * torch.eye(cov.shape[-1], device=x.device, dtype=x.dtype)
        # Add trace-scaled jitter to enforce strict positive-definiteness.
        # This makes Cholesky factorization more robust when eigenvalues are tiny.
        cov = cov + 1e-3 * trace * torch.eye(cov.shape[-1], device=x.device, dtype=x.dtype)

        L = torch.linalg.cholesky(cov.to(torch.float))

        # gaussian embedding
        eye = torch.eye(self.k2, device=L.device, dtype=L.dtype).expand(*shape[:-1], self.k2, self.k2)
        mean_block = x_mean.expand(-1, -1, self.k2) * 0.1  # (b, C, k2)
        upper = torch.cat([L, torch.zeros_like(mean_block)], dim=-1)  # (..., C, C+k2)
        lower = torch.cat([mean_block.transpose(-1, -2), eye], dim=-1)  # (..., k, t+k)
        riem_gaussian = torch.cat([upper, lower], dim=-2)  # Final shape: (b, c, t+k2, t+k2)
        riem_gaussian = riem_gaussian @ riem_gaussian.transpose(-1, -2)
        return riem_gaussian

    @staticmethod
    def cov2corr(x):
        """Convert covariance matrix to correlation matrix (unit variance scaling)."""
        std = x.diagonal(offset=0, dim1=-1, dim2=-2).sqrt().unsqueeze(-1)
        return x / (std @ std.transpose(-1,-2))

    def forward(self, x):
        """
        Reorder tokens -> optional dimension reduction -> token quotient embedding
        -> manifold Gaussian embedding -> final SPD descriptor.
        """

        x = rearrange(x, 'B (C T) L -> B L T C', C=self.c, T=self.t)
        if self.dr is not None:
            x = self.dr_block(x.transpose(-1, -2)).transpose(-1, -2)
        x = self._q_gaussian_embedding(x) # [bs, c, t, l] to [bs, c, t, t]
        # [bs, c, t, t] to [bs, c1, c1]
        with torch.amp.autocast('cuda', enabled=False):
            x = self.riem_gaussian_embedding(x.to(torch.float))
        return x
