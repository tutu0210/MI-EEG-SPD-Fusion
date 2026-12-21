import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import numpy as np


class Covariance(nn.Module):
    def __init__(self, remove_mean=True, dimension_reduction=None, input_dim=2048, trace_normalization=True, corr=True):
        super(Covariance, self).__init__()
        self.remove_mean = remove_mean
        self.dr = dimension_reduction
        self.trace_normalization = trace_normalization
        self.corr = corr
        if self.dr is not None:
            self.conv_dr_block = nn.Sequential(
                nn.Conv2d(input_dim, self.dr, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(self.dr),
                nn.ReLU(inplace=True)
            )
        self._init_weight()

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    @staticmethod
    def _remove_mean(x):
        _mean = F.adaptive_avg_pool1d(x, 1)
        x = x - _mean
        return x

    def _cov(self, x):
        cov = (1. / (x.shape[-1] - 1)) * (x.bmm(x.transpose(1, 2)))
        if self.trace_normalization:
            cov /= cov.diagonal(offset=0, dim1=-1, dim2=-2).sum(-1).unsqueeze(-1).unsqueeze(-1)
            cov = cov + (1e-5 * torch.eye(cov.shape[-1], device=x.device))
        return cov

    @staticmethod
    def _corr(x):
        std = x.diagonal(offset=0, dim1=-1, dim2=-2).sqrt().unsqueeze(-1)
        return x / (std @ std.transpose(-1,-2))

    def forward(self, x):
        if self.dr is not None:
            x = self.conv_dr_block(x)
        # x: [bs, c, l] to [bs, l, l]
        x = x.transpose(-1, -2)
        if self.remove_mean:
            x = self._remove_mean(x) #.transpose(-1,-2)
        x = self._cov(x)
        if self.corr:
            x = self._corr(x)
        return x