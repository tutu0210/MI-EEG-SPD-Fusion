"""Equivalent adaptive average pooling using deterministic region means."""
import itertools
import torch
from torch import nn


class RegionAveragePool(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = tuple(output_size)

    def forward(self, x):
        spatial_shape = x.shape[2:]
        averages = []
        for index in itertools.product(*(range(size) for size in self.output_size)):
            slices = tuple(
                slice(position * length // count,
                      ((position + 1) * length + count - 1) // count)
                for position, length, count in zip(index, spatial_shape, self.output_size)
            )
            region = x[(slice(None), slice(None)) + slices]
            averages.append(region.mean(dim=tuple(range(2, x.ndim))))
        return torch.stack(averages, dim=-1).reshape(
            x.shape[0], x.shape[1], *self.output_size
        )


def replace_pools(model):
    for name, layer in list(model.named_children()):
        if isinstance(layer, (nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d)):
            output_size = layer.output_size
            if isinstance(output_size, int):
                dimensions = 2 if isinstance(layer, nn.AdaptiveAvgPool2d) else 3
                output_size = (output_size,) * dimensions
            setattr(model, name, RegionAveragePool(output_size))
        else:
            replace_pools(layer)
    return model


def main(method):
    import deep_cv
    original_builder = deep_cv.build_model

    def build_with_region_pool(*args, **kwargs):
        return replace_pools(original_builder(*args, **kwargs))

    deep_cv.build_model = build_with_region_pool
    deep_cv.main(method)
