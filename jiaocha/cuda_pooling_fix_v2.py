"""Deterministic replacements for the average pools in these CNN baselines."""
from torch import nn
from cuda_pooling_fix import replace_pools


def triple(value):
    return (value, value, value) if isinstance(value, int) else tuple(value)


class BlockAveragePool3d(nn.Module):
    """Nonoverlapping, unpadded, floor-mode AvgPool3d via reshape and mean."""
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = triple(kernel_size)

    def forward(self, x):
        depth, height, width = x.shape[2:]
        kd, kh, kw = self.kernel_size
        od, oh, ow = depth // kd, height // kh, width // kw
        if min(od, oh, ow) < 1:
            raise ValueError("Input is smaller than the pooling kernel")
        cropped = x[:, :, :od * kd, :oh * kh, :ow * kw]
        blocks = cropped.reshape(x.shape[0], x.shape[1], od, kd, oh, kh, ow, kw)
        return blocks.mean(dim=(3, 5, 7))


def replace_block_pools(model):
    for name, layer in list(model.named_children()):
        if isinstance(layer, nn.AvgPool3d):
            kernel = triple(layer.kernel_size)
            stride = triple(layer.stride if layer.stride is not None else layer.kernel_size)
            if (stride != kernel or triple(layer.padding) != (0, 0, 0)
                    or layer.ceil_mode or layer.divisor_override is not None):
                raise ValueError("This replacement requires nonoverlapping unpadded AvgPool3d")
            setattr(model, name, BlockAveragePool3d(kernel))
        else:
            replace_block_pools(layer)
    return model


def main(method):
    import deep_cv
    original_builder = deep_cv.build_model

    def build_with_deterministic_pools(*args, **kwargs):
        model = original_builder(*args, **kwargs)
        return replace_block_pools(replace_pools(model))

    deep_cv.build_model = build_with_deterministic_pools
    deep_cv.main(method)
