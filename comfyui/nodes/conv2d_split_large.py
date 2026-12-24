"""conv2d_split_large: MIOpen has no fast fp32 solver for a conv whose activation tensor reaches 2 GiB (2^31 bytes) and
falls back to its naive kernel (naive_conv_ab_nonpacked_fwd_nchw_float_double_float, fp64 accumulation). The Flux/Z-Image
VAE hits that at 2048x2048 (1 x 128 x 2048 x 2048 fp32): two convs take 19 s each, 38 of the 49 s decode. This runs such
a conv in row bands (each band with its one-row halo, so every output is the same sum over the same inputs), each band
below the limit, so MIOpen uses its Winograd kernel. The numbers change at rounding level (fp32 Winograd instead of
the fp64-accumulating naive kernel). Only 2D, stride 1, dilation 1, groups 1, zero padding, square odd kernel with
padding (k-1)/2 and tensors over CONV_SPLIT_BYTES (default 2^31 - 1) are touched.
The pixels differ by rounding (99.4 dB, max 1/255 at 2048x2048), so it is off unless CONV_SPLIT=1."""
import logging
import os
import torch
import torch.nn.functional as F
NODE_CLASS_MAPPINGS = {}
LIMIT = int(os.environ.get("CONV_SPLIT_BYTES", str(2**31 - 1)))


def install():
    orig = torch.nn.Conv2d._conv_forward

    def _conv_forward(self, input, weight, bias):
        k = self.kernel_size
        big = max(input.numel() * input.element_size(), input.numel() // max(1, input.shape[1]) * weight.shape[0] * input.element_size())
        if (big <= LIMIT or not input.is_cuda or input.dim() != 4 or self.groups != 1 or self.stride != (1, 1)
                or self.dilation != (1, 1) or self.padding_mode != "zeros" or k[0] != k[1] or k[0] % 2 == 0
                or self.padding != (k[0] // 2, k[1] // 2)):
            return orig(self, input, weight, bias)
        p = k[0] // 2
        H = input.shape[2]
        bands = 2
        while big / bands > LIMIT // 2:
            bands *= 2
        step = -(-H // bands)
        outs = []
        for a in range(0, H, step):
            b = min(H, a + step)
            lo, hi = max(0, a - p), min(H, b + p)
            x = input[:, :, lo:hi]
            x = F.pad(x, (0, 0, p - (a - lo), p - (hi - b)))  # zero rows only at the image edges
            outs.append(F.conv2d(x, weight, bias, 1, (0, p)))
        return torch.cat(outs, dim=2)

    torch.nn.Conv2d._conv_forward = _conv_forward
    logging.info("conv2d_split_large: convs over %d bytes run in row bands", LIMIT)


if os.environ.get("CONV_SPLIT", "0") == "1":
    install()
