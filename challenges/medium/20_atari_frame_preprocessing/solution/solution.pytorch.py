import torch

_taps = {}


def taps(device):
    """Bilinear taps of both axes (half-pixel centers, as torch's interpolate computes them in
    float32): for each of the 84 output rows/columns, the two source indices and the weight of
    the second one. Built once per device, then reused by every call."""
    if device not in _taps:

        def axis(n_in):
            i = torch.arange(84, device=device, dtype=torch.float32)
            src = ((i + 0.5) * (n_in / 84) - 0.5).clamp(min=0)
            i0 = src.long()  # src >= 0, so truncation is floor
            return i0, (i0 + 1).clamp(max=n_in - 1), src - i0

        _taps[device] = (*axis(210), *axis(160))
    return _taps[device]


# dynamic=False plus mark_dynamic in solve: only the number of environments is symbolic, so the
# generated kernel has the frame strides (480, 100,800...) baked in as constants. A fully dynamic
# graph (dynamic=True) also makes those strides symbolic and takes about 1.8x more GPU time.
@torch.compile(dynamic=False)
def preprocess(frames, dones, stack, y0, y1, ly, x0, x1, lx):
    # Written per output pixel: gather the source pixels each tap needs, then do all the math on
    # [N, 84, 84] tensors. Eager PyTorch would materialize every intermediate; Inductor fuses the
    # four gathers, the max, the luminance, the blend and the rounding into one kernel that reads
    # the uint8 frames directly and writes the uint8 frame.
    def lum(yi, xi):
        px = frames[:, :, yi[:, None], xi[None, :]]  # [N, 2, 84, 84, 3]
        rgb = torch.maximum(px[:, 0], px[:, 1]).float()
        return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    ly = ly[:, None]
    top = (1 - lx) * lum(y0, x0) + lx * lum(y0, x1)
    bottom = (1 - lx) * lum(y1, x0) + lx * lum(y1, x1)
    new = ((1 - ly) * top + ly * bottom).round().clamp(0, 255).to(torch.uint8)  # [N, 84, 84]

    # The stack update, written functionally. It reads slots that it also overwrites, so Inductor
    # builds the updated stack in a temporary and copies it back: two more small kernels and about
    # 70 MB of extra traffic, the gap to the hand-written CUDA kernel.
    shifted = torch.cat([stack[:, 1:], new[:, None]], dim=1)
    stack.copy_(torch.where(dones.bool()[:, None, None, None], new[:, None], shifted))


# frames, dones, stack are tensors on the GPU
def solve(frames: torch.Tensor, dones: torch.Tensor, stack: torch.Tensor, N: int):
    for t in (frames, dones, stack):
        torch._dynamo.mark_dynamic(t, 0)  # one compiled kernel for every N (N = 1 aside)
    preprocess(frames, dones, stack, *taps(frames.device))
