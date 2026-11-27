from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from core.challenge_base import Bernoulli, ChallengeBase, Integers, TensorSpec

H, W, C = 210, 160, 3  # raw Atari frame: rows, columns, RGB channels
OUT = 84  # processed frame is OUT x OUT
K = 4  # frames per stack

# Comparison rule (see check): the new frame must equal the exactly rounded true value, except
# where that value lies within TIE_BAND of a half-integer, where both neighbors are accepted.
# A float32 implementation computes the pre-rounding value to within ~2e-3: the error is
# dominated by the float32 column source coordinate (off by up to 8.0e-6) times a neighbor
# difference of up to 255, and the reference reaches 2.04e-3 on a 0/255 checkerboard. So 0.01
# leaves a 5x margin while only ~2% of random pixels fall in the band. A blanket
# atol = 1 would be looser than needed: it accepts truncating instead of rounding (wrong on ~50%
# of pixels) and rounding the grayscale frame to uint8 before resizing (as OpenCV pipelines do).
TIE_BAND = 0.01


def _taps(in_size, out_size, device):
    """Exact taps of a half-pixel-center bilinear resize along one axis. The source coordinate of
    output index i is src = (i + 0.5) * in / out - 0.5 = num / den with integers num and den.
    Returns i0, i1 and the weights of i0 and i1 as numerators over den (exact in float64)."""
    i = torch.arange(out_size, device=device, dtype=torch.int64)
    num = ((2 * i + 1) * in_size - out_size).clamp(min=0)
    den = 2 * out_size
    i0 = num // den
    i1 = (i0 + 1).clamp(max=in_size - 1)
    w1 = (num - i0 * den).double()
    return i0, i1, den - w1, w1, den


def exact_frame(frames):
    """The new processed frame before rounding, [N, 84, 84] float64, computed exactly: 1000 x the
    luminance is an integer and the bilinear weights are rationals over 168, so every product and
    sum below is an integer < 2**53 and the only rounding is the final division."""
    rgb = torch.maximum(frames[:, 0], frames[:, 1])  # [N, H, W, C] uint8
    y0, y1, wy0, wy1, dy = _taps(H, OUT, frames.device)
    x0, x1, wx0, wx1, dx = _taps(W, OUT, frames.device)
    total = 0
    for yi, wy in ((y0, wy0), (y1, wy1)):
        rows = rgb[:, yi]  # [N, 84, W, C]
        for xi, wx in ((x0, wx0), (x1, wx1)):
            px = rows[:, :, xi].int()  # [N, 84, 84, C]
            lum1000 = (299 * px[..., 0] + 587 * px[..., 1] + 114 * px[..., 2]).double()
            total = total + (wy[:, None] * wx) * lum1000
    return total / (dy * dx * 1000)


class AtariLike(TensorSpec):
    """Frame pairs that look like Atari screens: both frames share a background of flat 10 x 8
    blocks from a 16-color palette, and each frame also shows "sprites" (solid rectangles) that
    the other frame lacks, the way Atari games draw sprites on alternate frames (flicker)."""

    def __init__(self, n, sprites=8):
        super().__init__((n, 2, H, W, C), "uint8")
        self.sprites = sprites

    def materialize(self, device):
        n = self.shape[0]
        palette = torch.randint(0, 256, (n, 16, C), device=device, dtype=torch.uint8)
        blocks = torch.randint(0, 16, (n, H // 10, W // 8), device=device)
        bg = palette[torch.arange(n, device=device)[:, None, None], blocks]  # [n, 21, 20, C]
        bg = bg.repeat_interleave(10, dim=1).repeat_interleave(8, dim=2)
        frames = bg[:, None].repeat(1, 2, 1, 1, 1)
        ys = torch.arange(H, device=device)[None, :, None]
        xs = torch.arange(W, device=device)[None, None, :]
        for s in range(self.sprites):
            top = torch.randint(0, H - 4, (n, 1, 1), device=device)
            left = torch.randint(0, W - 4, (n, 1, 1), device=device)
            h = torch.randint(4, 24, (n, 1, 1), device=device)
            w = torch.randint(4, 16, (n, 1, 1), device=device)
            inside = (ys >= top) & (ys < top + h) & (xs >= left) & (xs < left + w)
            color = torch.randint(128, 256, (n, 1, 1, C), device=device, dtype=torch.uint8)
            f = frames[:, s % 2]  # sprites alternate between the two frames
            f.copy_(torch.where(inside[..., None], color, f))
        return frames


class SplitChannels(TensorSpec):
    """Random frame pairs where frame 0 has only a red channel and frame 1 only green and blue.
    The per-channel max is then (R, G, B), which differs from the max of the two gray images,
    from their mean, and from either frame alone."""

    def __init__(self, n):
        super().__init__((n, 2, H, W, C), "uint8")

    def materialize(self, device):
        frames = torch.randint(0, 256, self.shape, device=device, dtype=torch.uint8)
        frames[:, 0, ..., 1:] = 0
        frames[:, 1, ..., 0] = 0
        return frames


class Challenge(ChallengeBase):
    name = "Atari Frame Preprocessing"
    tags = ["Environments", "DQN"]
    # Unused: check() below replaces the default comparison (see TIE_BAND).
    atol = 0
    rtol = 0

    def reference_impl(
        self, frames: torch.Tensor, dones: torch.Tensor, stack: torch.Tensor, N: int
    ):
        assert frames.shape == (N, 2, H, W, C) and frames.dtype == torch.uint8
        assert dones.shape == (N,) and dones.dtype == torch.uint8
        assert stack.shape == (N, K, OUT, OUT) and stack.dtype == torch.uint8

        # (1) Max over the last two frames of the action repeat, per channel: undoes flicker.
        rgb = torch.maximum(frames[:, 0], frames[:, 1]).float()  # [N, H, W, C]
        # (2) Luminance (ITU-R BT.601 weights), kept in float32.
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]  # [N, H, W]
        # (3) Bilinear resize with half-pixel centers and no antialiasing.
        small = F.interpolate(
            gray[:, None], size=(OUT, OUT), mode="bilinear", align_corners=False, antialias=False
        )[:, 0]
        # (4) Round to nearest and saturate to uint8.
        new = small.round().clamp(0, 255).to(torch.uint8)  # [N, 84, 84]

        # Frame stack: drop the oldest frame and append the new one, or, for an environment that
        # just started a new episode, repeat the new frame in all K slots.
        shifted = torch.cat([stack[:, 1:], new[:, None]], dim=1)
        reset = new[:, None].expand(-1, K, -1, -1)
        stack.copy_(torch.where(dones.bool()[:, None, None, None], reset, shifted))

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "frames": ("uint8*", "in"),
            "dones": ("uint8*", "in"),
            "stack": ("uint8*", "inout"),
            "N": ("int", "in"),
        }

    def check(self, test, got, expected) -> Optional[str]:
        stack = got["stack"]
        if not torch.is_tensor(stack) or stack.dtype != torch.uint8:
            return f"stack: expected a uint8 tensor, got {getattr(stack, 'dtype', type(stack))}"
        old = test["stack"]
        if stack.numel() != old.numel():
            return f"stack: expected shape {tuple(old.shape)}, got {tuple(stack.shape)}"
        v = exact_frame(test["frames"])
        # The acceptable range [lo, hi] of every element: a single value unless v is within
        # TIE_BAND of a half-integer.
        lo = (v + 0.5 - TIE_BAND).floor().clamp(0, 255).short()[:, None]
        hi = (v + 0.5 + TIE_BAND).floor().clamp(0, 255).short()[:, None]
        reset = test["dones"].bool()[:, None, None, None]
        kept = old[:, 1:].short()
        lo = torch.where(reset, lo, torch.cat([kept, lo], dim=1))
        hi = torch.where(reset, hi, torch.cat([kept, hi], dim=1))
        g = stack.reshape(old.shape).short()
        bad = (g < lo) | (g > hi)
        n_bad = int(bad.sum())
        if not n_bad:
            return None
        idx = tuple(torch.nonzero(bad)[0].tolist())
        want = (
            f"{lo[idx].item()}" if lo[idx] == hi[idx] else f"{lo[idx].item()} or {hi[idx].item()}"
        )
        return (
            f"stack: {n_bad:,} of {g.numel():,} elements differ, max abs error "
            f"{(g - lo).abs().minimum((g - hi).abs())[bad].max().item()}. "
            f"First at index {list(idx)} (env, slot, row, column): got {g[idx].item()}, "
            f"expected {want}"
        )

    def _test(self, N, frames=None, dones=None, stack=None, p_done=0.1):
        return {
            "frames": Integers((N, 2, H, W, C), 0, 256, "uint8") if frames is None else frames,
            "dones": Bernoulli((N,), p_done) if dones is None else self._u8(dones),
            "stack": Integers((N, K, OUT, OUT), 0, 256, "uint8") if stack is None else stack,
            "N": N,
        }

    def _u8(self, x):
        return torch.tensor(x, device=self.device, dtype=torch.uint8)

    def _solid(self, colors):
        """[len(colors), 2, H, W, C] frames whose two images are filled with the given colors."""
        c = self._u8(colors)  # [n, 2, C]
        return c[:, :, None, None, :].expand(-1, -1, H, W, -1).contiguous()

    def _slots(self, values):
        """[len(values), K, 84, 84] stack whose slot k of env n is the constant values[n][k]."""
        return self._u8(values)[:, :, None, None].expand(-1, -1, OUT, OUT).contiguous()

    def generate_example_test(self) -> Dict[str, Any]:
        frames = self._solid([[[0, 0, 0], [40, 40, 40]], [[200, 0, 0], [0, 100, 50]]])
        rows = torch.arange(H, device=self.device, dtype=torch.uint8)
        frames[0, 0] = rows[:, None, None]  # env 0, frame 0: row r is (r, r, r)
        return self._test(
            2, frames=frames, dones=[0, 1], stack=self._slots([[1, 2, 3, 4], [5, 6, 7, 8]])
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example. Env 0: gray = max(r, 40), so new row y = max(40, round(2.5y + 0.75))
        # = 40 (y <= 15), 41, 43, 46, 48, ..., 208 (y = 83); stack -> 2, 3, 4, new. Env 1 (done):
        # max = (200, 100, 50), gray 124.2, all four slots 124.
        tests.append(self.generate_example_test())
        # One environment, without and with a reset.
        tests.append(self._test(1, dones=[0]))
        tests.append(self._test(1, dones=[1]))
        # All-black frames.
        tests.append(self._test(3, frames=self._solid([[[0] * 3] * 2] * 3), dones=[0, 1, 0]))
        # All-white frames must give exactly 255 everywhere: the top of the value range, where
        # narrow integer arithmetic overflows (3 x 255 does not fit in a uint8).
        tests.append(self._test(3, frames=self._solid([[[255] * 3] * 2] * 3), dones=[1, 0, 0]))
        # Solid colors, values computed by hand: red 76 (76.245), green 150 (149.685), blue 29
        # (29.07), yellow 226 (225.93), then two exact ties, (0, 0, 250) -> 28.5 and (30, 190, 0)
        # -> 120.5, where both neighbors are accepted. Catches BGR channel order (red would give
        # 29) and wrong luminance weights (BT.709 would give red 54).
        colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [0, 0, 250], [30, 190, 0]]
        tests.append(self._test(6, frames=self._solid([[c, [0, 0, 0]] for c in colors])))
        # Frame 0 is red-only, frame 1 green+blue-only: catches taking the max after grayscale
        # (max of grays) instead of per channel, averaging the frames, or using only one of them.
        tests.append(self._test(4, frames=SplitChannels(4), dones=[0, 0, 1, 0]))
        # Sprites drawn in only one of the two frames (flicker): a missing max drops them.
        tests.append(self._test(8, frames=AtariLike(8), dones=[0] * 8))
        # High-frequency patterns are sensitive to every resize detail: 1-pixel checkerboard,
        # vertical stripes, horizontal stripes. Catches align_corners=True, nearest-neighbor,
        # area/antialiased resizing and weights applied to the wrong tap.
        ys = torch.arange(H, device=self.device)[:, None, None]
        xs = torch.arange(W, device=self.device)[None, :, None]
        patterns = [(ys + xs) % 2, xs % 2 + 0 * ys, ys % 2 + 0 * xs]
        stripes = torch.stack([p.expand(H, W, C) * 255 for p in patterns]).to(torch.uint8)
        tests.append(self._test(3, frames=stripes[:, None].repeat(1, 2, 1, 1, 1), dones=[0] * 3))
        # Distinct constant slots (slot k of env n is 10 k + n + 1), no resets: catches a reversed
        # stack, appending the new frame at slot 0, or not shifting at all.
        slots = [[10 * k + n + 1 for k in range(K)] for n in range(5)]
        tests.append(self._test(5, dones=[0] * 5, stack=self._slots(slots)))
        # Every environment resets: all four slots must hold the new frame (not zeros, as in SB3's
        # VecFrameStack, and not just the last slot).
        tests.append(self._test(5, dones=[1] * 5, stack=self._slots(slots)))
        # Mixed resets with an odd number of environments.
        tests.append(self._test(37, p_done=0.3))
        # Realistic: Atari-like screens with flicker, a few resets.
        tests.append(self._test(64, frames=AtariLike(64), p_done=0.05))
        tests.append(self._test(128, p_done=0.1))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(1024, p_done=0.01)
