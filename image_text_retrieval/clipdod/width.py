"""Global DOD width state for a dual-encoder CLIP.

Dimension-Ordered Dropout (DOD) samples one per-head truncation point uniformly:

    leaf  = max(1, int(head_dim * (1 - kernel_ratio)))
    core  = head_dim - leaf              # kernel_ratio is the *core* fraction
    width = core + U{0, ..., leaf}

One width is sampled per training forward and shared by every layer of both
towers.  Vision and text have different head counts but the same head_dim, so a
single width is meaningful for both.  The FFN hidden width is coupled to the
attention width as ``head_width * num_heads * 4``, and attention keeps the
original full ``head_dim ** -0.5`` scale (DOD convention).

TowerWidth is a read-only view used by the patched modules.
"""

from __future__ import annotations

import torch


class DODWidth:
    def __init__(
        self,
        head_dim: int = 64,
        kernel_ratio: float = 0.25,
        fixed_width: int | None = None,
        seed: int = 42,
    ):
        if not 0.0 < kernel_ratio <= 1.0:
            raise ValueError(f"kernel_ratio must be in (0, 1], got {kernel_ratio}")
        self.head_dim = int(head_dim)
        self.kernel_ratio = float(kernel_ratio)
        self.seed = int(seed)
        self.fixed_width = None if fixed_width is None else int(fixed_width)
        self.head_width = self.head_dim if self.fixed_width is None else self.fixed_width
        self.force_full = False  # use the full-width subnet on this step

        self._schedule: list | None = None
        self._schedule_idx = 0
        self._schedule_len = 1 << 17

    # -- range ------------------------------------------------------------ #
    def leaf_len(self) -> int:
        return max(1, int(self.head_dim * (1.0 - self.kernel_ratio)))

    def core_width(self) -> int:
        return self.head_dim - self.leaf_len()

    def _validate(self, width: int) -> None:
        if not (self.core_width() <= width <= self.head_dim):
            raise ValueError(
                f"width {width} outside trained range "
                f"[{self.core_width()}, {self.head_dim}] (kernel_ratio={self.kernel_ratio})"
            )

    # -- sampling --------------------------------------------------------- #
    def _build_schedule(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        gen = torch.Generator(device=device)
        gen.manual_seed(self.seed)
        leaf = self.leaf_len()
        self._schedule = torch.randint(
            0, leaf + 1, (self._schedule_len,), device=device, generator=gen
        ).tolist()
        self._schedule_idx = 0

    def sample(self) -> int:
        if self._schedule is None or self._schedule_idx >= len(self._schedule):
            self._build_schedule()
        value = self._schedule[self._schedule_idx]
        self._schedule_idx += 1
        self.head_width = self.core_width() + int(value)
        return self.head_width

    # -- control ---------------------------------------------------------- #
    def set_fixed_width(self, width: int | None) -> None:
        if width is not None:
            self._validate(int(width))
            self.fixed_width = int(width)
            self.head_width = int(width)
        else:
            self.fixed_width = None
            self.head_width = self.head_dim

    def prepare_forward(self, training: bool) -> int:
        if self.fixed_width is not None:
            self.head_width = self.fixed_width
        elif training and not self.force_full:
            self.sample()
        else:
            self.head_width = self.head_dim
        return self.head_width


class TowerWidth:
    """Read-only per-tower view of the global DOD width."""

    def __init__(self, global_width: DODWidth, num_heads: int):
        self.global_width = global_width
        self.num_heads = int(num_heads)
        self.head_dim = global_width.head_dim
        self._idx_cache: dict[tuple[str, int], torch.Tensor] = {}

    @property
    def head_width(self) -> int:
        return self.global_width.head_width

    @property
    def ffn_point(self) -> int:
        """FFN hidden prefix, coupled to the attention width."""
        full = self.head_dim * self.num_heads * 4
        return min(full, self.head_width * self.num_heads * 4)

    def attn_index(self, device: torch.device | str) -> torch.Tensor:
        """Long index over the head-major projection dims (length H*width)."""
        key = (str(device), self.head_width)
        idx = self._idx_cache.get(key)
        if idx is None:
            base = torch.arange(self.head_width, device=device)
            offsets = torch.arange(self.num_heads, device=device) * self.head_dim
            idx = (offsets[:, None] + base[None, :]).reshape(-1)
            self._idx_cache[key] = idx
        return idx
