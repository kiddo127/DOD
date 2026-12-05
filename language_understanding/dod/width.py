"""Width state for the DOD RoBERTa.

Faithful port of the reference DeiT DOD ``generate_mask``:

    leaf     = max(1, int(head_dim * (1 - kernel_ratio)))
    core     = head_dim - leaf                     # == kernel_ratio * head_dim
    sampled  ~ U{0, ..., leaf}
    width    = core + sampled                      # in [core, head_dim]

``kernel_ratio`` therefore is the *core* fraction: the minimum width kept at
any time.  All layers share one sampled width per forward pass, the FFN hidden
width is coupled as ``4 * heads * width``, and attention keeps the original
``head_dim ** -0.5`` scale.
"""

import torch


class DODWidthState:
    def __init__(
        self,
        kernel_ratio: float,
        head_dim: int,
        num_heads: int,
        fixed_width: int | None = None,
        seed: int = 42,
        attn_impl: str = "eager",
        layout: str = "headmajor",
    ):
        if attn_impl not in ("eager", "sdpa"):
            raise ValueError(f"unknown attn_impl {attn_impl}")
        if layout not in ("headmajor", "hub"):
            raise ValueError(f"unknown layout {layout}")
        self.kernel_ratio = float(kernel_ratio)
        self.head_dim = int(head_dim)
        self.num_heads = int(num_heads)
        self.fixed_width = None if fixed_width is None else int(fixed_width)
        self.seed = int(seed)
        self.attn_impl = attn_impl
        self.layout = layout
        self.heads_keep = self.num_heads

        self._step = 0
        self.head_width = self.head_dim  # full width by default (eval)
        self._mask_cache = {}
        self._schedule = None
        self._schedule_idx = 0
        self._schedule_len = 1 << 17
        self.force_full = False  # force the full-width subnet on this step

        if self.fixed_width is not None:
            self.head_width = self.fixed_width
            self._validate(self.fixed_width)

    # ------------------------------------------------------------------ #
    def _validate(self, width: int) -> None:
        core = self.core_width()
        if not (core <= width <= self.head_dim):
            raise ValueError(
                f"width {width} outside trained range [{core}, {self.head_dim}] "
                f"(kernel_ratio={self.kernel_ratio})"
            )

    def core_width(self) -> int:
        return self.head_dim - self.leaf_len()

    def leaf_len(self) -> int:
        return max(1, int(self.head_dim * (1.0 - self.kernel_ratio)))

    # ------------------------------------------------------------------ #
    def _build_schedule(self):
        """Pre-draw the width sequence on the GPU (one host sync total)."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        gen = torch.Generator(device=device)
        gen.manual_seed(self.seed)
        leaf = self.leaf_len()
        self._schedule = torch.randint(
            0, leaf + 1, (self._schedule_len,), device=device, generator=gen
        ).tolist()
        self._schedule_idx = 0

    def sample(self) -> int:
        """Draw one DOD width uniformly in [core, head_dim]."""
        if self._schedule is None or self._schedule_idx >= len(self._schedule):
            self._build_schedule()
        value = self._schedule[self._schedule_idx]
        self._schedule_idx += 1
        self._step += 1
        leaf = self.leaf_len()
        self.head_width = self.head_dim - leaf + value
        return self.head_width

    def prepare_forward(self, training: bool) -> int:
        """Called once per forward: pick the width used by every layer."""
        if self.fixed_width is not None:
            self.head_width = self.fixed_width
        elif training and self.force_full:
            self.head_width = self.head_dim
            self.heads_keep = self.num_heads
        elif training:
            self.sample()
        else:
            self.head_width = self.head_dim
            self.heads_keep = self.num_heads
        return self.head_width

    # ------------------------------------------------------------------ #
    @property
    def ffn_point(self) -> int:
        """FFN hidden prefix kept: 4*H*width (original DOD coupling)."""
        return self.head_width * self.num_heads * 4

    @property
    def active_heads(self) -> int:
        return self.num_heads

    @property
    def active_head_dim(self) -> int:
        return self.head_width

    def attn_row_mask(self, device) -> torch.Tensor:
        """Boolean mask over the head-major q/k/v output dims (cached per width)."""
        key = (str(device), self.head_width, self.heads_keep)
        mask = self._mask_cache.get(key)
        if mask is None:
            keep = torch.arange(self.head_dim, device=device) < self.head_width
            parts = [keep if h < self.heads_keep else torch.zeros_like(keep)
                     for h in range(self.num_heads)]
            mask = torch.cat(parts)
            self._mask_cache[key] = mask
        return mask
