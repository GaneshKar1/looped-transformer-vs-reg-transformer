"""One model class covers all 4 experiment models.

    n_layers unique blocks, applied n_loops times.
    dense12 = 12 layers x 1 loop, loop4x3 = 4 layers x 3 loops, and so on.

Input injection (optional): at the start of each loop, mix the original
embedding back into the hidden state with h = Linear(concat(h, e)).
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    n_layers: int = 4
    n_loops: int = 1            # default loop count when forward() gets none
    input_injection: bool = False
    d_model: int = 256
    n_heads: int = 4
    mlp_ratio: int = 4


class Block(nn.Module):
    """Pre-LayerNorm transformer block with bidirectional attention."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int):
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model),
        )

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, D // self.n_heads).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v)  # no causal mask
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        x = x + self.mlp(self.ln2(x))
        return x


class LoopedTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab_size: int, seq_len: int, n_classes: int):
        super().__init__()
        self.cfg = cfg
        # Each position is one assignment (lhs, rhs). No positional embedding:
        # the assignments are an unordered set, and the query is marked by its
        # lhs token. seq_len is kept in the signature for other task layouts.
        self.lhs_emb = nn.Embedding(vocab_size, cfg.d_model)
        self.rhs_emb = nn.Embedding(vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            Block(cfg.d_model, cfg.n_heads, cfg.mlp_ratio) for _ in range(cfg.n_layers)
        )
        self.adapter = nn.Linear(2 * cfg.d_model, cfg.d_model) if cfg.input_injection else None
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, n_classes)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, tokens, n_loops: int | None = None, all_positions: bool = False):
        """tokens: (B, T, 2) long tensor of (lhs, rhs) ids.
        Returns logits (B, C) for the query, or (B, T, C) with all_positions."""
        n_loops = self.cfg.n_loops if n_loops is None else n_loops
        e = self.lhs_emb(tokens[..., 0]) + self.rhs_emb(tokens[..., 1])
        h = e
        for _ in range(n_loops):
            if self.adapter is not None:
                h = self.adapter(torch.cat([h, e], dim=-1))
            for block in self.blocks:
                h = block(h)
        if all_positions:
            return self.head(self.ln_f(h))
        return self.head(self.ln_f(h[:, -1]))  # the query token is last

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# The 4 experiment models. train_loops is (min, max): the loop count is
# sampled uniformly per training step. A fixed count has min == max.
EXPERIMENTS = {
    "dense12":     dict(n_layers=12, input_injection=False, train_loops=(1, 1)),
    "dense4":      dict(n_layers=4,  input_injection=False, train_loops=(1, 1)),
    "loop4x3":     dict(n_layers=4,  input_injection=False, train_loops=(3, 3)),
    "loop4x3_fix": dict(n_layers=4,  input_injection=True,  train_loops=(1, 5)),
}


def build_model(name: str, task, **overrides):
    spec = dict(EXPERIMENTS[name])
    lo, hi = spec.pop("train_loops")
    cfg = ModelConfig(n_loops=round((lo + hi) / 2), **spec, **overrides)
    model = LoopedTransformer(cfg, task.vocab_size, task.seq_len, task.n_classes)
    return model, (lo, hi)


if __name__ == "__main__":
    import random

    from data import ChainTask

    task = ChainTask()
    for name in EXPERIMENTS:
        model, loops = build_model(name, task)
        x, _ = task.batch(2, 3, random.Random(0))
        out = model(x)
        print(f"{name:12s} params={model.n_params() / 1e6:.2f}M train_loops={loops} out={tuple(out.shape)}")
