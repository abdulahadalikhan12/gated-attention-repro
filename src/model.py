"""Small Qwen3-style decoder-only LM with the gating variants from
"Gated Attention for Large Language Models" (Qiu et al., NeurIPS 2025, arXiv:2505.06708).

Gate formula (paper Eq. 5):  Y' = g(Y, X) = Y (*) act(X W_theta)
  X  = the pre-normalised hidden state that feeds the attention block
  Y  = the tensor being modulated, chosen by `gate_pos`:
        sdpa  (G1) output of scaled dot-product attention, per head, before W_o   <- the paper's best
        value (G2) output of the value projection
        key   (G3) output of the key projection
        query (G4) output of the query projection
        dense (G5) output of the final W_o projection
  granularity: elementwise (one score per channel per head), headwise (one scalar per head),
               headshared (one vector of size head_dim shared by all heads)
  act: sigmoid (default) or silu;  mode: mult (default) or additive (Y + act(XW))
Extra non-gated control from the paper's Table 3: `sdpa_norm` = RMSNorm on each head's SDPA output.
"""
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    seq_len: int = 256
    d_model: int = 256
    n_layer: int = 6
    n_head: int = 8
    ffn_dim: int = 688
    qk_norm: bool = True          # Qwen3 uses QK-norm; kept as in the official modelling code
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    # gating
    gate_pos: str = "none"        # none | sdpa | value | key | query | dense
    gate_gran: str = "elementwise"  # elementwise | headwise | headshared
    gate_act: str = "sigmoid"     # sigmoid | silu
    gate_mode: str = "mult"       # mult | additive
    sdpa_norm: bool = False       # RMSNorm on SDPA output (non-linearity control, no gate)

    @property
    def head_dim(self):
        return self.d_model // self.n_head


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps))


def rope_cache(seq_len, head_dim, theta, device=None):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):  # x: B,H,T,D
    x1, x2 = x[..., ::2], x[..., 1::2]
    T = x.shape[-2]
    c, s = cos[:T], sin[:T]
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        H, D, C = cfg.n_head, cfg.head_dim, cfg.d_model
        self.q_proj = nn.Linear(C, H * D, bias=False)
        self.k_proj = nn.Linear(C, H * D, bias=False)
        self.v_proj = nn.Linear(C, H * D, bias=False)
        self.o_proj = nn.Linear(H * D, C, bias=False)
        if cfg.qk_norm:
            self.q_norm, self.k_norm = RMSNorm(D), RMSNorm(D)
        if cfg.sdpa_norm:
            self.sdpa_norm = RMSNorm(D)
        self.gate = None
        if cfg.gate_pos != "none":
            if cfg.gate_pos == "dense":
                out = C  # G5 always elementwise over d_model
            elif cfg.gate_gran == "elementwise":
                out = H * D
            elif cfg.gate_gran == "headwise":
                out = H
            elif cfg.gate_gran == "headshared":
                out = D
            else:
                raise ValueError(cfg.gate_gran)
            self.gate = nn.Linear(C, out, bias=False)

    def _gate(self, y, x):
        """y: B,H,T,D (or B,T,C for dense); x: B,T,C normalised hidden state."""
        cfg = self.cfg
        B, T, _ = x.shape
        s = self.gate(x)
        if cfg.gate_pos != "dense":
            H, D = cfg.n_head, cfg.head_dim
            if cfg.gate_gran == "elementwise":
                s = s.view(B, T, H, D).transpose(1, 2)
            elif cfg.gate_gran == "headwise":
                s = s.view(B, T, H, 1).transpose(1, 2)
            else:  # headshared
                s = s.view(B, 1, T, D)
        a = torch.sigmoid(s) if cfg.gate_act == "sigmoid" else F.silu(s)
        self.last_gate = a.detach()
        return y * a if cfg.gate_mode == "mult" else y + a

    def forward(self, x, cos, sin, return_attn=False):
        cfg = self.cfg
        B, T, C = x.shape
        H, D = cfg.n_head, cfg.head_dim
        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)
        if cfg.gate_pos == "query":
            q = self._gate(q, x)
        elif cfg.gate_pos == "key":
            k = self._gate(k, x)
        elif cfg.gate_pos == "value":
            v = self._gate(v, x)
        if cfg.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        attn = None
        if return_attn:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(D)
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            att = att.masked_fill(~mask, float("-inf")).softmax(-1)
            attn = att.detach()
            y = att @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if cfg.sdpa_norm:
            y = self.sdpa_norm(y)
        if cfg.gate_pos == "sdpa":
            y = self._gate(y, x)
        y = y.transpose(1, 2).reshape(B, T, H * D)
        out = self.o_proj(y)
        if cfg.gate_pos == "dense":
            out = self._gate(out, x)
        return out, attn


class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w1 = nn.Linear(d, h, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ln2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.ffn_dim)

    def forward(self, x, cos, sin, return_attn=False):
        a, attn = self.attn(self.ln1(x), cos, sin, return_attn)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, attn


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self.apply(self._init)
        # scaled init of residual output projections (GPT-2 style)
        for n, p in self.named_parameters():
            if n.endswith("o_proj.weight") or n.endswith("w2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))
        self._rope_len = 0

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def _rope(self, T, device):
        if self._rope_len < T:
            cos, sin = rope_cache(max(T, self.cfg.seq_len), self.cfg.head_dim, self.cfg.rope_theta, device)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
            self._rope_len = cos.shape[0]
        return self.cos, self.sin

    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        return n - self.embed.weight.numel() if non_embedding else n

    def forward(self, idx, targets=None, return_stats=False):
        B, T = idx.shape
        cos, sin = self._rope(T, idx.device)
        x = self.embed(idx)
        attns, hidden = [], []
        for blk in self.blocks:
            x, attn = blk(x, cos, sin, return_attn=return_stats)
            if return_stats:
                attns.append(attn)
                hidden.append(x.detach())
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        if return_stats:
            return logits, loss, {"attn": attns, "hidden": hidden}
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40, generator=None):
        for _ in range(max_new_tokens):
            cond = idx[:, -self.cfg.seq_len:]
            logits, _ = self(cond)
            logits = logits[:, -1, :] / temperature
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(logits.softmax(-1), 1, generator=generator)
            idx = torch.cat([idx, nxt], 1)
        return idx
