"""Three small language models compared in this experiment.

- GPT:        standard causal transformer over a sequence of ids (used for BPE tokens and raw bytes).
- PatchByte:  tokenizer-free two-level model. A global transformer reads groups of P raw bytes
              ("patches"), and a small local transformer predicts the bytes inside each patch.
              The expensive global model runs once per P bytes instead of once per byte.
              (Same family as MEGABYTE, Yu et al. 2023.)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, ctx, d=256, layers=4, heads=4):
        super().__init__()
        self.ctx = ctx
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx):  # idx: (B, T) inputs; returns logits predicting idx shifted by one
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))


class PatchByte(nn.Module):
    """Input: bytes y of length T (multiple of P). Output: logits for every byte of y (fully causal)."""

    PAD = 256

    def __init__(self, ctx, P=4, dg=256, lg=4, dl=128, ll=2, heads=4):
        super().__init__()
        self.P, self.ctx, self.K = P, ctx, ctx // P
        self.gemb = nn.Embedding(257, dg // P)          # each byte gets a slice of the patch vector
        self.gpos = nn.Embedding(self.K, dg)
        self.gstart = nn.Parameter(torch.zeros(dg))     # stands in for the "patch before the first"
        self.gblocks = nn.ModuleList([Block(dg, heads) for _ in range(lg)])
        self.g2l = nn.Linear(dg, P * dl, bias=False)   # one conditioning vector per byte slot
        self.lemb = nn.Embedding(257, dl)
        self.lpos = nn.Embedding(P, dl)
        self.lblocks = nn.ModuleList([Block(dl, heads) for _ in range(ll)])
        self.ln = nn.LayerNorm(dl)
        self.head = nn.Linear(dl, 256, bias=False)

    def forward(self, y, hidden=False):
        B, T = y.shape
        P, K = self.P, T // self.P
        patches = y.view(B, K, P)
        # global: patch k sees only patches < k
        g = self.gemb(patches).reshape(B, K, -1)                         # (B,K,dg)
        g = torch.cat([self.gstart.expand(B, 1, -1), g[:, :-1]], dim=1)
        g = g + self.gpos(torch.arange(K, device=y.device))
        for b in self.gblocks:
            g = b(g)
        cond = self.g2l(g).view(B * K, P, -1)                            # (B*K,P,dl)
        # local: byte j of a patch sees bytes < j of the same patch (+ the global summary)
        prev = torch.cat([torch.full((B, K, 1), self.PAD, device=y.device, dtype=y.dtype), patches[:, :, :-1]], dim=2)
        x = self.lemb(prev).view(B * K, P, -1) + self.lpos(torch.arange(P, device=y.device)) + cond
        for b in self.lblocks:
            x = b(x)
        h = self.ln(x)
        out = self.head(h).view(B, T, 256)
        return (out, h.view(B, T, -1)) if hidden else out


def nparams(m):
    return sum(p.numel() for p in m.parameters())
