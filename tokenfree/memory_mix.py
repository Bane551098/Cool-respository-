"""The 'free memory' idea: a count-based n-gram memory that needs no gradient training and keeps learning
while it reads (it adds every byte it has already seen to its counts). It is mixed with the neural model.

Questions tested, on the second half of the validation set (the first half is only used to fit the
mixing weights):
  1. Does mixing in the free memory lower bits per byte?
  2. Does it help raw bytes more than BPE tokens?
  3. On how many bytes is the memory so sure that the neural model could be skipped, and what does
     skipping it there cost in quality?  (That is compute that would cost nothing.)

usage: python memory_mix.py /tmp/runs/byte_d256_L4_s0 [--order 6]
"""
import argparse, json, math, sys, time
import numpy as np
from memory import Memory

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--order", type=int, default=None)
ap.add_argument("--data", default="/tmp/data/input.txt")
args = ap.parse_args()

meta = json.load(open(args.run + ".json"))
P = np.load(args.run + "_probs.npy").astype(np.float64)
y = np.load(args.run + "_targets.npy")
try:
    tr = np.load(args.run + "_train.npy")
except FileNotFoundError:  # byte models: training ids are just the bytes
    raw = open(args.data, "rb").read()
    tr = np.frombuffer(raw[: int(len(raw) * 0.9)], dtype=np.uint8).astype(np.int64)
V = P.shape[1]
N = args.order or (6 if V == 256 else 3)
n_bytes = len(open(args.data, "rb").read()) - int(len(open(args.data, "rb").read()) * 0.9)


t0 = time.time()
mem = Memory(V, N)
trl = tr.tolist()
for i in range(len(trl)):
    mem.add(trl[max(0, i - N):i], trl[i])
yl = y.tolist()
G = np.zeros_like(P)
for i in range(len(yl)):
    h = yl[max(0, i - N):i]
    G[i] = mem.dist(h)
    mem.add(h, yl[i])  # learn online from what has already been read (no gradients, no cost)
print(f"memory built+scored in {time.time()-t0:.0f}s", file=sys.stderr)

idx = np.arange(len(y))
pn, pg = P[idx, y], G[idx, y]
conf = G.max(1)
half = len(y) // 2
fit, test = slice(0, half), slice(half, None)
# bytes covered by the test half (BPE units cover a variable number of bytes)
if V == 256:
    test_bytes = len(y) - half
else:
    import glob
    tb = glob.glob(args.run.rsplit("_s", 1)[0] + "_s*_tokbytes.npy")  # same tokenizer for every seed
    if tb:
        test_bytes = int(np.load(tb[0])[half:].sum())
    else:
        test_bytes = n_bytes * (len(y) - half) / len(y)
        print("warning: no token byte lengths; using an average", file=sys.stderr)
bits = lambda p, s: -np.log2(np.clip(p[s], 1e-12, 1)).sum()

bins = np.minimum((conf * 10).astype(int), 9)
grid = np.linspace(0, 1, 41)
lam = np.zeros(10)
for b in range(10):
    m = (bins[fit] == b)
    if m.sum():
        lam[b] = grid[np.argmin([bits(((1 - g) * pn[fit] + g * pg[fit])[m], slice(None)) for g in grid])]
mix = (1 - lam[bins]) * pn + lam[bins] * pg
g1 = grid[np.argmin([bits((1 - g) * pn + g * pg, fit) for g in grid])]
mix1 = (1 - g1) * pn + g1 * pg

res = dict(run=meta["tag"], order=N,
           neural_bpb=bits(pn, test) / test_bytes,
           memory_only_bpb=bits(pg, test) / test_bytes,
           mix_fixed_bpb=bits(mix1, test) / test_bytes, mix_fixed_lambda=float(g1),
           mix_gated_bpb=bits(mix, test) / test_bytes, gate_lambdas=lam.round(3).tolist())
# skipping: where the memory is very sure, use it alone and skip the neural network
for tau in (0.9, 0.95, 0.99):
    skip = conf > tau
    p_skip = np.where(skip, pg, mix)
    res[f"skip@{tau}"] = dict(fraction_skipped=float(skip[test].mean()), bpb=bits(p_skip, test) / test_bytes)
# fully online blend over the WHOLE validation set, nothing fitted in advance: one blend weight per
# memory-confidence bin, learned by online gradient steps on log-loss AFTER each symbol is scored
def online_blend(pn, pg, bins, lr=0.02):
    lam = np.full(10, 0.5); out = np.empty_like(pn)
    for t in range(len(pn)):
        b = bins[t]; m = (1 - lam[b]) * pn[t] + lam[b] * pg[t]; out[t] = m
        lam[b] = min(0.999, max(0.001, lam[b] + lr * (pg[t] - pn[t]) / max(m, 1e-12)))
    return out
full_bytes = n_bytes
res["full_val_neural_bpb"] = bits(pn, slice(None)) / full_bytes
res["full_val_online_blend_bpb"] = bits(online_blend(pn, pg, bins), slice(None)) / full_bytes
print(json.dumps(res, indent=1))
json.dump(res, open(args.run + "_mix.json", "w"), indent=1)
