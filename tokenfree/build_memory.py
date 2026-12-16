"""Precompute the free memory's prediction for every byte.
train: leave-one-out (the byte being predicted is removed from the counts, so no answer leakage),
       and a strictly causal version (counts only from earlier text), which matches how val is scored.
val:   strictly online (counts from training text + validation bytes already read).
Saves log-probabilities as float16: /tmp/memcache/{train,train_online,val}_logp*.npy
"""
import os, sys, time
import numpy as np
from memory import Memory

N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
raw = open("/tmp/data/input.txt", "rb").read()
n = int(len(raw) * 0.9)
tr, va = list(raw[:n]), list(raw[n:])
os.makedirs("/tmp/memcache", exist_ok=True)
t0 = time.time()
mem = Memory(256, N)
for i in range(len(tr)):
    mem.add(tr[max(0, i - N):i], tr[i])
out = np.zeros((len(tr), 256), dtype=np.float16)
for i in range(len(tr)):
    out[i] = np.log(np.maximum(mem.dist_loo(tr[max(0, i - N):i], tr[i]), 1e-6))
    if i % 200000 == 0:
        print(i, f"{time.time()-t0:.0f}s", flush=True)
np.save("/tmp/memcache/train_logp.npy", out)
# strictly causal version for training: counts only from text that comes before each position
on = Memory(256, N)
for i in range(len(tr)):
    h = tr[max(0, i - N):i]
    out[i] = np.log(np.maximum(on.dist(h), 1e-6))
    on.add(h, tr[i])
np.save("/tmp/memcache/train_logp_online.npy", out)
out = np.zeros((len(va), 256), dtype=np.float16)
for i in range(len(va)):
    h = va[max(0, i - N):i]
    out[i] = np.log(np.maximum(mem.dist(h), 1e-6))
    mem.add(h, va[i])
np.save("/tmp/memcache/val_logp.npy", out)
print("done", f"{time.time()-t0:.0f}s")
