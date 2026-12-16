"""Train one model for a fixed wall-clock budget on CPU, then save per-position probabilities on the
validation set so every model can be scored in bits per byte (bpb) on exactly the same text.

usage: python train.py {bpe,byte,patch,bytemem,patchmem,patchgate} --minutes 6 --seed 0
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from models import GPT, PatchByte, nparams

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=["bpe", "byte", "patch", "bytemem", "patchmem", "patchgate"])
ap.add_argument("--minutes", type=float, default=6)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", default="/tmp/data/input.txt")
ap.add_argument("--out", default="/tmp/runs")
ap.add_argument("--span", type=int, default=256, help="bytes of context (BPE gets the same number of bytes on average)")
ap.add_argument("--d", type=int, default=256)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--mem", choices=["loo", "online"], default="loo", help="memory used during training")
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)
torch.set_num_threads(4)
os.makedirs(args.out, exist_ok=True)
tag = f"{args.kind}{'_on' if args.mem == 'online' else ''}_d{args.d}_L{args.layers}_s{args.seed}"

raw = open(args.data, "rb").read()
n = int(len(raw) * 0.9)
train_b, val_b = raw[:n], raw[n:]

if args.kind == "bpe":
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator([train_b.decode()], trainers.BpeTrainer(vocab_size=1024, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    enc = lambda b: np.array(tok.encode(b.decode()).ids, dtype=np.int64)
    tr, va = enc(train_b), enc(val_b)
    assert tok.decode(va.tolist()).encode() == val_b, "BPE must be lossless for a fair bpb"
    V = tok.get_vocab_size()
    bytes_per_tok = len(train_b) / len(tr)
    ctx = int(round(args.span / bytes_per_tok))
    model = GPT(V, ctx, d=args.d, layers=args.layers)
else:
    tr = np.frombuffer(train_b, dtype=np.uint8).astype(np.int64)
    va = np.frombuffer(val_b, dtype=np.uint8).astype(np.int64)
    V, ctx, bytes_per_tok = 256, args.span, 1.0
    model = PatchByte(ctx, dg=args.d, lg=args.layers) if args.kind.startswith("patch") else GPT(256, ctx, d=args.d, layers=args.layers)
if args.kind.endswith("mem") or args.kind == "patchgate":  # network builds on the free memory's log-probs
    mem_tr = torch.from_numpy(np.load("/tmp/memcache/train_logp.npy" if args.mem == "loo" else "/tmp/memcache/train_logp_online.npy"))
    mem_va = torch.from_numpy(np.load("/tmp/memcache/val_logp.npy"))
print(f"{tag}: params={nparams(model):,} vocab={V} ctx={ctx} units bytes/unit={bytes_per_tok:.2f}", flush=True)

if args.kind == "patchgate":  # learned per-byte trust in the memory: p = (1-g) p_net + g p_mem
    model.gate = torch.nn.Linear(128, 1)
    torch.nn.init.constant_(model.gate.bias, -1.0)


def gate_mix(xb, mem_logp):
    lg, h = model(xb, hidden=True)
    g = model.gate(torch.cat([h], -1)).squeeze(-1).unsqueeze(-1)
    return torch.logaddexp(F.logsigmoid(-g) + F.log_softmax(lg, -1), F.logsigmoid(g) + F.log_softmax(mem_logp, -1))


def logits_targets(xb, ix=None):
    """GPT predicts x[1:] from x[:-1]; PatchByte predicts every byte of x itself (causal inside)."""
    if args.kind == "patch":
        return model(xb), xb
    if args.kind == "patchmem":
        pos = ix.unsqueeze(1) + torch.arange(xb.shape[1]).unsqueeze(0)
        return model(xb) + mem_tr[pos].float(), xb
    if args.kind == "patchgate":
        pos = ix.unsqueeze(1) + torch.arange(xb.shape[1]).unsqueeze(0)
        return gate_mix(xb, mem_tr[pos].float()), xb
    if args.kind == "bytemem":
        pos = ix.unsqueeze(1) + torch.arange(1, xb.shape[1]).unsqueeze(0)
        return model(xb[:, :-1]) + mem_tr[pos].float(), xb[:, 1:]
    return model(xb[:, :-1]), xb[:, 1:]

L = ctx if args.kind.startswith("patch") else ctx + 1
trt = torch.from_numpy(tr)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
B, budget = 32, args.minutes * 60
t0, step, log = time.time(), 0, []
while True:
    el = time.time() - t0
    if el > budget:
        break
    lr = 1e-3 * min(1, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, el / budget))))
    for g in opt.param_groups:
        g["lr"] = lr
    ix = torch.randint(len(trt) - L, (B,))
    xb = torch.stack([trt[i:i + L] for i in ix])
    lg, tg = logits_targets(xb, ix)
    loss = F.cross_entropy(lg.reshape(-1, V), tg.reshape(-1))
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    step += 1
    if step % 100 == 0:
        bpb = loss.item() / math.log(2) / bytes_per_tok
        log.append((round(el), step, bpb))
        print(f"  {el:5.0f}s step {step} train bpb≈{bpb:.3f}", flush=True)

# ---- evaluation: non-overlapping windows over the whole validation set ----
model.eval()
vat = torch.from_numpy(va)
probs, nll = [], 0.0
t1 = time.time()
with torch.no_grad():
    if args.kind.startswith("patch"):
        pad = (-len(vat)) % ctx
        seq = torch.cat([vat, torch.zeros(pad, dtype=torch.long)])
        for i in range(0, len(seq), ctx * 16):
            xb = seq[i:i + ctx * 16].view(-1, ctx)
            if args.kind in ("patchmem", "patchgate"):
                m = mem_va[i:i + ctx * 16].float()
                m = torch.cat([m, torch.zeros(xb.numel() - len(m), 256)]).view(*xb.shape, 256)
                lg = model(xb).float() + m if args.kind == "patchmem" else gate_mix(xb, m)
            else:
                lg = model(xb).float()
            p = F.softmax(lg, -1).reshape(-1, 256)
            probs.append(p)
        P = torch.cat(probs)[:len(vat)]
        targets = vat
    else:
        # first unit is given (scored with a uniform prior), then windows of ctx predictions
        starts = list(range(0, len(vat) - 1, ctx))
        for s in starts:
            xb = vat[s:s + ctx + 1].unsqueeze(0)
            lg = model(xb[:, :-1]).float()
            if args.kind == "bytemem":
                lg = lg + mem_va[s + 1:s + xb.shape[1]].float()
            probs.append(F.softmax(lg, -1)[0])
        P = torch.cat([torch.full((1, V), 1.0 / V), torch.cat(probs)])
        targets = vat
eval_s = time.time() - t1
pt = P[torch.arange(len(targets)), targets].clamp_min(1e-12)
bpb = (-torch.log2(pt).sum() / len(val_b)).item()
print(f"{tag}: VAL bpb={bpb:.4f}  eval {len(val_b)/eval_s:,.0f} bytes/s  steps={step}", flush=True)

# generation speed (no KV cache for anyone, so it is a like-for-like comparison)
with torch.no_grad():
    if args.kind.startswith("patch"):
        y = vat[:ctx].clone().unsqueeze(0); t2 = time.time(); nb = 64
        for _ in range(nb):
            y = torch.cat([y[:, 1:], torch.zeros(1, 1, dtype=torch.long)], 1)
            # predict the last byte: pad to a full patch grid already satisfied since length = ctx
            p = F.softmax(model(y)[0, -1], -1); y[0, -1] = torch.multinomial(p, 1)
        gen_bps = nb / (time.time() - t2)
    else:
        x = vat[:ctx].clone().unsqueeze(0); t2 = time.time(); nu = 64
        for _ in range(nu):
            p = F.softmax(model(x[:, -ctx:])[0, -1], -1)
            x = torch.cat([x, torch.multinomial(p, 1).view(1, 1)], 1)
        gen_bps = nu * bytes_per_tok / (time.time() - t2)
print(f"{tag}: generation ≈{gen_bps:.0f} bytes/s", flush=True)

np.save(f"{args.out}/{tag}_probs.npy", P.numpy().astype(np.float32))
np.save(f"{args.out}/{tag}_targets.npy", targets.numpy())
np.save(f"{args.out}/{tag}_train.npy", tr)
if args.kind == "bpe":  # bytes covered by each validation token, for exact per-byte scoring of any slice
    np.save(f"{args.out}/{tag}_tokbytes.npy", np.array([len(tok.decode([t]).encode()) for t in va]))
json.dump(dict(tag=tag, kind=args.kind, params=nparams(model), steps=step, minutes=args.minutes, val_bpb=bpb,
               eval_bytes_per_s=len(val_b) / eval_s, gen_bytes_per_s=gen_bps, bytes_per_unit=bytes_per_tok,
               vocab=V, ctx=ctx, log=log), open(f"{args.out}/{tag}.json", "w"), indent=1)
