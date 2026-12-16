"""Collect every finished run into one markdown table (runs memory_mix.py where needed)."""
import glob, json, os, subprocess, sys

rows = []
for j in sorted(glob.glob("/tmp/runs/*.json")):
    if j.endswith("_mix.json"):
        continue
    run = j[:-5]
    meta = json.load(open(j))
    if not os.path.exists(run + "_mix.json"):
        subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "memory_mix.py"), run],
                       check=True, capture_output=True)
    mix = json.load(open(run + "_mix.json"))
    rows.append((meta, mix))

print("| run | params | steps | model score, full val (weights frozen; mem/gate models read the online memory) | model, test half | + memory blend, test half | online blend, full val | skip network where memory conf>0.95 (share skipped), test half | eval bytes/s | gen bytes/s |")
print("|---|---|---|---|---|---|---|---|---|---|")
for m, x in rows:
    s = x["skip@0.95"]
    print(f"| {m['tag']} | {m['params']/1e6:.2f}M | {m['steps']} | {m['val_bpb']:.3f} | {x['neural_bpb']:.3f} | {x['mix_gated_bpb']:.3f} | "
          f"{x['full_val_online_blend_bpb']:.3f} | {s['bpb']:.3f} ({s['fraction_skipped']:.0%}) | {m['eval_bytes_per_s']:,.0f} | {m['gen_bytes_per_s']:,.0f} |")
