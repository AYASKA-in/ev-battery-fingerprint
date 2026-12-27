"""Stream an EVBattery tar.gz and write consolidated float32 arrays + metadata (no per-file extraction)."""
import sys, tarfile, time, numpy as np, pandas as pd, os
sys.path.insert(0, os.path.dirname(__file__))
from evb_io import load_snippet
src, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
CH = 50000
buf, meta, part, n, t0 = [], [], 0, 0, time.time()
def flush():
    global buf, part
    if buf:
        np.save(f"{outdir}/x_part{part:03d}.npy", np.stack(buf).astype(np.float32)); part += 1; buf = []
tf = tarfile.open(src, "r|gz")
for m in tf:
    if m.name.endswith("label.csv"):
        open(f"{outdir}/vehicle_labels.csv", "wb").write(tf.extractfile(m).read()); continue
    if not m.name.endswith(".pkl"): continue
    x, md = load_snippet(tf.extractfile(m).read())
    buf.append(x); d = dict(md); d["file_id"] = int(os.path.basename(m.name)[:-4]); d["part"] = part; d["row"] = len(buf) - 1
    meta.append(d); n += 1
    if len(buf) == CH: flush()
    if n % 50000 == 0: print(n, round(time.time() - t0), "s", flush=True)
flush()
pd.DataFrame(meta).to_csv(f"{outdir}/meta.csv", index=False)
print("done", n, "snippets", round(time.time() - t0), "s")
