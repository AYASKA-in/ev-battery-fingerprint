"""Causal vehicle-context features ("battery fingerprint") from each vehicle's own UNLABELLED charging history.
For every snippet, rolling medians of selected per-snippet features over that vehicle's previous W snippets
(ordered by mileage, then charge event), including the current one. Only past/present data of the same vehicle
is used, and no labels: deployable on a live telemetry stream and free of label leakage.
Uses ALL snippets (labelled and unlabelled) of the dataset, which gives context to sparsely labelled vehicles.
Usage: python context_feats.py <consolidated_dir> <feats_labelled_pkl> <out_pkl> [--window 300]"""
import argparse, glob, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_evb import snippet_features

p = argparse.ArgumentParser(); p.add_argument("src"); p.add_argument("feats"); p.add_argument("out")
p.add_argument("--window", type=int, default=300); p.add_argument("--anchor", type=int, default=0); a = p.parse_args()
CTX = ["ah_per_dsoc", "dv_per_ah", "v_mean", "spread_mean", "tmax_mean", "i_abs_mean", "soc_start", "dsoc"]

meta = pd.read_csv(f"{a.src}/meta.csv")
parts = []
for path in sorted(glob.glob(f"{a.src}/x_part*.npy")):
    part = int(path[-7:-4]); mm = meta[meta.part == part]
    x = np.load(path, mmap_mode="r"); out = []
    for s in range(0, len(mm), 50000):
        sub = mm.iloc[s:s + 50000]
        f = snippet_features(np.asarray(x[sub.row.values], dtype=np.float32))[CTX]; f.index = sub.index; out.append(f)
    parts.append(pd.concat(out))
allf = pd.concat(parts).join(meta[["car", "mileage", "charge_segment", "file_id"]])
allf["charge_segment"] = pd.to_numeric(allf.charge_segment, errors="coerce")
allf = allf.sort_values(["car", "mileage", "charge_segment", "file_id"])
ctx = allf.groupby("car")[CTX].transform(lambda s: s.rolling(a.window, min_periods=30).median())
ctx.columns = [f"ctx_{c}" for c in CTX]
ctx["ctx_n_hist"] = allf.groupby("car").cumcount() + 1
if a.anchor:   # label-independent, strictly causal anchor (identical to the serving code): fingerprint at the vehicle's 100th snippet;
    # snippets before it use their own fingerprint (drift 0)
    cols = [f"ctx_{c}" for c in CTX]; first = ctx[ctx.ctx_n_hist >= 100].groupby(allf.loc[ctx.ctx_n_hist >= 100, "car"])[cols].transform("first")
    A = ctx[cols].copy(); A.loc[first.index] = first.values
    for c in CTX: ctx[f"anc_{c}"] = A[f"ctx_{c}"]
F = pd.read_pickle(a.feats)
F = F.join(ctx, how="left")
F.to_pickle(a.out); print(a.out, F.shape, "ctx missing frac", round(F["ctx_ah_per_dsoc"].isna().mean(), 3))
