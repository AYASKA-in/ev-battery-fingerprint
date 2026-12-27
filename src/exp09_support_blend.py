"""Exp 09 (A2): support-aware switching between the reference model R and the extrapolating fade model X.
Reads two OOF files produced by exp03_oof.py with the SAME split/seed/validation settings, recomputes the folds, and builds a
support score per test row from training-fold rows only. Pre-registered rule: w = clip(s / scale, 0, 1), pred = (1-w) R + w X.
Usage: python exp09_support_blend.py <src> <feats_ctx_pkl> <oof_R_prefix> <oof_X_prefix> <split vehicle5|latelife> <out_prefix>"""
import sys, json, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
src, feats, pR, pX, split, out = sys.argv[1:7]

meta = pd.read_csv(f"{src}/meta.csv"); meta = meta[meta.capacity > 0]
F = pd.read_pickle(feats).loc[meta.index]; meta = meta.reset_index(drop=True); F = F.reset_index(drop=True)
# fingerprint drift = current fingerprint - vehicle's own early-life anchor (same definition as exp03 --fade)
cols = [c for c in F.columns if c.startswith("ctx_") and c != "ctx_n_hist"]
ok = F["ctx_n_hist"].values >= 100
tmp = F[cols].assign(car=meta.car.values, mil=meta.mileage.values)[ok].sort_values("mil")
A = tmp.groupby("car")[cols].first().reindex(meta.car.values).values
S = pd.DataFrame(F[cols].values - A, columns=["dlt_" + c[4:] for c in cols]); S["mileage"] = meta.mileage.values

R = pd.read_csv(pR + "_oof.csv.gz", usecols=["idx", "fold", "car", "y", "pred"]).rename(columns={"pred": "pR"})
X = pd.read_csv(pX + "_oof.csv.gz", usecols=["idx", "pred"]).rename(columns={"pred": "pX"})
D = R.merge(X, on="idx", how="inner"); assert len(D) == len(R) == len(X), "OOF files do not cover the same rows"

s = np.zeros(len(D))
for k, (tr, te) in enumerate(GroupKFold(5).split(meta, groups=meta.car.values)):
    if split == "latelife":
        cut = np.percentile(meta.mileage.values[tr], 60); tr = tr[meta.mileage.values[tr] < cut]
    St = S.iloc[tr]; lo = St.quantile(0.01); hi = St.quantile(0.99); sd = St.std() + 1e-9
    m = (D.fold.values == k); Z = S.iloc[D.idx.values[m]]
    exc = np.maximum((Z - hi) / sd, (lo - Z) / sd).clip(lower=0).fillna(0)
    s[m] = exc.max(axis=1).values
D["s"] = s

def rm(p): return float(np.sqrt(np.mean((p - D.y.values) ** 2)))
def summ(p):
    e = p - D.y.values; v = pd.DataFrame({"car": D.car, "e2": e ** 2}).groupby("car").e2.mean() ** 0.5
    fold = [float(np.sqrt(np.mean(e[D.fold.values == k] ** 2))) for k in sorted(D.fold.unique())]
    return {"rmse": rm(p), "fold_mean": float(np.mean(fold)), "fold_std": float(np.std(fold)), "bias": float(e.mean()),
            "worst_vehicle": float(v.max()), "p90_vehicle": float(v.quantile(0.9))}
res = {"R": summ(D.pR.values), "X": summ(D.pX.values), "share_outside": float((s > 0).mean()), "s_median_outside": float(np.median(s[s > 0])) if (s > 0).any() else 0.0}
for name, w in (("A2_primary_scale1", np.clip(s, 0, 1)), ("sens_scale0.5", np.clip(s / 0.5, 0, 1)),
                ("sens_scale2", np.clip(s / 2, 0, 1)), ("sens_hard", (s > 0).astype(float))):
    p = (1 - w) * D.pR.values + w * D.pX.values; res[name] = summ(p)
    if name == "A2_primary_scale1":
        D["pred"] = p; D["w"] = w
D[["idx", "fold", "car", "y", "pred", "pR", "pX", "s", "w"]].assign(mileage=meta.mileage.values[D.idx.values], charge_segment=meta.charge_segment.values[D.idx.values]).to_csv(out + "_oof.csv.gz", index=False, compression="gzip")
json.dump(res, open(out + "_summary.json", "w"), indent=1)
for k, v in res.items():
    print(k, {kk: round(vv, 3) for kk, vv in v.items()} if isinstance(v, dict) else round(v, 3))
