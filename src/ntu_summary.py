"""Summarise the NTU head-to-head: concatenate per-fold NTU OOF files, compare with our models on the SAME test rows.
Usage: python ntu_summary.py <ntu_prefix> <out_json> <name=our_oof_prefix> [<name=our_oof_prefix> ...]"""
import sys, glob, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
pre, out = sys.argv[1], sys.argv[2]
N = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pre + "_fold*_oof.csv.gz"))], ignore_index=True)
res = {"ntu_folds": sorted(N.fold.unique().tolist()), "n_rows": len(N), "n_vehicles": int(N.car.nunique())}
r = lambda d: float(np.sqrt(np.mean((d.pred - d.y) ** 2)))
res["NTU"] = {"rmse": r(N), "fold": {int(k): r(g) for k, g in N.groupby("fold")}, "bias": float((N.pred - N.y).mean())}
for spec in sys.argv[3:]:
    name, p = spec.split("=", 1)
    O = pd.read_csv(p + "_oof.csv.gz", usecols=["idx", "fold", "car", "y", "pred"])
    O = O[O.fold.isin(N.fold.unique())]
    M = N.merge(O[["idx", "pred"]].rename(columns={"pred": "p2"}), on="idx")
    g = M.assign(e1=(M.pred - M.y) ** 2, e2=(M.p2 - M.y) ** 2).groupby("car")[["e1", "e2"]].mean() ** .5
    d = g.e2 - g.e1
    res[name] = {"rows_matched": len(M), "rmse": float(np.sqrt(np.mean((M.p2 - M.y) ** 2))), "rmse_NTU_same_rows": float(np.sqrt(np.mean((M.pred - M.y) ** 2))),
                 "share_vehicles_better_than_NTU": float((d < 0).mean()), "wilcoxon_p": float(wilcoxon(d).pvalue) if len(d) > 5 else None}
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))
