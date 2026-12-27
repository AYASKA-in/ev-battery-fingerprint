"""Paired comparison of two runs on the SAME held-out vehicles (vehicle is the unit: snippets within a
charging event/vehicle are not independent). Reports per-vehicle RMSE difference, share of vehicles improved,
Wilcoxon signed-rank p-value, and a vehicle-bootstrap 95% CI of the pooled RMSE difference.
Usage: python compare_oof.py <prefix_A> <prefix_B>   (B is the candidate; negative diff = B better)"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
A = pd.read_csv(sys.argv[1] + "_oof.csv.gz", usecols=["idx", "car", "y", "pred"])
B = pd.read_csv(sys.argv[2] + "_oof.csv.gz", usecols=["idx", "car", "y", "pred"])
M = A.merge(B, on=["idx", "car", "y"], suffixes=("_a", "_b"))
assert len(M) == len(A) == len(B), "runs do not cover the same rows"
M["ea"] = (M.pred_a - M.y) ** 2; M["eb"] = (M.pred_b - M.y) ** 2
pv = M.groupby("car")[["ea", "eb"]].mean().pipe(np.sqrt)
d = pv.eb - pv.ea
rng = np.random.default_rng(0); cars = pv.index.values; boot = []
G = M.groupby("car")[["ea", "eb"]].agg(["sum", "count"])
for _ in range(2000):
    s = rng.choice(cars, len(cars), replace=True); g = G.loc[s]
    boot.append(np.sqrt(g[("eb", "sum")].sum() / g[("eb", "count")].sum()) - np.sqrt(g[("ea", "sum")].sum() / g[("ea", "count")].sum()))
out = {"A": sys.argv[1].split("/")[-1], "B": sys.argv[2].split("/")[-1], "n_vehicles": int(len(pv)),
       "rmse_A": round(float(np.sqrt(M.ea.mean())), 4), "rmse_B": round(float(np.sqrt(M.eb.mean())), 4),
       "median_vehicle_diff": round(float(d.median()), 4), "share_vehicles_improved": round(float((d < 0).mean()), 3),
       "wilcoxon_p": float(wilcoxon(pv.eb, pv.ea).pvalue), "boot95_rmse_diff": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)]}
print(json.dumps(out))
