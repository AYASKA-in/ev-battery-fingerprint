"""A2b (EXPLORATORY, post hoc): one-sided ageing rule. pred = R inside the training mileage range; beyond it, pred = min(R, X)
(capacity cannot recover, so the extrapolating model may only pull the estimate DOWN)."""
import sys, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
src, blend, split = sys.argv[1:4]
meta = pd.read_csv(f"{src}/meta.csv"); meta = meta[meta.capacity > 0].reset_index(drop=True)
D = pd.read_csv(blend + "_oof.csv.gz"); out = np.zeros(len(D), bool)
for k, (tr, te) in enumerate(GroupKFold(5).split(meta, groups=meta.car.values)):
    if split == "latelife":
        cut = np.percentile(meta.mileage.values[tr], 60); tr = tr[meta.mileage.values[tr] < cut]
    hi = np.percentile(meta.mileage.values[tr], 99); m = D.fold.values == k
    out[m] = meta.mileage.values[D.idx.values[m]] > hi
p = np.where(out, np.minimum(D.pR, D.pX), D.pR); e = p - D.y
v = pd.DataFrame({"c": D.car, "e": e ** 2}).groupby("c").e.mean() ** .5
fr = [float(np.sqrt(np.mean(e[D.fold == k] ** 2))) for k in sorted(D.fold.unique())]
print(blend, "outside", round(out.mean(), 3), "rmse", round(float((e ** 2).mean() ** .5), 3), "fold", round(np.mean(fr), 3), "+-", round(np.std(fr), 3),
      "bias", round(float(e.mean()), 3), "worst", round(float(v.max()), 2))
D.assign(pred=p, outside=out).to_csv(blend + "_A2b_oof.csv.gz", index=False, compression="gzip")
