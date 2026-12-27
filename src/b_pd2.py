"""Partial dependence of the label-bias model b(z) on temperature and start SOC (descriptive; backfit on all labelled events) -> JSON."""
import sys, json, numpy as np, pandas as pd
src, fp, outj = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = [sys.argv[0], src, fp, "/tmp/x", "vehicle5", "0"]
exec(open("/home/claude/code/exp13_debias.py").read().split("def fit(")[0])
bfun, sdb, sdn = backfit(E.index.values)
res = {"sd_bias": sdb, "sd_noise": sdn}
for z in ("tmax", "soc_start"):
    qs = np.quantile(E[z], np.linspace(0.05, 0.95, 13)); vals = []
    for q in qs:
        X = E[Z].copy(); X[z] = q; vals.append(float(bm_pd(X).mean()))
    vals = np.array(vals); res[z] = {"x": qs.tolist(), "b": (vals - vals.mean()).tolist()}
json.dump(res, open(outj, "w")); print(outj, round(sdb, 3), round(sdn, 3))
