"""Partial dependence of the learned label-bias b(z) (idea B), backfit on ALL labelled events of one dataset (descriptive only)."""
import sys, numpy as np, pandas as pd
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "/tmp/x", "vehicle5", "0"]
src = sys.argv[1]
exec(open("/home/claude/code/exp13_debias.py").read().split("def fit(")[0])
bfun, sdb, sdn = backfit(E.index.values)
print("sd bias", round(sdb, 3), "sd residual noise", round(sdn, 3))
for z in Z:
    qs = np.quantile(E[z], [0.05, 0.25, 0.5, 0.75, 0.95]); out = []
    for q in qs:
        X = E[Z].copy(); X[z] = q; out.append(float((bm_pd(X)).mean()))
    print(f"{z:10s} quantiles {np.round(qs,2)} -> mean bias {np.round(np.array(out)-np.mean(out),3)}")
