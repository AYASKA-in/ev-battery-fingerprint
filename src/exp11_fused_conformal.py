"""Exp 11 (C on fused estimates): causal 5,000 km window fusion per vehicle, then vehicle-level cross-conformal intervals.
For each row (sorted by mileage within vehicle): fused prediction = mean of the vehicle's predictions in (m - W, m]; fused label = mean of
labels in the same window (the quantity a fleet acts on). Two-level guarantee as in exp10 (alpha 0.1, beta 0.9).
Optional difficulty: sigma = 1 + c * (fused std of predictions in the window / sqrt(n)) [label-free]."""
import sys, numpy as np, pandas as pd
f = sys.argv[1]; W = float(sys.argv[2]) if len(sys.argv) > 2 else 5000; alpha, beta = 0.1, 0.9
D = pd.read_csv(f).sort_values(["car", "mileage"]).reset_index(drop=True)
fp = np.empty(len(D)); fy = np.empty(len(D)); fs = np.empty(len(D))
for c, g in D.groupby("car"):
    m = g.mileage.values; p = g.pred.values; y = g.y.values; idx = g.index.values
    lo = np.searchsorted(m, m - W, side="right"); cp = np.r_[0, np.cumsum(p)]; cy = np.r_[0, np.cumsum(y)]; c2 = np.r_[0, np.cumsum(p * p)]
    hi = np.arange(1, len(m) + 1); n = hi - lo
    fp[idx] = (cp[hi] - cp[lo]) / n; fy[idx] = (cy[hi] - cy[lo]) / n
    fs[idx] = np.sqrt(np.maximum((c2[hi] - c2[lo]) / n - fp[idx] ** 2, 0) / n)
D["fp"], D["fy"], D["fs"] = fp, fy, fs
e = D.fp - D.fy
print(f.split("/")[-1][:26], f"W={W:.0f} fused RMSE {np.sqrt(np.mean(e**2)):.3f} bias {e.mean():.3f} (row RMSE {np.sqrt(np.mean((D.pred-D.y)**2)):.3f})")
for c in (0, 5):
    sig = 1 + c * D.fs.values; r = np.abs(e.values) / sig; half = np.zeros(len(D))
    for k in D.fold.unique():
        cal = D.fold.values != k
        mult = np.quantile(pd.Series(r[cal]).groupby(D.car.values[cal]).quantile(beta).values, 1 - alpha)
        half[~cal] = mult * sig[~cal]
    cov = np.abs(e.values) <= half; vc = pd.Series(cov).groupby(D.car.values).mean()
    print(f"   sigma c={c}: vehicles with >=90% covered {(vc >= beta).mean():.3f}, row coverage {cov.mean():.3f}, median width {np.median(2*half):.2f} Ah, mean {np.mean(2*half):.2f}")
