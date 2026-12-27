"""Exp 10 (idea C): vehicle-level conformal intervals with a label-free difficulty score and abstention.
Input: an A2b OOF file (y, pred, pR, pX, s, fold, car). Cross-conformal by fold: calibration = vehicles in the other folds.
Two-level (vehicle) guarantee: per calibration vehicle take the beta-quantile of normalised residuals; the interval multiplier is the
(1-alpha) quantile of those across vehicles, so ~(1-alpha) of unseen vehicles get >= beta of their rows covered.
Difficulty sigma = 1 + c1*|pR - pX| + c2*s  (model disagreement + distance outside training support; both label-free).
Abstain: rows whose sigma exceeds the calibration (1-abstain) quantile are flagged instead of given an interval."""
import sys, numpy as np, pandas as pd
f = sys.argv[1]; alpha, beta = 0.1, 0.9
D = pd.read_csv(f)
def run(c1, c2, abstain):
    sig = 1 + c1 * np.abs(D.pR - D.pX).values + c2 * D.s.values
    r = np.abs(D.y - D.pred).values / sig; half = np.full(len(D), np.nan); keep = np.ones(len(D), bool)
    for k in D.fold.unique():
        cal = D.fold.values != k; te = ~cal
        q_v = pd.Series(r[cal]).groupby(D.car.values[cal]).quantile(beta)
        mult = np.quantile(q_v.values, 1 - alpha)
        half[te] = mult * sig[te]
        if abstain > 0: keep[te] = sig[te] <= np.quantile(sig[cal], 1 - abstain)
    cov = np.abs(D.y - D.pred).values <= half
    m = keep
    vc = pd.Series(cov[m]).groupby(D.car.values[m]).mean()
    return {"veh_cov>=0.9": round(float((vc >= beta).mean()), 3), "row_cov": round(float(cov[m].mean()), 3),
            "median_width": round(float(np.median(2 * half[m])), 2), "mean_width": round(float(np.mean(2 * half[m])), 2),
            "abstained": round(float(1 - m.mean()), 3)}
for name, args in (("constant width", (0, 0, 0)), ("disagreement", (1, 0, 0)), ("disagreement+support", (1, 0.5, 0)),
                   ("disagreement+support, abstain 5%", (1, 0.5, 0.05))):
    print(f.split("/")[-1][:24], name, run(*args))
