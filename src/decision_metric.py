"""Decision-level metric: can the estimator flag vehicles whose capacity has fallen below a threshold?
For each vehicle: causal 5,000 km fused estimate and fused label at its LAST observed mileage. Threshold = fraction of the dataset's nominal
capacity (nominal = 95th percentile of all labels). Reports recall, precision, F1 and missed low-capacity vehicles for R and the rule."""
import sys, numpy as np, pandas as pd
f, nominal = sys.argv[1], float(sys.argv[2])
D = pd.read_csv(f).sort_values(["car", "mileage"])
def last_fused(col, W=5000):
    out = {}
    for c, g in D.groupby("car"):
        m = g.mileage.values; sel = m > m[-1] - W; out[c] = (g[col].values[sel].mean(), g.y.values[sel].mean())
    return pd.DataFrame(out, index=["p", "y"]).T
for frac in (0.90, 0.85, 0.80):
    T = frac * nominal; line = [f"{f.split('/')[-1][:24]} threshold {frac:.0%} ({T:.1f} Ah):"]
    for nm in ("pR", "pred"):
        L = last_fused(nm); pos = L.y < T; flag = L.p < T
        tp = int((pos & flag).sum()); fn = int((pos & ~flag).sum()); fp = int((~pos & flag).sum())
        rec = tp / max(1, tp + fn); prec = tp / max(1, tp + fp)
        line.append(f"{'R' if nm=='pR' else 'rule'}: low {int(pos.sum())}/{len(L)}, caught {tp}, missed {fn}, false {fp}, recall {rec:.2f}, precision {prec:.2f}")
    print("  ".join(line))
