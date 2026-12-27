"""One-shot (k-shot) per-vehicle calibration from saved OOF predictions — the 'one workshop check' scenario.
For each held-out vehicle: order charge events by mileage; the first k labelled events act as reference checks.
offset = mean(label - prediction) over those events (shrunk toward 0 by n/(n+lam) to avoid over-correcting
from a single noisy label); later events get pred + offset. Scored ONLY on events after the references,
against the uncorrected prediction on the same events. No retraining, only past labels are used.
Usage: python oneshot_calib.py <prefix> [<prefix> ...]"""
import sys, json, numpy as np, pandas as pd
def run(prefix, k, lam):
    df = pd.read_csv(prefix + "_oof.csv.gz", usecols=["car", "charge_segment", "mileage", "y", "pred"])
    ev = df.groupby(["car", "charge_segment"]).agg(y=("y", "mean"), pred=("pred", "mean"), mileage=("mileage", "mean")).reset_index()
    ev = ev.sort_values(["car", "mileage"]); ev["rank"] = ev.groupby("car").cumcount()
    ref = ev[ev["rank"] < k].groupby("car").apply(lambda g: (g.y - g.pred).mean() * len(g) / (len(g) + lam), include_groups=False).rename("off")
    later = ev[ev["rank"] >= k].join(ref, on="car")
    r0 = np.sqrt(np.mean((later.pred - later.y) ** 2)); r1 = np.sqrt(np.mean((later.pred + later.off - later.y) ** 2))
    pv0 = later.assign(e=(later.pred - later.y) ** 2).groupby("car").e.mean() ** 0.5
    pv1 = later.assign(e=(later.pred + later.off - later.y) ** 2).groupby("car").e.mean() ** 0.5
    return {"run": prefix.split("/")[-1], "k": k, "shrink_lam": lam, "events_scored": int(len(later)),
            "rmse_before": round(float(r0), 4), "rmse_after": round(float(r1), 4),
            "p90_vehicle_before": round(float(pv0.quantile(0.9)), 4), "p90_vehicle_after": round(float(pv1.quantile(0.9)), 4),
            "worst_vehicle_before": round(float(pv0.max()), 4), "worst_vehicle_after": round(float(pv1.max()), 4)}
if __name__ == "__main__":
    for p in sys.argv[1:]:
        for k, lam in ((1, 0.0), (1, 1.0), (3, 1.0), (10, 1.0)):
            print(json.dumps(run(p, k, lam)))
