"""Smoothing control for idea B: does c_hat beat simply smoothing the reference prediction R per vehicle (causal rolling mean over the last k
charge events)? Compare, at matched event-level jitter, the error against each event's label and the error of the de-biased estimate."""
import sys, numpy as np, pandas as pd
for f in sys.argv[1:]:
    D = pd.read_csv(f)
    ev = D.groupby(["car", "ev"]).agg(m=("mileage", "mean"), y=("y", "first"), R=("pR", "mean"), c=("c_hat", "mean"), b=("b", "mean"),
                                      B=("pB_raw", "mean")).reset_index().sort_values(["car", "m"])
    jit = lambda s: float(s.groupby(ev.car).diff().abs().median())
    r = lambda p: float(np.sqrt(np.mean((p - ev.y) ** 2)))
    line = [f.split("/")[-1][:22], f"c_hat jitter {jit(ev.c):.3f}  event RMSE: R {r(ev.R):.3f}  B=c+b {r(ev.B):.3f}"]
    for k in (2, 3, 5, 8, 12):
        Rs = ev.groupby("car").R.transform(lambda s: s.rolling(k, min_periods=1).mean())
        Rsb = Rs + ev.b
        line.append(f"| R smoothed k={k}: jitter {jit(Rs):.3f} RMSE {r(Rs):.3f} (+b {r(Rsb):.3f})")
    print("  ".join(line))
