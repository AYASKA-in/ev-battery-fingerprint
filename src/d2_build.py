"""Second, independent dataset: 20 BAIC EU500 EVs (CATL NCM, 145 Ah nominal, 90 cells in series), ~29 months of charging records at ~8 s
(Deng et al., Applied Energy 339:120954, 2023; github.com/TengMichael/battery-charging-data-of-on-road-electric-vehicles, MIT licence).
Labels follow the authors' own extraction (capacity_extract.py): charging segments split at gaps > 10 s, >= 100 points, SOC never jumps
> 2 % or falls > 0.1 %; capacity = integrated charge / SOC change x 100. We keep segments with SOC change >= 20 % and 80-160 Ah.
IMPORTANT (non-circular design): because these labels are computed from current and SOC of the same segment, the estimator never sees the
current channel, the duration, or charge throughput of the snippet. Inputs are voltage, temperature and SOC level only (dV/dSOC-type
information). The age axis replacing odometer mileage is the vehicle's cumulative charge throughput up to the snippet (causal, all records).
Outputs: <out>/meta.csv (one row per 128-point snippet), <out>/feats.pkl (snippet features + causal fingerprint + causal anchor)."""
import glob, os, sys, numpy as np, pandas as pd
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
L, W, MINP, ANCH = 128, 300, 30, 100
CTX = ["v_mean", "spread_mean", "tmax_mean", "dv_per_dsoc", "soc_start", "dsoc"]
rows, feats = [], []
for f in sorted(glob.glob(f"{src}/*.csv"), key=lambda s: int(os.path.basename(s).strip("#.csv"))):
    car = int(os.path.basename(f).strip("#.csv"))
    d = pd.read_csv(f, encoding="utf-8-sig"); d.columns = ["n", "t", "soc", "pv", "i", "vmax", "vmin", "tmax", "tmin", "e_avail", "c_avail"]
    d["t"] = pd.to_datetime(d.t.astype(str), format="%Y%m%d%H%M%S", errors="coerce"); d = d.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    d["i"] = d.i.ffill()
    dt = d.t.diff().dt.total_seconds().fillna(0).values
    thr = np.cumsum(np.abs(d.i.values) * np.clip(dt, 0, 60) / 3600.0)            # causal cumulative throughput (Ah), the age axis
    seg = np.r_[0, np.cumsum(dt[1:] > 10)]
    for s, g in d.groupby(seg):
        if len(g) < 100: continue
        ds = np.diff(g.soc.values)
        if (ds > 2).any() or (ds < -0.1).any(): continue
        tsec = (g.t - g.t.iloc[0]).dt.total_seconds().values
        q = -np.trapezoid(g.i.values, tsec) / 3600.0; dsoc = g.soc.values[-1] - g.soc.values[0]
        if dsoc < 20: continue
        cap = q / dsoc * 100.0
        if not (80 <= cap <= 160): continue
        idx = g.index.values
        for k in range(0, len(g) - L + 1, L):                                        # non-overlapping 128-point snippets
            w = d.loc[idx[k:k + L]]; v = w.pv.values / 90.0; soc = w.soc.values
            dso = soc[-1] - soc[0]
            feats.append({"v_mean": v.mean(), "v_std": v.std(), "v_start": v[0], "v_end": v[-1], "dv": v[-1] - v[0],
                          "spread_mean": (w.vmax - w.vmin).mean(), "spread_max": (w.vmax - w.vmin).max(),
                          "vmax_mean": w.vmax.mean(), "vmin_mean": w.vmin.mean(),
                          "tmax_mean": w.tmax.mean(), "tmin_mean": w.tmin.mean(), "tspread_mean": (w.tmax - w.tmin).mean(),
                          "soc_start": soc[0], "soc_end": soc[-1], "dsoc": dso,
                          "dv_per_dsoc": (v[-1] - v[0]) / dso if dso > 0.5 else np.nan})
            rows.append({"car": car, "charge_segment": int(s), "t": w.t.iloc[0], "mileage": float(thr[idx[k]]), "capacity": cap})
    print("vehicle", car, "snippets so far", len(rows), flush=True)
meta = pd.DataFrame(rows); F = pd.DataFrame(feats)
order = meta.sort_values(["car", "t"]).index
ctx = F.loc[order, CTX].groupby(meta.loc[order, "car"]).transform(lambda s: s.rolling(W, min_periods=MINP).median()).sort_index()
for c in CTX: F["ctx_" + c] = ctx[c]
F["ctx_n_hist"] = meta.loc[order].groupby("car").cumcount().reindex(meta.index) + 1
first = F.loc[F.ctx_n_hist >= ANCH].assign(car=meta.car).sort_values("ctx_n_hist").groupby("car")[["ctx_" + c for c in CTX]].first()
for c in CTX:
    a = meta.car.map(first["ctx_" + c]); F["anc_" + c] = np.where(F.ctx_n_hist >= ANCH, a, F["ctx_" + c])
meta.to_csv(f"{out}/meta.csv", index=False); F.to_pickle(f"{out}/feats.pkl")
print("done", meta.shape, "vehicles", meta.car.nunique(), "capacity range", meta.capacity.min().round(1), meta.capacity.max().round(1))
