"""Per-snippet summary features for EVBattery capacity estimation.
Channel order (verified on raw snippets): 0 mean cell V, 1 current, 2 SOC, 3 max cell V,
4 min cell V, 5 max temp, 6 min temp, 7 time (s)."""
import sys, glob, numpy as np, pandas as pd

def snippet_features(x):  # x: (n,128,8) float32
    v, i, soc, vmax, vmin, tmax, tmin, t = [x[:, :, k] for k in range(8)]
    dt = np.diff(t, axis=1); dt = np.where(dt > 0, dt, np.nan)
    ah = np.nansum(np.abs(i[:, 1:]) * dt, axis=1) / 3600.0          # charge throughput in window
    dsoc = soc[:, -1] - soc[:, 0]
    dv = v[:, -1] - v[:, 0]
    f = {
        "v_mean": v.mean(1), "v_std": v.std(1), "v_start": v[:, 0], "v_end": v[:, -1], "dv": dv,
        "i_mean": i.mean(1), "i_std": i.std(1), "i_abs_mean": np.abs(i).mean(1),
        "soc_start": soc[:, 0], "soc_end": soc[:, -1], "dsoc": dsoc,
        "spread_mean": (vmax - vmin).mean(1), "spread_max": (vmax - vmin).max(1),
        "tmax_mean": tmax.mean(1), "tmin_mean": tmin.mean(1), "tspread_mean": (tmax - tmin).mean(1),
        "duration": t[:, -1] - t[:, 0], "ah": ah,
        "ah_per_dsoc": np.where(np.abs(dsoc) > 0.5, ah / np.maximum(np.abs(dsoc), 0.5) * 100.0, np.nan),  # Ah per 100% SOC
        "dv_per_ah": np.where(ah > 0.05, dv / ah, np.nan),
    }
    return pd.DataFrame(f)

def build(cons_dir, labelled_only=True):
    meta = pd.read_csv(f"{cons_dir}/meta.csv")
    out = []
    for p in sorted(glob.glob(f"{cons_dir}/x_part*.npy")):
        part = int(p[-7:-4])
        mm = meta[meta.part == part]
        if labelled_only: mm = mm[mm.capacity > 0]
        if mm.empty: continue
        x = np.load(p, mmap_mode="r")[mm.row.values]
        f = snippet_features(np.asarray(x, dtype=np.float32))
        f.index = mm.index
        out.append(pd.concat([mm[["car", "charge_segment", "mileage", "capacity", "label"]], f], axis=1))
    return pd.concat(out)

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    df = build(src); df.to_pickle(dst); print(dst, df.shape)
