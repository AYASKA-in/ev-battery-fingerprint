"""Train a deployable bundle on the training vehicles of one vehicle-disjoint fold, then verify serving against the offline pipeline.
Checks (industrial "training/serving skew" test):
  1. offline batch prediction of the bundle on the held-out vehicles (accuracy sanity check);
  2. streaming replay of held-out vehicles snippet by snippet (ALL their snippets, labelled or not, in time order) through FleetEstimator;
     the features (summary, fingerprint, anchor, drift) and the predictions it produces for labelled snippets must equal the offline ones;
  3. latency per snippet and state size per vehicle.
Usage: python train_and_verify.py <consolidated_dir> <feats_ctx2_pkl> <bundle_out_dir> [fold] [n_replay_vehicles]"""
import sys, glob, json, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from soh_model import Bundle, FleetEstimator, HP, CTX
src, fpk, outd = sys.argv[1:4]; fold = int(sys.argv[4]) if len(sys.argv) > 4 else 0; nrep = int(sys.argv[5]) if len(sys.argv) > 5 else 3
rng = np.random.default_rng(0)
meta_all = pd.read_csv(f"{src}/meta.csv"); meta_all["charge_segment"] = pd.to_numeric(meta_all.charge_segment, errors="coerce")
lab = meta_all[meta_all.capacity > 0]; F = pd.read_pickle(fpk).loc[lab.index]
for c in CTX: F["dlt_" + c] = F["ctx_" + c] - F["anc_" + c]
F["mileage"] = lab.mileage.values; y = lab.capacity.values; car = lab.car.values
FEATS = [c for c in F.columns if c not in ("car", "charge_segment", "mileage", "capacity", "label") and not c.startswith(("anc_", "dlt_"))] + ["mileage"]
PC = ["mileage"] + [c for c in F.columns if c.startswith(("anc_", "dlt_"))]
FEATS_X = FEATS[:-1] + [c for c in PC if c != "mileage"] + ["mileage"]
pos = np.arange(len(lab)); tr_all, te = list(GroupKFold(5).split(lab, groups=car))[fold]
cars = np.unique(car[tr_all]); vc = rng.choice(cars, max(8, int(round(len(cars) * 0.2))), replace=False)
va = tr_all[np.isin(car[tr_all], vc)]; tr = tr_all[~np.isin(car[tr_all], vc)]
Fi = F.reset_index(drop=True)
def fit(target, cols):
    m = lgb.LGBMRegressor(**HP, random_state=0)
    m.fit(Fi.loc[tr, cols], target[tr], eval_set=[(Fi.loc[va, cols], target[va])], callbacks=[lgb.early_stopping(300, verbose=False)]); return m
R = fit(y, FEATS)
med = Fi.loc[tr, PC].median(); mu = Fi.loc[tr, PC].fillna(med).mean(); sd = Fi.loc[tr, PC].fillna(med).std() + 1e-9
Z = lambda idx: np.clip(((Fi.loc[idx, PC].fillna(med) - mu) / sd).values, -3, 3)
rg = Ridge(alpha=10.0).fit(Z(tr), y[tr]); base = lambda idx: rg.predict(Z(idx))
Xg = fit(y - np.r_[base(np.arange(len(Fi)))], FEATS_X)
m_star = float(np.percentile(lab.mileage.values[tr_all], 99))
B = Bundle(R, Xg, {"coef": rg.coef_, "intercept": rg.intercept_}, FEATS, FEATS_X, PC, mu, sd, med, m_star); B.save(outd)
B2 = Bundle.load(outd)                                                                  # verify the saved artefact, not the in-memory one
r_off, x_off, e_off = B2.predict_frame(Fi.loc[te])
rm = lambda p: float(np.sqrt(np.mean((p - y[te]) ** 2)))
res = {"fold": fold, "test_vehicles": int(len(np.unique(car[te]))), "offline_RMSE_R": rm(r_off), "offline_RMSE_rule": rm(e_off), "m_star_km": m_star,
       "rule_active_share": float((lab.mileage.values[te] > m_star).mean())}
# ---- streaming replay ----
parts = {int(f[-7:-4]): np.load(f, mmap_mode="r") for f in sorted(glob.glob(f"{src}/x_part*.npy"))}
est = FleetEstimator(B2, threshold_ah=0.85 * 45.0)
rep_cars = rng.choice(np.unique(car[te]), nrep, replace=False)
lab_pos = pd.Series(pos, index=lab.index)
fdiff, pdiff, lat, n_snip = [], [], [], 0
off_idx = {i: k for k, i in enumerate(te)}
for c in rep_cars:
    s = meta_all[meta_all.car == c].sort_values(["mileage", "charge_segment", "file_id"])
    for ix, rowm in s.iterrows():
        x = np.asarray(parts[int(rowm.part)][int(rowm.row)], dtype=np.float32)
        t0 = time.perf_counter(); out, row = est.ingest(c, x, float(rowm.mileage)); lat.append(time.perf_counter() - t0); n_snip += 1
        if rowm.capacity > 0:
            p = int(lab_pos[ix]); k = off_idx[p]; ref = Fi.loc[p]
            cols = FEATS[:-1] + [c2 for c2 in PC if c2 != "mileage"]
            a, b = row[cols].values[0].astype(float), ref[cols].values.astype(float)
            fdiff.append(np.nanmax(np.abs(np.where(np.isnan(a) & np.isnan(b), 0, a - b))))
            pdiff.append(max(abs(out["R"] - r_off[k]), abs(out["X"] - x_off[k]), abs(out["estimate"] - e_off[k])))
res.update({"replay_vehicles": [int(v) for v in rep_cars], "replay_snippets": n_snip, "labelled_rows_checked": len(pdiff),
            "max_feature_diff": float(np.nanmax(fdiff)), "max_prediction_diff_Ah": float(np.max(pdiff)),
            "latency_ms_median": 1000 * float(np.median(lat)), "latency_ms_p99": 1000 * float(np.percentile(lat, 99)),
            "state_per_vehicle": "300 x 8 floats + anchor (8) + <= one 5,000 km window of estimates"})
json.dump(res, open(f"{outd}/verification.json", "w"), indent=1); print(json.dumps(res, indent=1))
