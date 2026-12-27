"""Exp 03 reliability harness: trains one model under one split protocol and SAVES every held-out prediction,
so leakage / overfitting / calibration / aggregation can be analysed afterwards without retraining.

Split protocols (all vehicle-disjoint):
  vehicle5  : 5-fold GroupKFold over vehicles of one dataset (same folds for every model)
  latelife  : vehicle5, but train only on snippets below the 60th mileage percentile of training vehicles,
              test only on test-vehicle snippets above it (new cars AND later life)
  cross     : train on all labelled vehicles of --train_src, test on all labelled vehicles of src (other OEM)

Usage: python exp03_oof.py <src_consolidated> <feats_pkl> <out_prefix> --model gbdt|lstm|inception|patchtst
       [--split vehicle5] [--loss mse|huber] [--epochs 12] [--seed 0] [--mileage 1]
       [--train_src DIR --train_feats PKL] [--max_rows N]"""
import argparse, json, os, sys, time, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser()
p.add_argument("src"); p.add_argument("feats"); p.add_argument("out")
p.add_argument("--model", default="gbdt"); p.add_argument("--split", default="vehicle5")
p.add_argument("--loss", default="mse"); p.add_argument("--epochs", type=int, default=12)
p.add_argument("--seed", type=int, default=0); p.add_argument("--mileage", type=int, default=1)
p.add_argument("--train_src"); p.add_argument("--train_feats")
p.add_argument("--max_rows", type=int, default=0); p.add_argument("--reg", type=int, default=0); p.add_argument("--linear_tree", type=int, default=0); p.add_argument("--prior", type=int, default=0); p.add_argument("--mono", type=int, default=0, help="monotone constraint: capacity non-increasing in mileage"); p.add_argument("--fade", type=int, default=0, help="self-referenced fade: anchor = vehicle early-life fingerprint, deltas, linear stage + GBDT residual")
p.add_argument("--ctx", type=int, default=0, help="feed ctx_* fingerprint columns to sequence models")
p.add_argument("--save_feats", type=int, default=1)
p.add_argument("--ctx_shuffle", type=int, default=0, help="leakage control: permute ctx_* blocks across vehicles")
p.add_argument("--val_frac", type=float, default=0.1); p.add_argument("--val_min", type=int, default=1); p.add_argument("--patience", type=int, default=100)
p.add_argument("--clip_ctx", type=int, default=0, help="clip extra inputs to train [0.5,99.5] percentiles (out-of-range guard)"); p.add_argument("--batch", type=int, default=512)
a = p.parse_args()
rng = np.random.default_rng(a.seed)

def load(src, feats_pkl, need_seq):
    meta = pd.read_csv(f"{src}/meta.csv"); meta = meta[meta.capacity > 0]
    F = pd.read_pickle(feats_pkl).loc[meta.index]                      # align on meta index
    meta = meta.reset_index(drop=True); F = F.reset_index(drop=True)
    X = None
    if need_seq:
        X = np.empty((len(meta), 128, 8), np.float32)
        for part, mm in meta.groupby("part", sort=True):
            arr = np.load(f"{src}/x_part{part:03d}.npy", mmap_mode="r")
            X[mm.index.values] = np.asarray(arr[mm.row.values], dtype=np.float32)
        t = X[:, :, 7]; X[:, :, 7] = np.clip(np.diff(t, axis=1, prepend=t[:, :1]), 0, 600)
    return meta, F, X

seq = a.model != "gbdt"
meta, F, X = load(a.src, a.feats, seq)
if a.max_rows and len(meta) > a.max_rows:
    keep = np.sort(rng.choice(len(meta), a.max_rows, replace=False))
    meta, F = meta.iloc[keep].reset_index(drop=True), F.iloc[keep].reset_index(drop=True); X = X[keep] if seq else None
def shuffle_ctx(Fd, md, seed):
    cols = [c for c in Fd.columns if c.startswith("ctx_")]
    if not cols: return Fd
    Fd = Fd.copy(); r = np.random.default_rng(seed + 99)
    cars = md.car.unique(); perm = dict(zip(cars, r.permutation(cars)))
    order = md.assign(_i=np.arange(len(md))).sort_values(["car", "mileage"])
    blocks = {c: g._i.values for c, g in order.groupby("car")}
    src = Fd[cols].to_numpy().copy()
    for c, idx in blocks.items():
        d = blocks[perm[c]]; take = d[np.linspace(0, len(d) - 1, len(idx)).round().astype(int)]
        src_rows = Fd[cols].to_numpy()[take]; src[idx] = src_rows
    Fd[cols] = src; return Fd
if a.ctx_shuffle: F = shuffle_ctx(F, meta, a.seed)
def add_fade(Fd, md, n_min=100):
    """Label-free anchor per vehicle = its fingerprint at its earliest row with >= n_min history snippets; dlt_* = current fingerprint - anchor."""
    cols = [c for c in Fd.columns if c.startswith("ctx_") and c != "ctx_n_hist"]
    Fd = Fd.copy()
    if all(("anc_" + c[4:]) in Fd.columns for c in cols):   # precomputed label-independent causal anchor (context_feats --anchor 1)
        for c in cols: Fd["dlt_" + c[4:]] = Fd[c].values - Fd["anc_" + c[4:]].values
        return Fd; ok = Fd["ctx_n_hist"].values >= n_min if "ctx_n_hist" in Fd else np.ones(len(Fd), bool)
    tmp = Fd[cols].assign(car=md.car.values, mil=md.mileage.values)[ok].sort_values("mil")
    anc = tmp.groupby("car")[cols].first(); anc_mil = tmp.groupby("car")["mil"].first()
    A = anc.reindex(md.car.values).values
    # strictly causal: a row recorded before its vehicle's anchor uses its own fingerprint as anchor (drift 0), never a future one
    fut = md.mileage.values < anc_mil.reindex(md.car.values).values
    A[fut] = Fd[cols].values[fut]
    for j, c in enumerate(cols):
        Fd["anc_" + c[4:]] = A[:, j]; Fd["dlt_" + c[4:]] = Fd[c].values - A[:, j]
    return Fd
if a.fade: F = add_fade(F, meta)
FEATS = [c for c in F.columns if c not in ("car", "charge_segment", "mileage", "capacity", "label")] + (["mileage"] if a.mileage else [])
if not a.fade: FEATS = [c for c in FEATS if not c.startswith(("anc_", "dlt_"))]   # reference model R never sees anchor/drift columns (ctx2 files carry them)

# ---------- folds ----------
folds = []
if a.split in ("random", "event5"):
    from sklearn.model_selection import KFold
    if a.split == "random":   # snippet-level random 5-fold (the protocol used by several published EVBattery results)
        it = KFold(5, shuffle=True, random_state=a.seed).split(meta)
    else:                     # charge-event-disjoint: no event in both sets, but the same vehicle can be
        it = GroupKFold(5).split(meta, groups=(meta.car.astype(str) + "_" + meta.charge_segment.astype(str)).values)
    for k, (tr, te) in enumerate(it): folds.append((k, tr, te))
    TR = (meta, F, X)
elif a.split in ("vehicle5", "latelife"):
    for k, (tr, te) in enumerate(GroupKFold(5).split(meta, groups=meta.car.values)):
        if a.split == "latelife":
            cut = np.percentile(meta.mileage.values[tr], 60)
            tr = tr[meta.mileage.values[tr] < cut]; te = te[meta.mileage.values[te] >= cut]
        folds.append((k, tr, te))
    TR = (meta, F, X)
elif a.split == "cross":
    tmeta, tF, tX = load(a.train_src, a.train_feats, seq)
    if a.fade: tF = add_fade(tF, tmeta)
    TR = (tmeta, tF, tX); folds.append((0, np.arange(len(tmeta)), np.arange(len(meta))))
else:
    raise SystemExit("unknown split")

def rmse(u, v): return float(np.sqrt(np.mean((u - v) ** 2)))

# ---------- models ----------
def run_gbdt(trm, trF, va, tr, te_F):
    try:
        import lightgbm as lgb
        hp = dict(num_leaves=15, min_child_samples=400, colsample_bytree=0.6, reg_lambda=10.0, min_split_gain=0.01) if a.reg else dict(num_leaves=63, min_child_samples=50, colsample_bytree=0.8, reg_lambda=1.0)
        if a.mono: hp.update(monotone_constraints=[-1 if c == "mileage" else 0 for c in FEATS], monotone_constraints_method="advanced")
        if a.linear_tree: hp.update(linear_tree=True, linear_lambda=1.0)   # piecewise-linear leaves: lets GBDT extrapolate beyond training capacities
        m = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, subsample=0.8, subsample_freq=1, **hp,
                              objective="huber" if a.loss == "huber" else "regression",
                              random_state=a.seed, verbose=-1, n_jobs=-1)
        ev = {}
        # --prior: linear ageing prior (ridge on mileage + fingerprint), GBDT learns the residual -> prediction can extrapolate the trend
        PC = ([c for c in FEATS if c == "mileage" or c.startswith(("anc_", "dlt_"))] if a.fade else [c for c in FEATS if c == "mileage" or c.startswith("ctx_")]) if (a.prior or a.fade) else []
        if a.prior or a.fade == 1:
            from sklearn.linear_model import Ridge
            med = trF.loc[tr, PC].median(); mu_ = trF.loc[tr, PC].fillna(med).mean(); sd_ = trF.loc[tr, PC].fillna(med).std() + 1e-9
            Z = lambda D, idx: np.clip(((D.loc[idx, PC].fillna(med) - mu_) / sd_).values, -3, 3)   # out-of-range guard
            rg = Ridge(alpha=10.0).fit(Z(trF, tr), trm.capacity.values[tr]); base = lambda D, idx: rg.predict(Z(D, idx))
        else:
            base = lambda D, idx: np.zeros(len(idx))
        ytr = trm.capacity.values[tr] - base(trF, tr); yva = trm.capacity.values[va] - base(trF, va)
        m.fit(trF.loc[tr, FEATS], ytr, eval_set=[(trF.loc[tr, FEATS], ytr),
              (trF.loc[va, FEATS], yva)], eval_metric="rmse",
              callbacks=[lgb.early_stopping(a.patience, verbose=False), lgb.record_evaluation(ev)])
        k0, k1 = list(ev.keys())[:2]
        curve = {"train": [float(x) for x in ev[k0]["rmse"][::50]], "val": [float(x) for x in ev[k1]["rmse"][::50]],
                 "best_iter": int(m.best_iteration_ or 0), "engine": "lightgbm"}
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor
        m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=63,
                                          loss="absolute_error" if a.loss == "huber" else "squared_error", random_state=a.seed)
        m.fit(trF.loc[tr, FEATS], trm.capacity.values[tr]); curve = {"engine": "sklearn_hgb"}
    if "base" not in dir(): base = lambda D, idx: np.zeros(len(idx))
    pr = lambda D, idx: m.predict(D.loc[idx, FEATS]) + base(D, idx)
    return pr, curve

def run_seq(trm, trX, va, tr, trF=None):
    import torch, torch.nn as nn
    from seq_models import MODELS
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu = trX[tr].reshape(-1, 8).mean(0); sd = trX[tr].reshape(-1, 8).std(0) + 1e-6
    y = trm.capacity.values.astype(np.float32); mil = trm.mileage.values.astype(np.float32)
    ym, ys = y[tr].mean(), y[tr].std(); mm, ms = mil[tr].mean(), mil[tr].std() + 1e-6
    ECOLS = (["mileage"] if a.mileage else []) + ([c for c in trF.columns if c.startswith("ctx_")] if a.ctx else [])
    E_tr = trF[ECOLS].to_numpy(np.float32) if ECOLS else np.zeros((len(trF), 0), np.float32)
    e_mu = np.nanmean(E_tr[tr], 0) if ECOLS else 0; e_sd = np.nanstd(E_tr[tr], 0) + 1e-6 if ECOLS else 1
    if ECOLS and a.clip_ctx:
        e_lo = np.nanpercentile(E_tr[tr], 0.5, axis=0); e_hi = np.nanpercentile(E_tr[tr], 99.5, axis=0)
    def emat(Fd):
        if not ECOLS: return np.zeros((len(Fd), 0), np.float32)
        E = Fd[ECOLS].to_numpy(np.float32)
        if a.clip_ctx: E = np.clip(E, e_lo, e_hi)
        return np.nan_to_num((E - e_mu) / e_sd)
    E_cache = {}
    def tens(Xs, Fd, idx):
        key = id(Fd)
        if key not in E_cache: E_cache[key] = emat(Fd)
        return torch.from_numpy((Xs[idx] - mu) / sd), torch.from_numpy(E_cache[key][idx].astype(np.float32))
    torch.manual_seed(a.seed)
    model = MODELS[a.model](8, len(ECOLS)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    steps = a.epochs * (len(tr) // a.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    lossf = nn.HuberLoss(delta=1.0) if a.loss == "huber" else nn.MSELoss()
    xtr, etr = tens(trX, trF, tr); ytr = torch.from_numpy((y[tr] - ym) / ys)
    def predict(Xs, Fd, idx):
        model.eval(); x, e = tens(Xs, Fd, idx); out = []
        with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
            for i in range(0, len(idx), 4096): out.append(model(x[i:i+4096].to(dev), e[i:i+4096].to(dev)).float().cpu())
        return torch.cat(out).numpy() * ys + ym
    sub = rng.choice(tr, min(20000, len(tr)), replace=False)
    curve = {"train": [], "val": []}; best, state = 1e9, None
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(len(tr))
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = lossf(model(xtr[b].to(dev), etr[b].to(dev)), ytr[b].to(dev))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        tr_r = rmse(predict(trX, trF, sub), y[sub]); va_r = rmse(predict(trX, trF, va), y[va])
        curve["train"].append(round(tr_r, 4)); curve["val"].append(round(va_r, 4))
        if va_r < best: best, state = va_r, {k: w.detach().clone() for k, w in model.state_dict().items()}
    model.load_state_dict(state); curve["best_epoch"] = int(np.argmin(curve["val"]))
    def pr(Xs, Fd, idx): return predict(Xs, Fd, idx)
    return pr, curve

# ---------- run ----------
out_rows, summary = [], {"args": vars(a), "folds": {}}
trm, trF, trX = TR
for k, tr_all, te in folds:
    t0 = time.time()
    cars = np.unique(trm.car.values[tr_all]); vc = rng.choice(cars, max(a.val_min, int(round(len(cars) * a.val_frac))), replace=False)
    va = tr_all[np.isin(trm.car.values[tr_all], vc)]; tr = tr_all[~np.isin(trm.car.values[tr_all], vc)]
    if a.model == "gbdt":
        pr, curve = run_gbdt(trm, trF, va, tr, F)
        p_tr, p_va, p_te = pr(trF, tr), pr(trF, va), pr(F, te)
    else:
        pr, curve = run_seq(trm, trX, va, tr, trF)
        sub = rng.choice(tr, min(50000, len(tr)), replace=False)
        p_tr = pr(trX, trF, sub); tr = sub
        p_va = pr(trX, trF, va)
        p_te = pr(X, F, te)
    y_te = meta.capacity.values[te]
    fs = {"train_rmse": rmse(p_tr, trm.capacity.values[tr]), "val_rmse": rmse(p_va, trm.capacity.values[va]),
          "test_rmse": rmse(p_te, y_te), "n_train_veh": int(len(cars) - len(vc)), "n_test_veh": int(len(np.unique(meta.car.values[te]))),
          "sec": round(time.time() - t0), "curve": curve}
    summary["folds"][k] = fs; print(a.model, a.split, "fold", k, {x: (round(v, 4) if isinstance(v, float) else v) for x, v in fs.items() if x != "curve"}, flush=True)
    out_rows.append(pd.DataFrame({"idx": te, "fold": k, "car": meta.car.values[te], "charge_segment": meta.charge_segment.values[te],
                                  "mileage": meta.mileage.values[te], "y": y_te, "pred": p_te}).pipe(lambda d: d.join(F.loc[te, [c for c in FEATS if c != "mileage"]].reset_index(drop=True)) if a.save_feats else d))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
pd.concat(out_rows).to_csv(a.out + "_oof.csv.gz", index=False, compression="gzip")
json.dump(summary, open(a.out + "_summary.json", "w"), indent=1)
t = [f["test_rmse"] for f in summary["folds"].values()]
print("SUMMARY", a.model, a.split, a.loss, f"test {np.mean(t):.3f} +- {np.std(t):.3f}", flush=True)
