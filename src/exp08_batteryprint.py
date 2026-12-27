"""Exp 08: "battery print" — a LEARNED vehicle fingerprint via supervised-contrastive pretraining on unlabelled snippets.
Per fold (vehicle-disjoint, same folds as exp03):
 1. Pretrain a small 1D-CNN encoder with SupCon on ALL snippets (labelled or not) of TRAINING-fold vehicles plus vehicles that
    have no capacity labels at all. Test-fold vehicles are never seen. Positive pairs = same vehicle AND same 3,000 km window,
    so the embedding must encode the battery's state in that period, not just identity.
 2. Embed every snippet; battery print = causal rolling mean of the vehicle's embeddings over its previous W snippets
    (ordered by mileage), reduced to K dims by PCA fitted on training vehicles only.
 3. GBDT on handcrafted features (+ hand fingerprint if --with_ctx) + battery print, robust validation; test on raw labels.
Usage: python exp08_batteryprint.py <src> <feats_ctx_pkl> <out_prefix> [--steps 3000] [--with_ctx 1] [--dim 64] [--pca 16]
       [--window 300] [--seed 0] [--max_steps_smoke 0]"""
import argparse, glob, json, os, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import PCA
p = argparse.ArgumentParser(); p.add_argument("src"); p.add_argument("feats"); p.add_argument("out")
p.add_argument("--steps", type=int, default=3000); p.add_argument("--with_ctx", type=int, default=1); p.add_argument("--dim", type=int, default=64)
p.add_argument("--pca", type=int, default=16); p.add_argument("--window", type=int, default=300); p.add_argument("--seed", type=int, default=0)
p.add_argument("--groups", type=int, default=64); p.add_argument("--per_group", type=int, default=8); p.add_argument("--temp", type=float, default=0.1)
p.add_argument("--folds", default="0,1,2,3,4"); p.add_argument("--win_km", type=float, default=3000)
a = p.parse_args(); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- all snippets (labelled + unlabelled) ----------
meta_all = pd.read_csv(f"{a.src}/meta.csv")
meta_all["charge_segment"] = pd.to_numeric(meta_all.charge_segment, errors="coerce")
parts = {int(pth[-7:-4]): np.load(pth, mmap_mode="r") for pth in sorted(glob.glob(f"{a.src}/x_part*.npy"))}
X = np.empty((len(meta_all), 128, 8), np.float32)
for part, mm in meta_all.groupby("part"): X[mm.index.values] = np.asarray(parts[part][mm.row.values], dtype=np.float32)
t = X[:, :, 7]; X[:, :, 7] = np.clip(np.diff(t, axis=1, prepend=t[:, :1]), 0, 600)
mu = X[::50].reshape(-1, 8).mean(0); sd = X[::50].reshape(-1, 8).std(0) + 1e-6; X -= mu; X /= sd   # label-free global scaling (in place)
meta_all["win"] = (meta_all.mileage // a.win_km).astype(int)
lab_cars = set(meta_all.loc[meta_all.capacity > 0, "car"].unique())
order = meta_all.sort_values(["car", "mileage", "charge_segment", "file_id"]).index.values
print("snippets", len(meta_all), "vehicles", meta_all.car.nunique(), "labelled vehicles", len(lab_cars), "device", dev, flush=True)

# ---------- labelled rows + features ----------
meta = meta_all[meta_all.capacity > 0]
Fe = pd.read_pickle(a.feats).loc[meta.index]
HAND = [c for c in Fe.columns if c not in ("car", "charge_segment", "mileage", "capacity", "label") and (a.with_ctx or not c.startswith("ctx_"))] + ["mileage"]
lab_idx = meta.index.values; y = meta.capacity.values; car = meta.car.values

class Enc(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.net = nn.Sequential(nn.Conv1d(8, 32, 9, padding=4), nn.BatchNorm1d(32), nn.ReLU(),
                              nn.Conv1d(32, 64, 9, padding=4, stride=2), nn.BatchNorm1d(64), nn.ReLU(),
                              nn.Conv1d(64, 64, 9, padding=4, stride=2), nn.BatchNorm1d(64), nn.ReLU())
        s.proj = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, d))
    def embed(s, x):
        h = s.net(x.transpose(1, 2)); return torch.cat([h.mean(2), h.amax(2)], 1)
    def forward(s, x): return Fn.normalize(s.proj(s.embed(x)), dim=1)

def supcon(z, g, temp):
    sim = z @ z.T / temp; n = len(z); eye = torch.eye(n, device=z.device, dtype=torch.bool)
    pos = (g[:, None] == g[None, :]) & ~eye
    sim = sim.float().masked_fill(eye, -1e4); logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    return -(logp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()

def pretrain(pool_idx):
    grp = meta_all.loc[pool_idx].groupby(["car", "win"]).indices
    keys = [k for k, v in grp.items() if len(v) >= a.per_group]; gidx = {k: pool_idx[v] for k, v in grp.items() if len(v) >= a.per_group}
    enc = Enc(a.dim).to(dev); opt = torch.optim.AdamW(enc.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps); losses = []
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    for step in range(a.steps):
        ks = rng.choice(len(keys), a.groups, replace=False); b, lab = [], []
        for j, k in enumerate(ks):
            b.append(rng.choice(gidx[keys[k]], a.per_group, replace=False)); lab += [j] * a.per_group
        b = np.concatenate(b); xb = torch.from_numpy(X[b]).to(dev); gb = torch.tensor(lab, device=dev)
        with torch.autocast(dev, enabled=dev == "cuda"):
            z = enc(xb)
        loss = supcon(z.float(), gb, a.temp)          # loss in fp32 (masking with -1e9 overflows fp16)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); losses.append(float(loss))
        if step % max(1, a.steps // 5) == 0: print("  pretrain step", step, round(np.mean(losses[-50:]), 4), flush=True)
    return enc, float(np.mean(losses[-100:]))

def embed_all(enc):
    enc.eval(); out = np.zeros((len(X), 128), np.float32)
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            with torch.autocast(dev, enabled=dev == "cuda"):
                out[i:i + 8192] = enc.embed(torch.from_numpy(X[i:i + 8192]).to(dev)).float().cpu().numpy()
    return out

def rmse(u, v): return float(np.sqrt(np.mean((u - v) ** 2)))
rows, summ = [], {}
folds = list(GroupKFold(5).split(lab_idx, groups=car))
for k in map(int, a.folds.split(",")):
    t0 = time.time(); tr_all, te = folds[k]
    test_cars = set(np.unique(car[te])); train_cars = set(np.unique(car[tr_all]))
    pool_cars = train_cars | (set(meta_all.car.unique()) - lab_cars)          # never the test vehicles
    pool_idx = meta_all.index.values[meta_all.car.isin(pool_cars).values]
    enc, last_loss = pretrain(pool_idx)
    E = embed_all(enc)
    # causal rolling mean per vehicle over W previous snippets
    Eo = pd.DataFrame(E[order], index=order); Eo["car"] = meta_all.car.values[order]
    roll = Eo.groupby("car").transform(lambda s: s.rolling(a.window, min_periods=30).mean()).sort_index()
    pca = PCA(a.pca, random_state=a.seed).fit(roll.loc[pool_idx].dropna().values[:: 5])
    R = roll.loc[lab_idx]; P = np.full((len(lab_idx), a.pca), np.nan); ok = R.notna().all(1).values
    P[ok] = pca.transform(R.values[ok]); PC = [f"bp_{i}" for i in range(a.pca)]
    D = pd.concat([Fe[HAND].reset_index(drop=True), pd.DataFrame(P, columns=PC)], axis=1)
    cars = np.unique(car[tr_all]); vc = rng.choice(cars, max(8, int(round(len(cars) * 0.2))), replace=False)
    va = tr_all[np.isin(car[tr_all], vc)]; tr = tr_all[~np.isin(car[tr_all], vc)]
    res = {}
    for name, cols in (("hand", HAND), ("hand+print", HAND + PC)):
        m = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=a.seed, verbose=-1, n_jobs=-1)
        m.fit(D.loc[tr, cols], y[tr], eval_set=[(D.loc[va, cols], y[va])], callbacks=[lgb.early_stopping(300, verbose=False)])
        pte = m.predict(D.loc[te, cols])
        res[name] = {"train": rmse(m.predict(D.loc[tr, cols]), y[tr]), "val": rmse(m.predict(D.loc[va, cols]), y[va]), "test": rmse(pte, y[te])}
        if name == "hand+print":
            rows.append(pd.DataFrame({"idx": te, "fold": k, "car": car[te], "charge_segment": meta.charge_segment.values[te],
                                      "mileage": meta.mileage.values[te], "y": y[te], "pred": pte}).join(D.loc[te, [c for c in cols if c != "mileage"]].reset_index(drop=True)))
    res["pretrain_loss"] = last_loss; res["sec"] = round(time.time() - t0); summ[k] = res
    print("fold", k, {n: {kk: round(vv, 4) for kk, vv in r.items()} if isinstance(r, dict) else r for n, r in res.items()}, flush=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
pd.concat(rows).to_csv(a.out + "_oof.csv.gz", index=False, compression="gzip")
json.dump({"args": {**vars(a), "model": "gbdt_batteryprint", "split": "vehicle5", "loss": "mse", "mileage": 1},
           "folds": {k: {"train_rmse": v["hand+print"]["train"], "val_rmse": v["hand+print"]["val"], "test_rmse": v["hand+print"]["test"]} for k, v in summ.items()},
           "detail": summ}, open(a.out + "_summary.json", "w"), indent=1)
for n in ("hand", "hand+print"):
    t_ = [summ[k][n]["test"] for k in summ]; print(f"SUMMARY {n}: test {np.mean(t_):.3f} +- {np.std(t_):.3f}", flush=True)
