"""Exp 02: deep sequence baselines on EVBattery capacity, vehicle-disjoint 5-fold (same folds as Exp 01).
Models: LSTM (the paper's best), InceptionTime-lite (strong 1D-CNN), PatchTST-lite (patch transformer).
Input: 128x7 snippet (time channel replaced by step size) + optional mileage. Target: capacity (Ah).
Usage: python exp02_deep.py <consolidated_dir> <out_json> [--folds 0,1,2,3,4] [--epochs 12] [--models lstm,inception,patchtst] [--mileage 1]"""
import argparse, glob, json, os, time, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import GroupKFold

p = argparse.ArgumentParser()
p.add_argument("src"); p.add_argument("out")
p.add_argument("--folds", default="0,1,2,3,4"); p.add_argument("--epochs", type=int, default=12)
p.add_argument("--models", default="lstm,inception,patchtst"); p.add_argument("--mileage", type=int, default=1)
p.add_argument("--batch", type=int, default=512); p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)

# ---------- data ----------
meta = pd.read_csv(f"{a.src}/meta.csv")
meta = meta[meta.capacity > 0].reset_index(drop=True)
xs = []
for part, mm in meta.groupby("part", sort=True):
    arr = np.load(f"{a.src}/x_part{part:03d}.npy", mmap_mode="r")
    xs.append((mm.index.values, np.asarray(arr[mm.row.values], dtype=np.float32)))
X = np.empty((len(meta), 128, 8), np.float32)
for idx, x in xs: X[idx] = x
del xs
t = X[:, :, 7]; dt = np.diff(t, axis=1, prepend=t[:, :1]); X[:, :, 7] = np.clip(dt, 0, 600)  # time -> step size
y = meta.capacity.values.astype(np.float32); g = meta.car.values; mil = meta.mileage.values.astype(np.float32)
print("snippets", len(y), "vehicles", len(np.unique(g)), flush=True)

# ---------- models ----------
class LSTMReg(nn.Module):
    def __init__(s, c, extra):
        super().__init__(); s.rnn = nn.LSTM(c, 64, 2, batch_first=True, dropout=0.1)
        s.head = nn.Sequential(nn.Linear(64 + extra, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x, e):
        h = s.rnn(x)[0][:, -1]; return s.head(torch.cat([h, e], 1)).squeeze(1)

class Inception(nn.Module):
    def __init__(s, cin, nf=32):
        super().__init__(); s.b = nn.Conv1d(cin, nf, 1)
        s.convs = nn.ModuleList([nn.Conv1d(nf, nf, k, padding=k // 2) for k in (9, 19, 39)])
        s.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(cin, nf, 1))
        s.bn = nn.BatchNorm1d(4 * nf)
    def forward(s, x):
        b = s.b(x); return torch.relu(s.bn(torch.cat([c(b) for c in s.convs] + [s.pool(x)], 1)))

class InceptionReg(nn.Module):
    def __init__(s, c, extra):
        super().__init__(); s.blocks = nn.Sequential(Inception(c), Inception(128), Inception(128))
        s.head = nn.Sequential(nn.Linear(128 + extra, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x, e):
        h = s.blocks(x.transpose(1, 2)).mean(2); return s.head(torch.cat([h, e], 1)).squeeze(1)

class PatchTSTReg(nn.Module):
    def __init__(s, c, extra, plen=16, d=64):
        super().__init__(); s.plen = plen; n = 128 // plen
        s.emb = nn.Linear(plen * c, d); s.pos = nn.Parameter(torch.zeros(1, n, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True, norm_first=True), 3)
        s.head = nn.Sequential(nn.Linear(d + extra, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x, e):
        B, T, C = x.shape; z = x.reshape(B, T // s.plen, s.plen * C)
        h = s.enc(s.emb(z) + s.pos).mean(1); return s.head(torch.cat([h, e], 1)).squeeze(1)

MODELS = {"lstm": LSTMReg, "inception": InceptionReg, "patchtst": PatchTSTReg}

# ---------- training ----------
def rmse(a_, b_): return float(np.sqrt(np.mean((a_ - b_) ** 2)))

def fit_eval(name, tr, te):
    rng = np.random.default_rng(a.seed)
    cars = np.unique(g[tr]); val_cars = rng.choice(cars, max(1, len(cars) // 10), replace=False)
    va = tr[np.isin(g[tr], val_cars)]; tr2 = tr[~np.isin(g[tr], val_cars)]
    mu = X[tr2].reshape(-1, 8).mean(0); sd = X[tr2].reshape(-1, 8).std(0) + 1e-6
    ym, ys = y[tr2].mean(), y[tr2].std()
    mm, ms = mil[tr2].mean(), mil[tr2].std() + 1e-6
    def tens(idx):
        x = torch.from_numpy((X[idx] - mu) / sd)
        e = torch.from_numpy(((mil[idx] - mm) / ms)[:, None]) if a.mileage else torch.zeros(len(idx), 0)
        return x, e, torch.from_numpy((y[idx] - ym) / ys)
    torch.manual_seed(a.seed)
    model = MODELS[name](8, 1 if a.mileage else 0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.epochs * (len(tr2) // a.batch + 1))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    xtr, etr, ytr = tens(tr2); best, best_state = 1e9, None
    def predict(idx):
        model.eval(); x, e, _ = tens(idx); out = []
        with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
            for i in range(0, len(idx), 4096):
                out.append(model(x[i:i+4096].to(dev), e[i:i+4096].to(dev)).float().cpu())
        return torch.cat(out).numpy() * ys + ym
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(len(tr2))
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = nn.functional.mse_loss(model(xtr[b].to(dev), etr[b].to(dev)), ytr[b].to(dev))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        v = rmse(predict(va), y[va])
        if v < best: best, best_state = v, {k: w.detach().clone() for k, w in model.state_dict().items()}
    model.load_state_dict(best_state)
    return rmse(predict(te), y[te]), best

folds = list(GroupKFold(5).split(X, groups=g))
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
for name in a.models.split(","):
    for k in map(int, a.folds.split(",")):
        key = f"{name}|mileage={a.mileage}|fold{k}"
        if key in res: continue
        t0 = time.time(); test_rmse, val_rmse = fit_eval(name, *folds[k])
        res[key] = {"test_rmse": round(test_rmse, 4), "val_rmse": round(val_rmse, 4), "sec": round(time.time() - t0)}
        print(key, res[key], flush=True); json.dump(res, open(a.out, "w"), indent=1)
for name in a.models.split(","):
    v = [r["test_rmse"] for k, r in res.items() if k.startswith(f"{name}|mileage={a.mileage}|")]
    if v: print(f"SUMMARY {name} mileage={a.mileage}: {np.mean(v):.3f} +- {np.std(v):.3f} over {len(v)} folds", flush=True)
