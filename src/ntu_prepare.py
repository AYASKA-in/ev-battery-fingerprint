"""Build fold-specific datasets in the format of the NTU self-supervised model (Arunan et al., IEEE TII 2025; code/ntu_ours) from our
consolidated EVBattery data, using OUR folds, so the published model can be compared with ours on identical test vehicles.
Writes <out>/pretrain/{seed}_{train,val}.pt and <out>/finetune/{seed}_{train,val,test}.pt with dict(samples=[N,128,8] float32, labels=[N]),
plus <out>/test_index.npy (row index into the labelled meta, for joining predictions to vehicles).
Usage: python ntu_prepare.py <src> <out> <split vehicle5|random> <fold> <seed> [--n_pre 60000] [--n_ft 60000] [--n_val 10000]"""
import argparse, glob, os, numpy as np, pandas as pd, torch
from sklearn.model_selection import GroupKFold, KFold
p = argparse.ArgumentParser(); p.add_argument("src"); p.add_argument("out"); p.add_argument("split"); p.add_argument("fold", type=int)
p.add_argument("seed", type=int); p.add_argument("--n_pre", type=int, default=60000); p.add_argument("--n_ft", type=int, default=60000)
p.add_argument("--n_val", type=int, default=10000)
a = p.parse_args(); rng = np.random.default_rng(a.seed)
meta_all = pd.read_csv(f"{a.src}/meta.csv")
parts = {int(f[-7:-4]): np.load(f, mmap_mode="r") for f in sorted(glob.glob(f"{a.src}/x_part*.npy"))}
def load_rows(ix):
    m = meta_all.loc[ix]; X = np.empty((len(ix), 128, 8), np.float32)
    pos = pd.Series(np.arange(len(ix)), index=ix)
    for part, mm in m.groupby("part"): X[pos[mm.index].values] = np.asarray(parts[part][mm.row.values], dtype=np.float32)
    t = X[:, :, 7]; X[:, :, 7] = np.clip(np.diff(t, axis=1, prepend=t[:, :1]), 0, 600); return X
lab = meta_all[meta_all.capacity > 0]; lab_ix = lab.index.values; car = lab.car.values           # same row order as exp03 after reset_index
if a.split == "vehicle5":
    tr, te = list(GroupKFold(5).split(lab, groups=car))[a.fold]
    cars = np.unique(car[tr]); vc = rng.choice(cars, max(8, int(round(len(cars) * 0.2))), replace=False)
    va = tr[np.isin(car[tr], vc)]; tr = tr[~np.isin(car[tr], vc)]
    test_cars = set(np.unique(car[te]))
    pool = meta_all.index.values[~meta_all.car.isin(test_cars).values]                         # never a test vehicle
else:
    tr, te = list(KFold(5, shuffle=True, random_state=a.seed).split(lab))[a.fold]
    perm = rng.permutation(tr); nv = int(0.1 * len(tr)); va, tr = perm[:nv], perm[nv:]
    pool = np.setdiff1d(meta_all.index.values, lab_ix[te])                                     # every snippet except test rows
sub = lambda ix, n: np.sort(rng.choice(ix, min(n, len(ix)), replace=False))
pre = sub(pool, a.n_pre); pre_va = sub(np.setdiff1d(pool, pre), max(2000, a.n_pre // 10))
ft_tr = sub(tr, a.n_ft); ft_va = sub(va, a.n_val)
Xp = load_rows(pre); mu = Xp.reshape(-1, 8).mean(0); sd = Xp.reshape(-1, 8).std(0) + 1e-6       # label-free scaling from the pretraining pool
norm = lambda X: (X - mu) / sd
def save(d, name, X, y):
    os.makedirs(d, exist_ok=True); torch.save({"samples": torch.from_numpy(norm(X)), "labels": torch.from_numpy(y.astype(np.float32))}, f"{d}/{a.seed}_{name}.pt")
save(f"{a.out}/pretrain", "train", Xp, np.zeros(len(pre))); save(f"{a.out}/pretrain", "val", load_rows(pre_va), np.zeros(len(pre_va)))
save(f"{a.out}/pretrain", "test", load_rows(pre_va[:2000]), np.zeros(min(2000, len(pre_va))))
y = lab.capacity.values
save(f"{a.out}/finetune", "train", load_rows(lab_ix[ft_tr]), y[ft_tr]); save(f"{a.out}/finetune", "val", load_rows(lab_ix[ft_va]), y[ft_va])
save(f"{a.out}/finetune", "test", load_rows(lab_ix[te]), y[te]); np.save(f"{a.out}/test_index.npy", te)
print("pretrain", len(pre), "ft_train", len(ft_tr), "ft_val", len(ft_va), "test", len(te), "test vehicles", len(np.unique(car[te])))
