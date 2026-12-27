"""Run the NTU self-supervised capacity model (Arunan et al. 2025, code/ntu_ours) on one of OUR folds: prepare data, pretrain, finetune,
test, and save predictions joined to vehicles as <out_prefix>_fold<k>_oof.csv.gz (same columns as our OOF files: idx, fold, car, y, pred).
Compute budget is reduced versus the paper (fewer epochs, subsampled pools) to fit a 4 GB laptop GPU; the architecture, losses and
hyper-parameters otherwise follow the authors' README commands.
Usage: python ntu_fold.py <src> <split> <fold> <seed> <out_prefix> [pretrain_epochs] [ft_epochs]"""
import os, sys, subprocess, numpy as np, pandas as pd
src, split, fold, seed, outp = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
pe = sys.argv[6] if len(sys.argv) > 6 else "10"; fe = sys.argv[7] if len(sys.argv) > 7 else "40"
root = os.path.abspath("."); ntu = os.path.join(root, "code", "ntu_ours"); py = sys.executable
work = os.path.abspath(f"data/ntu_folds/{os.path.basename(outp)}_fold{fold}")
import glob
if not os.path.exists(os.path.join(work, "test_index.npy")):   # resume: reuse prepared data
    subprocess.run([py, "code/soh/ntu_prepare.py", src, work, split, str(fold), str(seed)], check=True)
env = dict(os.environ, NTU_PRETRAIN_ROOT=os.path.join(work, "pretrain"), NTU_FINETUNE_ROOT=os.path.join(work, "finetune"),
           NTU_PRED_OUT=os.path.join(work, "test_pred.npy"))
common = ["--encoder_type", "LSTM", "--pretrain_dataset", "EV1DC1", "--finetune_dataset", "EV1D1", "--mask_rate", "0.5", "--d_model", "32",
          "--d_model_pooler", "128", "--learning_rate", "0.01", "--batch_size", "64", "--num_workers", "0", "--temperature", "0.1",
          "--seed", str(seed), "--val_loss_type", "rb_loss", "--bidirectional",
          "--checkpoints", os.path.join(work, "ckpt_ft") + os.sep, "--pretrain_checkpoints", os.path.join(work, "ckpt_pre") + os.sep]
if not glob.glob(os.path.join(work, "ckpt_pre", "**", f"*ep{pe}_*", "ckpt_best.pth"), recursive=True):   # resume: reuse pretrained encoder
    subprocess.run([py, "-u", "run.py", "--task_name", "pretrain", "--train_epochs", pe] + common, cwd=ntu, env=env, check=True)
subprocess.run([py, "-u", "run.py", "--task_name", "finetune", "--is_training", "1", "--train_epochs", pe, "--ft_epochs", fe,
                "--ft_learning_rate", "0.04", "--is_ft_lr_scheduler", "1", "--ft_lr_scheduler", "plateau", "--lp", "0",
                "--ft_data_subset", "1.0"] + common, cwd=ntu, env=env, check=True)
pr = np.load(os.path.join(work, "test_pred.npy")); te = np.load(os.path.join(work, "test_index.npy"))
meta = pd.read_csv(f"{src}/meta.csv"); lab = meta[meta.capacity > 0].reset_index(drop=True)
assert pr.shape[1] == len(te), (pr.shape, len(te))
assert np.allclose(pr[1], lab.capacity.values[te], atol=1e-3), "prediction order does not match test rows"
D = pd.DataFrame({"idx": te, "fold": fold, "car": lab.car.values[te], "mileage": lab.mileage.values[te], "y": pr[1], "pred": pr[0]})
D.to_csv(f"{outp}_fold{fold}_oof.csv.gz", index=False, compression="gzip")
print("fold", fold, "RMSE", round(float(np.sqrt(np.mean((D.pred - D.y) ** 2))), 3), "test vehicles", D.car.nunique())
