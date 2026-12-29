# EV battery capacity estimation for unseen vehicles

Code for the paper *Label-free vehicle fingerprints and a one-sided ageing rule improve battery capacity estimates for unseen electric vehicles* (submitted to Scientific Reports) (R. Moningi, A. K. Tripathy, Y. Pal, Vellore Institute of Technology).

The method has two parts:

- **Causal label-free vehicle fingerprint**: the rolling median (window 300) of eight per-snippet charging statistics over each vehicle's own past snippets. It uses no labels and no future data.
- **One-sided ageing rule**: a gradient-boosted reference model `R`, plus an extrapolating model `X` (ridge on anchor, drift and mileage, followed by a boosted residual). Beyond the 99th percentile of training mileage the estimate is `min(R, X)`; inside that range it is `R`.

All evaluation holds out whole vehicles (vehicle-disjoint 5-fold, late-life and cross-manufacturer splits).

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | Data loading, features, fingerprint, experiments (`exp*.py`), ageing rule (`a2b_*.py`), conformal intervals, label-bias analysis, second-fleet build/eval (`d2_*.py`), comparison with Arunan et al. (`ntu_*.py`) |
| `serve/` | Streaming FastAPI service (`app.py`, `soh_model.py`) and training/serving skew check (`train_and_verify.py`) |
| `analysis/` | Paper metrics (`paper_metrics.py`) and figures (`make_figs2.py`) computed from saved out-of-fold predictions |
| `results/` | Summary JSON files behind the tables in the paper |

## Main scripts

| Script | Purpose |
|---|---|
| `src/features_evb.py`, `src/context_feats.py` | 20 snippet features; causal fingerprint, anchor columns |
| `src/exp01_leakage.py` | Snippet-random vs charge-event vs vehicle-disjoint splits |
| `src/exp03_oof.py` | Main harness: LightGBM/sequence models, saves out-of-fold predictions (`--fade`, `--split`, `--mono` options) |
| `src/a2b_eval.py`, `src/a2b_cross.py` | One-sided ageing rule on late-life and cross-manufacturer splits |
| `src/exp12_trainshift.py` | Training-estimated shift control |
| `src/exp10_vehicle_conformal.py`, `src/exp11_fused_conformal.py` | Vehicle-level conformal intervals |
| `src/exp13_debias.py`, `src/b_pd*.py` | Label-bias model and partial dependence |
| `src/decision_metric.py` | Low-capacity flagging metric |
| `src/d2_build.py`, `src/d2_eval.py` | Second, independent 20-vehicle fleet |
| `serve/train_and_verify.py` | Replay held-out vehicles through the service and compare with offline features and predictions |

## Data

The data are not redistributed here. Download them from the original sources:

- **EVBattery** (He et al., 2023; CC BY-NC-SA 4.0): figshare, doi:10.6084/m9.figshare.23301881
- **20-vehicle BAIC EU500 dataset** (Deng et al., 2023; MIT licence): https://github.com/TengMichael/battery-charging-data-of-on-road-electric-vehicles

Scripts expect the data under a local `data/` folder. Edit the paths at the top of each script if yours differ. Snippet pickles are read with a restricted unpickler that only rebuilds array types.

## Environment

Python 3.12. See `requirements.txt`. Sequence models use PyTorch with CUDA if available; the tree models run on CPU.

## Citation

If you use this code, please cite the paper (citation to be added on publication).

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets keep their own licences: EVBattery is CC BY-NC-SA 4.0 (non-commercial), and the Deng et al. data are MIT.
