# Battery capacity of unseen electric vehicles: label-free vehicle fingerprints and a one-sided ageing rule

Code for the paper

> **Label-free vehicle fingerprints and a one-sided ageing rule improve battery capacity estimates for unseen electric vehicles**
> Rohit Moningi, Asis Kumar Tripathy, Yajush Pal. Vellore Institute of Technology, Vellore, India.
> Submitted to *Scientific Reports*.

The code estimates the usable capacity (in Ah) of an electric vehicle's traction battery from routine charging data. It is built for the case a fleet operator actually faces: **vehicles that have no capacity labels**, and **batteries that have aged beyond the training data**. Every number in the paper is measured on vehicles held out from training.

---

## Contents

- [Main results](#main-results)
- [The method in brief](#the-method-in-brief)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data](#data)
- [Reproducing the paper](#reproducing-the-paper)
- [Result files and where they appear in the paper](#result-files-and-where-they-appear-in-the-paper)
- [Streaming service](#streaming-service)
- [Evaluation protocol](#evaluation-protocol)
- [Limitations](#limitations)
- [Citation](#citation)
- [Licence](#licence)
- [Contact](#contact)

---

## Main results

All results are vehicle-disjoint unless a weaker protocol is named. EVBattery `ds1` = manufacturer 1 (100 labelled vehicles), `ds2` = manufacturer 2 (83 labelled vehicles).

| Question | Result |
|---|---|
| How much do random splits overstate accuracy? | Snippet-random splits understate the error on new vehicles by **7–27 %**. Holding out whole charge events removes almost none of this gap. |
| Does a label-free vehicle fingerprint help on unseen vehicles? | RMSE falls from 1.031 to **0.890 Ah** (ds1, −14 %) and from 1.138 to **0.888 Ah** (ds2, −22 %). Permuting fingerprints between vehicles makes it worse than no fingerprint (1.124 / 1.351 Ah), so the gain is vehicle-specific, not leakage. |
| Do tree models fail in later life? | Yes. They cannot predict below their training labels and over-estimate aged batteries (bias +0.82 to +1.04 Ah on ds1). |
| Does the one-sided ageing rule fix it? | Later-life RMSE falls by **26 %** (ds1, 1.540 → 1.145 Ah) and **10 %** (ds2, 1.080 → 0.968 Ah) on four frozen confirmatory seeds; cross-manufacturer error falls by **19 %**. Accuracy inside the training range is unchanged (≤ 0.008 Ah). |
| Does it hold on an independent fleet? | On 20 BAIC EU500 vehicles, later-life RMSE falls by **25–31 %**, and **all 20 vehicles** improve in every seed. |
| Is it better than simpler fixes? | It beats a monotone constraint and a training-estimated bias correction in every setting, and beats an oracle-sized uniform shift in later life. |
| Does it run in production? | A streaming service reproduces the offline features exactly and predictions to within 1e-14 Ah, at about **10 ms per snippet** in single-threaded Python. |

We also measure condition-dependent bias in the on-board capacity labels (cold charges give lower labels on both manufacturers) and report the approaches that did not help.

---

## The method in brief

<p align="center"><img src="analysis/fig_pipeline.png" width="95%" alt="Method overview"></p>

**1. Snippet features.** Each charging snippet (128 time steps × 8 channels) gives 20 summary statistics: charge throughput, Ah per unit of SOC, voltage change per Ah, voltages, cell spread, temperatures, current, start/end SOC, SOC change and duration. Odometer mileage is added.

**2. Causal, label-free vehicle fingerprint.** For snippet *k* of vehicle *i*, with **s**<sub>i,l</sub> eight statistics of an earlier snippet *l*:

```
f_{i,k} = ( median{ s_{i,l} : k − W ≤ l < k },  min(k, W) ),   W = 300
```

It uses all of the vehicle's snippets (labelled or not), no labels, and no future data, so it is available for any new vehicle with some charging history.

**3. Reference estimator R.** LightGBM on features + mileage + fingerprint.

**4. Extrapolating estimator X.** A label-free *anchor* (fingerprint at the 100th snippet) and *drift* (fingerprint minus anchor) feed a ridge regression, which can continue the fade trend below the training labels, plus a LightGBM model of its residual. R never sees anchor or drift.

**5. One-sided ageing rule.** Capacity does not recover with use, so beyond the training mileage the extrapolating model may only *lower* the estimate:

```
ŷ = R                 if mileage ≤ m*   (m* = 99th percentile of training mileage)
ŷ = min(R, X)         if mileage >  m*
```

The rule has no tuned parameters.

**6. Outputs.** The snippet estimate, a causal 5,000 km average, a vehicle-level conformal interval and a low-capacity flag.

---

## Repository layout

```
├── src/                  experiments and method
│   ├── consolidate_evb.py      stream the EVBattery archive into float32 arrays + meta.csv
│   ├── evb_io.py               loaders (restricted unpickler: rebuilds array types only)
│   ├── features_evb.py         20 per-snippet summary features
│   ├── context_feats.py        causal fingerprint (+ anchor/drift with --anchor 1)
│   ├── exp01_leakage.py        snippet-random vs charge-event vs vehicle-disjoint splits
│   ├── exp02_deep.py           deep baselines (LSTM, InceptionTime, PatchTST)
│   ├── seq_models.py           sequence model definitions
│   ├── exp03_oof.py            main harness: trains one model under one split, saves every held-out prediction
│   ├── analyze_oof.py          accuracy, over-fitting, per-vehicle and fusion analysis of saved predictions
│   ├── compare_oof.py          paired vehicle-level comparison (Wilcoxon, bootstrap)
│   ├── exp09_support_blend.py  pre-registered support-weighted blend (failed; kept for transparency) + R/X merge
│   ├── a2b_eval.py             one-sided ageing rule, vehicle-disjoint and late-life splits
│   ├── a2b_cross.py            one-sided ageing rule, cross-manufacturer split
│   ├── exp12_trainshift.py     training-estimated shift control
│   ├── exp10_vehicle_conformal.py, exp11_fused_conformal.py   vehicle-level conformal intervals
│   ├── decision_metric.py      low-capacity flagging (precision / recall)
│   ├── exp13_debias.py, b_pd.py, b_pd2.py, b_smooth_control.py  label-bias model and partial dependence
│   ├── d2_build.py, d2_eval.py independent 20-vehicle fleet (build + evaluation)
│   ├── ntu_prepare.py, ntu_fold.py, ntu_summary.py   comparison with Arunan et al. under our protocol
│   ├── exp06_latent.py, exp07_validate.py, exp08_batteryprint.py, physics_ic.py, oneshot_calib.py
│   │                           negative-result experiments (latent targets, learned fingerprint, IC features, one-shot calibration)
│   └── context_feats.py ...
├── serve/                streaming service
│   ├── soh_model.py            Bundle + FleetEstimator (per-vehicle state, R, X, rule, fused estimate, flag)
│   ├── app.py                  FastAPI app
│   └── train_and_verify.py     training/serving skew test (replay vs offline)
├── analysis/             paper metrics and figures from saved predictions
│   ├── paper_metrics.py        Table "Full error metrics" incl. vehicle-cluster bootstrap intervals
│   ├── make_figs2.py           per-vehicle and learning-curve figures
│   └── make_pipeline.py        Figure 1 (method overview)
├── results/              summary JSON files behind the tables
├── requirements.txt
└── LICENSE
```

---

## Installation

Python 3.12 is recommended.

```bash
git clone https://github.com/AYASKA-in/ev-battery-fingerprint.git
cd ev-battery-fingerprint
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The tree models run on CPU. The sequence models (LSTM, InceptionTime, PatchTST) use PyTorch and a CUDA GPU if one is available; the paper's runs used a 4 GB laptop GPU (RTX 3050 Ti).

---

## Data

The data are **not** redistributed here. Download them from the original sources:

| Dataset | Licence | Source |
|---|---|---|
| **EVBattery** (He et al., 2023): 464 vehicles, 3 manufacturers, capacity labels for a subset | CC BY-NC-SA 4.0 (non-commercial) | figshare, doi:[10.6084/m9.figshare.23301881](https://doi.org/10.6084/m9.figshare.23301881) |
| **20-vehicle BAIC EU500 fleet** (Deng et al., *Applied Energy* 339, 120954, 2023) | MIT | https://github.com/TengMichael/battery-charging-data-of-on-road-electric-vehicles |

Suggested layout (feature files go to `feats/`, model outputs to `runs/`):

```
data/
├── raw/            EVBattery archives (one per manufacturer) and the Deng et al. repository
├── ds1/            consolidated manufacturer 1 (output of consolidate_evb.py)
├── ds2/            consolidated manufacturer 2
└── d2/             built 20-vehicle fleet (output of d2_build.py)
```

---

## Reproducing the paper

Commands are run from the repository root. `<...>` are paths you choose. Each step writes its own outputs, so steps can be re-run independently.

### 1. Prepare EVBattery

```bash
python src/consolidate_evb.py data/raw/<manufacturer1>.tar.gz data/ds1
python src/consolidate_evb.py data/raw/<manufacturer2>.tar.gz data/ds2

python src/features_evb.py data/ds1 feats/ds1.pkl
python src/context_feats.py data/ds1 feats/ds1.pkl feats/ds1_ctx2.pkl --window 300 --anchor 1
# repeat for ds2
```

### 2. How much weaker protocols overstate accuracy (Table 1)

```bash
python src/exp01_leakage.py ds1 ds2          # reads feats/<name>.pkl; snippet-random vs vehicle-disjoint
# same model under each protocol, with saved predictions (snippet-random, charge-event-disjoint, vehicle-disjoint):
for sp in random event5 vehicle5; do
  python src/exp03_oof.py data/ds1 feats/ds1.pkl runs/ds1_${sp}_s0 --model gbdt --split $sp --seed 0 --val_frac 0.2 --val_min 8 --patience 300
done
```

### 3. Reference estimator R with and without the fingerprint (Table 2)

The robust validation setting used throughout the paper is `--val_frac 0.2 --val_min 8 --patience 300`.

```bash
V="--val_frac 0.2 --val_min 8 --patience 300"
# no fingerprint
python src/exp03_oof.py data/ds1 feats/ds1.pkl      runs/ds1_noctx_s0 --model gbdt --split vehicle5 --seed 0 $V
# with fingerprint = R
python src/exp03_oof.py data/ds1 feats/ds1_ctx2.pkl runs/ds1_R_s0     --model gbdt --split vehicle5 --seed 0 $V
# leakage control: fingerprints permuted between vehicles
python src/exp03_oof.py data/ds1 feats/ds1_ctx2.pkl runs/ds1_perm_s0  --model gbdt --split vehicle5 --seed 0 --ctx_shuffle 1 $V

python src/analyze_oof.py runs/ds1_noctx_s0 runs/ds1_R_s0 runs/ds1_perm_s0
python src/compare_oof.py runs/ds1_noctx_s0 runs/ds1_R_s0      # paired vehicle-level test (B better if negative)
```

Deep baselines: `--model lstm|inception|patchtst` (add `--ctx 1 --clip_ctx 1` to give them the fingerprint).

### 4. Later life and the one-sided ageing rule (Tables 3–4, Figs 2–3)

```bash
for s in 1 2 3 4; do
  python src/exp03_oof.py data/ds1 feats/ds1_ctx2.pkl runs/ds1_late_R_s$s --model gbdt --split latelife --seed $s $V
  python src/exp03_oof.py data/ds1 feats/ds1_ctx2.pkl runs/ds1_late_X_s$s --model gbdt --split latelife --seed $s --fade 1 $V
  # merge R and X (also evaluates the failed pre-registered blend)
  python src/exp09_support_blend.py data/ds1 feats/ds1_ctx2.pkl runs/ds1_late_R_s$s runs/ds1_late_X_s$s latelife runs/ds1_late_RX_s$s
  # frozen one-sided rule
  python src/a2b_eval.py data/ds1 runs/ds1_late_RX_s$s latelife
done
```

Replace `latelife` by `vehicle5` for the vehicle-disjoint check of the rule. Seed 0 is exploratory; seeds 1–4 are the confirmatory runs reported in the paper.

Simpler corrections (Table 4):

```bash
python src/exp03_oof.py data/ds1 feats/ds1_ctx2.pkl runs/ds1_late_mono_s1 --model gbdt --split latelife --seed 1 --mono 1 $V
python src/exp12_trainshift.py data/ds1 feats/ds1_ctx2.pkl runs/ds1_late_RX_s1_A2b_oof.csv.gz latelife 1 results/M_trainshift_late_s1_ds1.json
```

### 5. Cross-manufacturer test

```bash
python src/exp03_oof.py data/ds1 feats/ds1_ctx2.pkl runs/x21_R_s0 --model gbdt --split cross \
       --train_src data/ds2 --train_feats feats/ds2_ctx2.pkl --seed 0 $V
python src/exp03_oof.py data/ds1 feats/ds1_ctx2.pkl runs/x21_X_s0 --model gbdt --split cross \
       --train_src data/ds2 --train_feats feats/ds2_ctx2.pkl --seed 0 --fade 1 $V
python src/a2b_cross.py data/ds1 data/ds2 runs/x21_R_s0 runs/x21_X_s0 runs/x21_rule_s0
```

### 6. Independent 20-vehicle fleet (Supplementary Table S4)

```bash
python src/d2_build.py data/raw/battery-charging-data-of-on-road-electric-vehicles data/d2
python src/d2_eval.py  data/d2 results/d2_baic20_results.json 1,2,3
```

The current channel, duration and charge throughput are withheld from the model here, because the labels are computed from them.

### 7. Intervals, flagging and label bias

```bash
python src/exp10_vehicle_conformal.py runs/ds1_late_RX_s1_A2b_oof.csv.gz   # input: an ageing-rule OOF file
python src/decision_metric.py runs/ds1_late_RX_s1_A2b_oof.csv.gz 45
python src/exp13_debias.py data/ds2 feats/ds2_ctx2.pkl runs/ds2_debias vehicle5 0
python src/b_pd2.py data/ds2 feats/ds2_ctx2.pkl results/labelbias_pd_ds2.json   # partial dependence of the label-bias term (Fig. 4)
```

### 8. Paper tables and figures

```bash
python analysis/paper_metrics.py     # full metric table with vehicle-cluster bootstrap intervals
python analysis/make_figs2.py        # per-vehicle and learning-curve figures
python analysis/make_pipeline.py     # Figure 1 (writes analysis/fig_pipeline.pdf/.png)
```

`analysis/*` read the saved out-of-fold predictions from `results/oof/`. These files are large and are not in the repository; they are available from the authors on request.

---

## Result files and where they appear in the paper

| File | Paper |
|---|---|
| `paper_metrics.json` | Table 2 (full error metrics, bootstrap intervals) |
| `combine_ablation.json` | Supplementary Table S6 (combination operator and threshold) |
| `M_trainshift_*.json` | Table 4 (training-estimated shift and uniform shift controls) |
| `V_ablate_*.json`, `V_hparam_*.json` | Supplementary Table S5 (feature groups, hyper-parameters) |
| `V_curve_*.json` | Supplementary Fig. S2a (learning curve) |
| `V_resid_*.json` | Residual correlation with charging conditions |
| `d2_baic20_results.json` | Supplementary Table S4 (independent fleet) |
| `Q2_ntu_vs_ours_*.json` | Comparison with the self-supervised model of Arunan et al. |
| `serving_verification_ds2_fold0.json` | Training/serving consistency and latency |

---

## Streaming service

Train a deployable bundle on one fold and verify it against the offline pipeline:

```bash
python serve/train_and_verify.py data/ds2 feats/ds2_ctx2.pkl bundle 0 3
```

This trains R and X on the training vehicles of fold 0, replays three held-out vehicles snippet by snippet, and checks that every feature and prediction equals the offline one. It also reports latency and state size.

Run the HTTP service:

```bash
cd serve
SOH_BUNDLE=../bundle SOH_THRESHOLD_AH=38.25 uvicorn app:app --port 8000
```

| Endpoint | Body / result |
|---|---|
| `POST /vehicles/{vehicle_id}/snippets` | `{"mileage_km": float, "snippet": [[8 floats] × 128]}`. Channels: mean cell V, current, SOC, max cell V, min cell V, max temp, min temp, time (s). Returns the estimate, R, X, whether the rule is active, the 5,000 km fused value and the low-capacity flag. Snippets must arrive in mileage order. |
| `GET /vehicles/{vehicle_id}` | Latest state of the vehicle. |

Per-vehicle state is about 300 × 8 floats, kept in memory; persist it externally for multi-instance deployments.

---

## Evaluation protocol

- **Vehicle-disjoint:** 5-fold grouped cross-validation with the vehicle as the group. No vehicle is in both training and test.
- **Late life:** same folds, but trained only on rows below the 60th percentile of training mileage and tested on held-out vehicles at or above it.
- **Cross-manufacturer:** train on one manufacturer, test on the other.
- **Validation:** 20 % of training vehicles (at least 8) held out for early stopping, patience 300.
- **Statistics:** per-vehicle RMSE, two-sided Wilcoxon signed-rank test over vehicles, and 95 % intervals from a bootstrap over whole vehicles (2,000 resamples).
- **Seeds:** seeds change the validation vehicles and model randomness, not the test vehicles. Design choices made after seed 0 were frozen and confirmed on seeds 1–4 and on the independent fleet.

---

## Limitations

- The ageing rule was formulated after the exploratory seed. It was then frozen, but the confirmatory seeds reuse the same test vehicles; the 20-vehicle fleet is the only fully out-of-sample test.
- Capacity labels are on-board estimates, not laboratory tests, and are partly condition-dependent.
- Vehicle-level prediction intervals meet their coverage target but are wide (about 10 % of capacity).
- EVBattery voltages are perturbed for anonymisation, which rules out incremental-capacity features.

---

## Citation

If you use this code, please cite the paper. The full reference will be added on publication.

```bibtex
@article{moningi_ev_fingerprint,
  author  = {Moningi, Rohit and Tripathy, Asis Kumar and Pal, Yajush},
  title   = {Label-free vehicle fingerprints and a one-sided ageing rule improve battery capacity estimates for unseen electric vehicles},
  journal = {Scientific Reports},
  note    = {Submitted}
}
```

Please also cite the datasets: He et al., *EVBattery* (doi:10.6084/m9.figshare.23301881), and Deng et al., *Applied Energy* 339, 120954 (2023).

---

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets keep their own licences: EVBattery is CC BY-NC-SA 4.0 (non-commercial use only), and the Deng et al. data are MIT.

## Contact

Asis Kumar Tripathy, School of Computer Science, Engineering and Information Systems, Vellore Institute of Technology, Vellore, India: asistripathy@vit.ac.in
