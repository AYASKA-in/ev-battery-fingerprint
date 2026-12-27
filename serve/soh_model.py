"""Fleet capacity estimation — model bundle and streaming predictor (serving side of the paper's method).

Method (identical to the offline experiments):
  * per-snippet summary features (features_evb.snippet_features) + odometer mileage;
  * causal label-free vehicle fingerprint: rolling median of 8 statistics over the vehicle's last W=300 snippets (min 30), plus history count;
  * reference estimator R: LightGBM on features + mileage + fingerprint;
  * extrapolating estimator X: ridge on [anchor, drift, mileage] (inputs clipped to +-3 sd) + LightGBM on the residual; the anchor is the
    vehicle's fingerprint at its first snippet with >= 100 history snippets (strictly causal: before that, drift = 0);
  * one-sided ageing rule: estimate = R if mileage <= m* (99th pct of training mileage) else min(R, X);
  * fleet view: causal 5,000 km mean of the vehicle's estimates, flag if below a capacity threshold.
"""
import collections, json, os, sys, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "soh"))
from features_evb import snippet_features

CTX = ["ah_per_dsoc", "dv_per_ah", "v_mean", "spread_mean", "tmax_mean", "i_abs_mean", "soc_start", "dsoc"]
W, MIN_P, ANCHOR_N, FUSE_KM = 300, 30, 100, 5000.0
HP = dict(n_estimators=2000, learning_rate=0.03, subsample=0.8, subsample_freq=1, num_leaves=63, min_child_samples=50,
          colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=-1)


def time_channel(x):
    x = x.astype(np.float32).copy(); t = x[..., 7]
    x[..., 7] = np.clip(np.diff(t, axis=-1, prepend=t[..., :1]), 0, 600); return x


class Bundle:
    """Trained R and X plus the constants the serving side needs."""
    def __init__(self, R, Xg, ridge, feats, feats_x, pcols, mu, sd, med, m_star):
        self.R, self.Xg, self.ridge, self.feats, self.feats_x, self.pcols = R, Xg, ridge, feats, feats_x, pcols
        self.mu, self.sd, self.med, self.m_star = mu, sd, med, m_star

    def predict_frame(self, D):
        """Batch prediction from a frame holding feats + anc_*/dlt_* columns (offline path; also used to test serving skew)."""
        r = self.R.predict(D[self.feats])
        Z = np.clip(((D[self.pcols].fillna(self.med) - self.mu) / self.sd).values, -3, 3)
        x = Z @ self.ridge["coef"] + self.ridge["intercept"] + self.Xg.predict(D[self.feats_x])
        est = np.where(D["mileage"].values > self.m_star, np.minimum(r, x), r)
        return r, x, est

    def save(self, d):
        os.makedirs(d, exist_ok=True); self.R.booster_.save_model(f"{d}/R.txt"); self.Xg.booster_.save_model(f"{d}/X_resid.txt")
        json.dump({"feats": self.feats, "feats_x": self.feats_x, "pcols": self.pcols, "ridge": {"coef": list(map(float, self.ridge["coef"])), "intercept": float(self.ridge["intercept"])},
                   "mu": self.mu.to_dict(), "sd": self.sd.to_dict(), "med": self.med.to_dict(), "m_star": float(self.m_star)}, open(f"{d}/bundle.json", "w"), indent=1)

    @staticmethod
    def load(d):
        j = json.load(open(f"{d}/bundle.json"))
        class _B:   # thin wrapper so loaded boosters expose .predict on DataFrames like the sklearn objects
            def __init__(s, path): s.b = lgb.Booster(model_file=path)
            def predict(s, X): return s.b.predict(X)
        return Bundle(_B(f"{d}/R.txt"), _B(f"{d}/X_resid.txt"), {"coef": np.array(j["ridge"]["coef"]), "intercept": j["ridge"]["intercept"]},
                      j["feats"], j["feats_x"], j["pcols"], pd.Series(j["mu"]), pd.Series(j["sd"]), pd.Series(j["med"]), j["m_star"])


class VehicleState:
    def __init__(self):
        self.hist = collections.deque(maxlen=W); self.n = 0; self.anchor = None; self.est = collections.deque()  # (mileage, estimate)

    def update(self, stats):
        self.hist.append(stats); self.n += 1
        H = np.array(self.hist, dtype=float); ok = (~np.isnan(H)).sum(0) >= MIN_P     # pandas rolling semantics: per-column non-NaN count
        if not ok.any(): return None
        with np.errstate(all="ignore"):
            ctx = np.where(ok, np.nanmedian(np.where(np.isnan(H), np.nan, H), axis=0), np.nan)
        if self.anchor is None and self.n >= ANCHOR_N: self.anchor = ctx.copy()
        return ctx


class FleetEstimator:
    """Streaming estimator: feed each vehicle's snippets in time order; keeps only O(W) state per vehicle."""
    def __init__(self, bundle, threshold_ah=None):
        self.b = bundle; self.state = collections.defaultdict(VehicleState); self.threshold = threshold_ah

    def ingest(self, vehicle, snippet, mileage):
        f = snippet_features(snippet[None].astype(np.float32))   # raw time channel, exactly as offline
        st = self.state[vehicle]; ctx = st.update(f[CTX].values[0])
        row = f.copy(); row["mileage"] = mileage
        for j, c in enumerate(CTX):
            row["ctx_" + c] = np.nan if ctx is None else ctx[j]
        row["ctx_n_hist"] = st.n
        anc = ctx if (st.anchor is None or ctx is None) else st.anchor
        for j, c in enumerate(CTX):
            a = np.nan if anc is None else anc[j]; row["anc_" + c] = a; row["dlt_" + c] = (row["ctx_" + c].values[0] - a) if anc is not None else np.nan
        r, x, est = self.b.predict_frame(row)
        st.est.append((mileage, float(est[0])))
        while st.est and st.est[0][0] <= mileage - FUSE_KM: st.est.popleft()
        fused = float(np.mean([e for _, e in st.est]))
        out = {"vehicle": vehicle, "mileage": float(mileage), "R": float(r[0]), "X": float(x[0]), "estimate": float(est[0]),
               "rule_active": bool(mileage > self.b.m_star), "fused_5000km": fused, "history_snippets": st.n}
        if self.threshold is not None: out["below_threshold"] = fused < self.threshold
        return out, row
