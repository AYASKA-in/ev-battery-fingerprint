"""Physics feature: incremental-capacity (dQ/dV) reconstruction from fragmented charging snippets.
For each snippet, charge increments |I|*dt/3600 are assigned to 10 mV voltage bins (by mid-voltage) together with
the positive voltage rise in that bin. Pooling many snippets (an event, or a vehicle mileage window) gives a ratio
estimate of dQ/dV per bin; integrating over the label's window (3.77-4.05 V) estimates the labelled capacity.
No labels are used."""
import numpy as np

EDGES = np.round(np.arange(3.60, 4.201, 0.01), 3)   # 60 bins of 10 mV
LO, HI = 3.77, 4.05

def snippet_bins(x):
    """x: (n,128,8) -> dq (n,60) Ah per bin, dv (n,60) volts risen per bin."""
    v, i, t = x[:, :, 0], x[:, :, 1], x[:, :, 7]
    dt = np.clip(np.diff(t, axis=1), 0, 60); vm = 0.5 * (v[:, 1:] + v[:, :-1]); dvs = np.diff(v, axis=1)
    dq = np.abs(0.5 * (i[:, 1:] + i[:, :-1])) * dt / 3600.0
    ok = (dvs > 0) & (dt > 0)
    b = np.clip(np.searchsorted(EDGES, vm) - 1, 0, len(EDGES) - 2)
    n = x.shape[0]; DQ = np.zeros((n, len(EDGES) - 1)); DV = np.zeros_like(DQ)
    rows = np.repeat(np.arange(n), vm.shape[1]).reshape(vm.shape)
    np.add.at(DQ, (rows[ok], b[ok]), dq[ok]); np.add.at(DV, (rows[ok], b[ok]), dvs[ok])
    return DQ, DV

def capacity_from_pool(DQ, DV, min_dv=0.004):
    """Pooled bins -> estimated Ah over [LO,HI]; bins with too little voltage rise are filled by interpolation.
    Returns (estimate, fraction of window bins observed)."""
    q, d = DQ.sum(0), DV.sum(0)
    centers = 0.5 * (EDGES[1:] + EDGES[:-1]); w = (centers > LO) & (centers < HI)
    dens = np.where(d > min_dv, q / np.maximum(d, 1e-9), np.nan)          # Ah per volt
    obs = ~np.isnan(dens[w]); frac = obs.mean()
    if obs.sum() < 3: return np.nan, frac
    cw = centers[w]; dw = dens[w]
    dw = np.interp(cw, cw[obs], dw[obs])                                   # fill gaps
    return float(np.sum(dw * 0.01)), float(frac)
