from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import binary_erosion, gaussian_filter
from sklearn.metrics import roc_auc_score, roc_curve

DATA = Path("public_data")
CACHE = Path("cache")
SEED = 20260808

PARAMS = ["Omega_m", "S8", "T_AGN", "f0", "dz"]
MAP_SHAPE = (1424, 176)
PIX_ARCMIN = 2.0
PIX = np.deg2rad(PIX_ARCMIN / 60)
NOISE_SIGMA = 0.4 / np.sqrt(2 * 30.0 * PIX_ARCMIN**2)

ELL_EDGES = np.logspace(np.log10(100), np.log10(5000), 13)
PEAK_EDGES = np.array([-2, -1, 0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, np.inf])

DIP_AMPS = (0.05, 0.10, 0.20)
NOISE_FACTORS = (0.7, 1.3)
N_HOLDOUT = 16


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.7,
        "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8,
    })


def cached(tag, fn, cache=CACHE):
    path = Path(cache) / f"{tag}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, fn())
    return np.load(path)


def load_mask():
    return np.load(DATA / "WIDE12H_bin2_2arcmin_mask.npy")


class MapStore:
    def __init__(self):
        self.mask = load_mask()
        self.label = np.load(DATA / "label_newrealization.npy")
        self.n_cosmo, self.n_sys = self.label.shape[:2]
        self.npix = int(self.mask.sum())
        self.cosmology = self.label[:, 0, :2]
        self.nuisance = self.label[:, :, 2:]
        self._kappa = None

    @property
    def kappa(self):
        if self._kappa is None:
            self._kappa = np.load(DATA / "WIDE12H_bin2_2arcmin_kappa_newrealization.npy", mmap_mode="r")
        return self._kappa

    def row(self, c, s):
        return np.asarray(self.kappa[c, s], dtype=np.float64)

    def pad(self, vec):
        x = np.zeros(self.mask.shape)
        x[self.mask] = vec
        return x

    def noisy_map(self, c, s, rng):
        return self.pad(self.row(c, s) + rng.standard_normal(self.npix) * NOISE_SIGMA)


# Phase 2 metric from the FAIR Universe weak lensing starting kit.
def score_curve(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    grid = np.logspace(-3, np.log10(0.05), 100)
    return grid, np.interp(grid, fpr, tpr)


def evaluate(s_ind, s_ood):
    y = np.r_[np.zeros(len(s_ind), int), np.ones(len(s_ood), int)]
    s = np.r_[s_ind, s_ood]
    fpr, tpr = score_curve(y, s)
    return {"score": tpr.mean(), "auroc": roc_auc_score(y, s), "fpr": fpr, "tpr": tpr}


def neg_pvalue(ts, ref, two_sided=False):
    ref = np.sort(ref)
    p = (len(ref) - np.searchsorted(ref, ts, side="right")) / len(ref)
    return -2 * np.minimum(p, 1 - p) if two_sided else -p


def ell_grid(shape, pix=PIX):
    ky = np.fft.fftfreq(shape[0], d=pix)[:, None]
    kx = np.fft.rfftfreq(shape[1], d=pix)[None, :]
    return 2 * np.pi * np.sqrt(ky**2 + kx**2)


class PowerSpectrum:
    def __init__(self, shape=MAP_SHAPE, edges=ELL_EDGES, pix=PIX):
        self.nbins = len(edges) - 1
        ell = ell_grid(shape, pix)
        idx = np.searchsorted(edges, ell)
        self.dup = slice(1, -1) if shape[1] % 2 == 0 else slice(1, None)
        self.i_all, self.i_dup = idx.ravel(), idx[:, self.dup].ravel()
        self.nmode = np.maximum(self._bin(np.ones_like(ell)), 1)
        self.ell = self._bin(ell) / self.nmode
        self.norm = pix**2 / shape[0] / shape[1]

    def _bin(self, f):
        n = self.nbins + 2
        return (np.bincount(self.i_all, f.ravel(), n)
                + np.bincount(self.i_dup, f[:, self.dup].ravel(), n))[1:-1]

    def __call__(self, x):
        return self._bin(np.abs(np.fft.rfft2(x)) ** 2) / self.nmode * self.norm

    def log(self, x):
        return np.log10(self(x))


class PeakCounts:
    def __init__(self, mask, smooth_arcmin=2.0, edges=PEAK_EDGES):
        self.mask, self.edges = mask, edges
        self.s = s = smooth_arcmin / PIX_ARCMIN
        m = mask.astype(float)
        self.den = gaussian_filter(m, s, mode="constant")
        var = gaussian_filter(m, s / np.sqrt(2), mode="constant") / (4 * np.pi * s**2)
        good = self.den > 1e-6 * self.den.max()
        self.sigma = np.full(mask.shape, np.inf)
        self.sigma[good] = NOISE_SIGMA * np.sqrt(np.maximum(var[good], 0)) / self.den[good]
        self.sigma[self.sigma <= 0] = np.inf
        self.interior = binary_erosion(mask, np.ones((3, 3), bool)) & (self.den > 0.6 * self.den.max())

    def snr(self, x):
        num = gaussian_filter(x * self.mask, self.s, mode="constant")
        out = np.zeros_like(num)
        np.divide(num, self.den, out=out, where=self.den > 1e-6)
        return out / self.sigma

    def __call__(self, x):
        nu = self.snr(x)
        h, w = nu.shape
        c = nu[1:-1, 1:-1]
        peak = self.interior[1:-1, 1:-1].copy()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    peak &= c > nu[1 + di:h - 1 + di, 1 + dj:w - 1 + dj]
        return np.histogram(c[peak], bins=self.edges)[0].astype(float)


class Scattering:
    def __init__(self, mask, J=4, L=4):
        from kymatio.numpy import Scattering2D
        self.mask = mask
        self.S = Scattering2D(J=J, L=L, shape=mask.shape)
        keys = [(-1, -1)] + [(j, -1) for j in range(J) for _ in range(L)]
        keys += [(j1, j2) for j1 in range(J) for j2 in range(j1 + 1, J) for _ in range(L * L)]
        keys = np.array(keys)
        first = [np.flatnonzero((keys == (j, -1)).all(1)) for j in range(J)]
        second = [np.flatnonzero((keys == (j1, j2)).all(1)) for j1 in range(J) for j2 in range(j1 + 1, J)]
        self.groups = first + second

    def __call__(self, x):
        s = self.S(x * self.mask)
        s = s.reshape(len(s), -1).mean(1)
        return np.log10(np.maximum([s[g].mean() for g in self.groups], 1e-30))


def noise_estimate(x, mask, ps, n_bins=3):
    return np.sqrt(ps(x)[-n_bins:].mean() / (PIX**2 * mask.mean()))


class BaryonDip:
    def __init__(self, shape=MAP_SHAPE, ell0=1200.0, width=0.25):
        ell = ell_grid(shape)
        self.kernel = np.zeros_like(ell)
        pos = ell > 0
        self.kernel[pos] = np.exp(-np.log(ell[pos] / ell0) ** 2 / (2 * width**2))
        self.shape = shape

    def __call__(self, x, amp, mask):
        return np.fft.irfft2(np.fft.rfft2(x) * (1 - amp * self.kernel), s=self.shape) * mask


class ProxySet:
    def __init__(self, name):
        index = pd.read_csv(CACHE / "proxy" / "index.csv")
        self.name = name
        self.df = index[index["set"] == name].reset_index(drop=True)
        self.mask = load_mask()

    def __len__(self):
        return len(self.df)

    @property
    def X(self):
        return np.load(CACHE / "proxy" / f"{self.name}.npy", mmap_mode="r")

    def padded(self, i, dtype=np.float64):
        x = np.zeros(self.mask.shape, dtype)
        x[self.mask] = self.X[i]
        return x

    def by_cosmology(self, features):
        order = np.lexsort((self.df["sys"], self.df["cosmo"]))
        n = self.df["cosmo"].nunique()
        theta = self.df[["Omega_m", "S8"]].values[order].reshape(n, -1, 2)[:, 0]
        return features[order].reshape(n, len(order) // n, -1), theta


def build_proxy_sets(store, threads=8):
    out = CACHE / "proxy"
    out.mkdir(parents=True, exist_ok=True)
    z = (store.cosmology - store.cosmology.mean(0)) / store.cosmology.std(0)
    hold = np.sort(np.argsort(np.linalg.norm(z, axis=1))[-N_HOLDOUT:])
    ind = np.setdiff1d(np.arange(store.n_cosmo), hold)
    dip = BaryonDip()

    def pairs(cosmos, lo, hi):
        return np.stack(np.meshgrid(cosmos, np.arange(lo, hi), indexing="ij"), -1).reshape(-1, 2)

    jobs = {
        "ind_train": (pairs(ind, 0, 20), 0.0, 1.0),
        "ind_val": (pairs(ind, 20, 34), 0.0, 1.0),
        "ind_control": (pairs(ind, 34, 44), 0.0, 1.0),
        "ood_holdout": (pairs(hold, 0, 64), 0.0, 1.0),
    }
    for a in DIP_AMPS:
        jobs[f"ood_alt_a{round(a * 100):02d}"] = (pairs(ind, 34, 44), a, 1.0)
    for f in NOISE_FACTORS:
        jobs[f"ood_noise_s{round(f * 10):02d}"] = (pairs(ind, 34, 44), 0.0, f)

    rows = []
    for name, (cs, amp, factor) in jobs.items():
        rows += [dict(set=name, amp=amp, noise_factor=factor, row=j, cosmo=c, sys=s,
                      **dict(zip(PARAMS, store.label[c, s]))) for j, (c, s) in enumerate(cs)]
        path = out / f"{name}.npy"
        if path.exists():
            continue
        maps = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(cs), store.npix))

        def make(j):
            c, s = cs[j]
            v = store.row(c, s)
            if amp:
                v = dip(store.pad(v), amp, store.mask)[store.mask]
            rng = np.random.default_rng((SEED, int(c), int(s)))
            maps[j] = v + rng.standard_normal(store.npix) * NOISE_SIGMA * factor

        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(make, range(len(cs))))
        maps.flush()
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)


class GaussianEmulator:
    def __init__(self, summaries, cosmology, ngrid=41):
        n_cosmo, n_real, nd = summaries.shape
        mu = summaries.mean(1)
        resid = (summaries - mu[:, None]).reshape(-1, nd)
        dof = len(resid) - n_cosmo
        hartlap = (dof - nd - 1) / dof
        self.icov = hartlap * np.linalg.inv(resid.T @ resid / dof)

        lo, hi = cosmology.min(0), cosmology.max(0)
        grid = np.stack(np.meshgrid(*[np.linspace(a, b, ngrid) for a, b in zip(lo, hi)],
                                    indexing="ij"), -1).reshape(-1, 2)
        mu = LinearNDInterpolator(cosmology, mu)(grid)
        inside = np.isfinite(mu).all(1)
        self.grid, self.mu = grid[inside], mu[inside]

    def chi2(self, d):
        d = np.atleast_2d(d)
        md = self.mu @ self.icov
        q = (np.einsum("ni,ij,nj->n", d, self.icov, d)[:, None]
             - 2 * d @ md.T + np.einsum("gi,gi->g", md, self.mu))
        return q.min(1)
