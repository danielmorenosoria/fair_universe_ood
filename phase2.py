from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import ConvexHull

import conditioning as cond
from conditioning import NBINS, SEED, STRENGTH, ConditionalEmulator
from wlood import CACHE, DATA, MAP_SHAPE, NOISE_SIGMA, PIX, PeakCounts, ell_grid

ALPHA = np.logspace(-3, np.log10(0.05), 100)
N_FIT, N_REF = 224, 32
B = 8

CORNER = ell_grid(MAP_SHAPE) >= 5400
WEIGHT = np.full(CORNER.shape, 2.0)
WEIGHT[:, [0, -1]] = 1


class MapSummary:
    def __init__(self, mask):
        self.mask, self.peaks = mask, PeakCounts(mask)

    def __call__(self, x):
        v = x[self.mask]
        z = (v - v.mean()) / v.std()
        w = WEIGHT * CORNER
        corner = (np.abs(np.fft.rfft2(x)) ** 2 * w).sum() / w.sum() / x.size
        return np.r_[cond.ps.log(x), np.log1p(self.peaks(x)), (z**3).mean(), (z**4).mean() - 3,
                     np.sqrt(corner / self.mask.mean())]


SPECTRUM, SHAPE, NOISE = slice(0, NBINS), slice(NBINS, NBINS + 13), NBINS + 13


def summaries(store, threads=8):
    path = CACHE / "phase2" / "summaries.npz"
    if path.exists():
        return dict(np.load(path))
    f = MapSummary(store.mask)
    maps = np.load(DATA / "WIDE12H_bin2_2arcmin_kappa_test_phase2_new.npy", mmap_mode="r")

    def simulated(lo, hi, seed, kind="none"):
        pairs = [(c, s) for c in range(store.n_cosmo) for s in range(lo, hi)]
        return pool.map(lambda p: f(cond.observe(store, *p, kind, STRENGTH.get(kind, 1), seed)), pairs)

    with ThreadPoolExecutor(threads) as pool:
        out = {"fit": simulated(0, N_FIT, SEED + 10), "ref": simulated(N_FIT, N_FIT + N_REF, SEED + 20),
               "test": pool.map(lambda m: f(store.pad(m)), maps)}
        out |= {k: simulated(N_FIT, N_FIT + N_REF, SEED + 20, k) for k in STRENGTH}
        out = {k: np.array(list(v)) for k, v in out.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def noiseless_pixels():
    path = CACHE / "phase2" / "blank_pixels.npy"
    if not path.exists():
        maps = np.load(DATA / "WIDE12H_bin2_2arcmin_kappa_test_phase2_new.npy", mmap_mode="r")
        np.save(path, np.concatenate([(maps[i:i + 250] == 0).sum(1) for i in range(0, len(maps), 250)]))
    return np.load(path)


class ShapeStatistic:
    def __init__(self, x, cosmology):
        n = x.shape[1]
        r = x - x.mean(1, keepdims=True)
        cov = np.einsum("cni,cnj->cij", r, r) / (n - x.shape[2] - 2)
        self.mu = LinearNDInterpolator(cosmology, x.mean(1))
        self.cov = LinearNDInterpolator(cosmology, cov)

    def __call__(self, x, theta):
        r, cov = x - self.mu(theta), self.cov(theta)
        return np.einsum("ni,ni->n", r, np.linalg.solve(cov, r[..., None])[..., 0]) + np.linalg.slogdet(cov)[1]


def neg_log_p(x, ref):
    ref = np.sort(ref)
    return -np.log((len(ref) - np.searchsorted(ref, x, side="left") + 1) / (len(ref) + 1))


class Detector:
    def __init__(self, fit, store, cosmologies=None):
        c = np.arange(store.n_cosmo) if cosmologies is None else cosmologies
        fit = fit.reshape(store.n_cosmo, N_FIT, -1)[c]
        theta, baryon = store.cosmology[c], store.nuisance[c, :N_FIT, :2]
        self.spectra = {b: ConditionalEmulator(fit[:, :, SPECTRUM], theta, baryon, b) for b in (1, B)}
        self.shape = ShapeStatistic(fit[:, :, SHAPE], theta)
        self.ref = None

    def parts(self, x):
        one, many = (self.spectra[b](x[:, SPECTRUM]) for b in (1, B))
        return {"χ², 1 bin": one["chi2"], "NLL, 1 bin": one["nll"], f"NLL, {B} bins": many["nll"],
                "peaks + shape": self.shape(x[:, SHAPE], many["theta"])}

    def __call__(self, x):
        out = self.parts(x)
        if self.ref is None:
            self.ref = out
        pair = (f"NLL, {B} bins", "peaks + shape")
        return out | {"combined": sum(neg_log_p(out[k], self.ref[k]) for k in pair)}


def excess(test, ref):
    return ((test[:, None] > np.quantile(ref, 1 - ALPHA)).mean(0) - ALPHA).mean()


def bootstrap(scores, n_cosmo, n=1000, seed=1):
    # The nuisance values repeat across cosmologies, so reference maps are resampled by row and by column.
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n) for k in scores}
    n_test = len(next(iter(scores.values()))[0])
    for b in range(n):
        c, s = rng.integers(0, n_cosmo, n_cosmo), rng.integers(0, N_REF, N_REF)
        i = (c[:, None] * N_REF + s).ravel()
        j = rng.integers(0, n_test, n_test)
        for k, (test, ref) in scores.items():
            out[k][b] = excess(test[j], ref[i])
    return out


def unseen_cosmologies(fit, ref, store, n_folds=10):
    interior = np.setdiff1d(np.arange(store.n_cosmo), ConvexHull(store.cosmology).vertices)
    folds = np.array_split(np.random.default_rng(0).permutation(interior), n_folds)
    ref = ref.reshape(store.n_cosmo, N_REF, -1)
    out = {}
    for held in folds:
        seen = np.setdiff1d(np.arange(store.n_cosmo), held)
        model = Detector(fit, store, seen)
        a = model(ref[seen].reshape(-1, ref.shape[-1]))
        b = model(ref[held].reshape(-1, ref.shape[-1]))
        for k in a:
            cut = np.quantile(a[k], 1 - ALPHA)
            out.setdefault(k, []).extend(((b[k].reshape(len(held), N_REF, 1) > cut).mean(1) - ALPHA).mean(1))
    return {k: np.array(v) for k, v in out.items()}


def add_noise(x, fraction, mask):
    y = x.copy()
    extra = (NOISE_SIGMA * PIX) ** 2 * mask.mean() * ((1 + fraction) ** 2 - 1)
    y[:, SPECTRUM] = np.log10(10 ** x[:, SPECTRUM] + extra)
    return y
