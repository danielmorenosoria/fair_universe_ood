from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter
from scipy.special import logsumexp
from sklearn.cluster import KMeans

from wlood import MAP_SHAPE, NOISE_SIGMA, PIX, PowerSpectrum, ell_grid

SEED = 20260807
NBINS = 10
KINDS = ["smooth", "scale", "suppress", "mask_pattern"]
STRENGTH = {"smooth": 1.2923, "scale": 9.4459, "suppress": 10.0, "mask_pattern": 0.1271}
BLOCK = 32

ps = PowerSpectrum(edges=np.logspace(2, 4, NBINS + 1))
ell = ell_grid(MAP_SHAPE, PIX)
HIGH_ELL = np.zeros_like(ell)
HIGH_ELL[ell > 0] = 1 / (1 + (2000.0 / ell[ell > 0]) ** 2)


def _chessboard(p, rng):
    n0, n1 = (-(-n // BLOCK) for n in MAP_SHAPE)
    i, j = np.indices((n0, n1))
    drop = ((i + j) % 2 == 0) & (rng.random((n0, n1)) < p)
    return np.kron(~drop, np.ones((BLOCK, BLOCK), bool))[:MAP_SHAPE[0], :MAP_SHAPE[1]]


# Anomaly families follow Diao, Dai & Seljak (arXiv:2505.00632).
def observe(store, c, s, kind="none", strength=1.0, seed=SEED, rep=0):
    mask = store.mask
    x = store.pad(store.row(c, s))
    if kind == "scale":
        x *= 1 - 0.05 * strength
    elif kind == "smooth":
        num = gaussian_filter(x, strength, mode="constant")
        den = gaussian_filter(mask.astype(float), strength, mode="constant")
        x = np.divide(num, den, out=np.zeros_like(x), where=den > 1e-3) * mask
    elif kind == "suppress":
        transfer = 1 - min(0.1 * strength, 1) * HIGH_ELL
        x = np.fft.irfft2(np.fft.rfft2(x) * transfer, s=x.shape) * mask
    noise = np.random.default_rng((seed, int(c), int(s), rep))
    x[mask] += noise.standard_normal(store.npix) * NOISE_SIGMA
    if kind == "mask_pattern":
        x *= _chessboard(strength, np.random.default_rng((seed, int(c), int(s), rep, 991)))
    return x


def log_spectra(store, realizations, kind="none", strength=1.0, seed=SEED, threads=8):
    pairs = [(c, s) for c in range(store.n_cosmo) for s in realizations]
    with ThreadPoolExecutor(threads) as pool:
        return np.array(list(pool.map(lambda p: ps.log(observe(store, *p, kind, strength, seed)), pairs)))


class ConditionalEmulator:
    def __init__(self, logcl, cosmology, baryon, n_bins=1, ngrid=45, seed=0):
        n_cosmo, n_real, nd = logcl.shape
        flat = baryon.reshape(-1, baryon.shape[-1])
        z = (flat - flat.mean(0)) / flat.std(0)
        which = np.zeros(len(z), int) if n_bins == 1 else KMeans(n_bins, n_init=10, random_state=seed).fit_predict(z)
        which = which.reshape(n_cosmo, n_real)
        counts = np.stack([(which == b).sum(1) for b in range(n_bins)], 1)
        self.margin = counts.min() - nd - 2
        if self.margin <= 0:
            raise ValueError(f"{n_bins} bins leave only {counts.min()} maps for a {nd}-d covariance")

        mu = np.zeros((n_cosmo, n_bins, nd))
        cov = np.zeros((n_cosmo, n_bins, nd, nd))
        for c, b in np.ndindex(n_cosmo, n_bins):
            d = logcl[c, which[c] == b]
            mu[c, b] = d.mean(0)
            r = d - mu[c, b]
            cov[c, b] = r.T @ r / (len(d) - nd - 2)
        self.logw = np.log(counts.sum(0) / counts.sum())

        lo, hi = cosmology.min(0), cosmology.max(0)
        grid = np.stack(np.meshgrid(*[np.linspace(a, b, ngrid) for a, b in zip(lo, hi)],
                                    indexing="ij"), -1).reshape(-1, 2)
        mu = LinearNDInterpolator(cosmology, mu.reshape(n_cosmo, -1))(grid)
        cov = LinearNDInterpolator(cosmology, cov.reshape(n_cosmo, -1))(grid)
        ok = np.isfinite(mu).all(1) & np.isfinite(cov).all(1)
        self.shape = (ok.sum(), n_bins)
        self.grid = grid[ok]
        mu, cov = mu[ok].reshape(-1, nd), cov[ok].reshape(-1, nd, nd)

        icov = np.linalg.inv(cov)
        self.icov = icov.reshape(len(icov), -1)
        self.icov_mu = np.einsum("gij,gj->gi", icov, mu)
        self.mu2 = np.einsum("gi,gi->g", mu, self.icov_mu)
        self.logdet = np.linalg.slogdet(cov)[1]

    def __call__(self, d, chunk=512):
        chi2, nll, theta = [], [], []
        for x in np.array_split(d, max(1, len(d) // chunk)):
            outer = np.einsum("ni,nj->nij", x, x).reshape(len(x), -1)
            q = outer @ self.icov.T - 2 * x @ self.icov_mu.T + self.mu2
            logl = logsumexp((-0.5 * (q + self.logdet)).reshape(-1, *self.shape) + self.logw, axis=2)
            best = logl.argmax(1)
            rows = np.arange(len(x))
            chi2.append(q.reshape(-1, *self.shape)[rows, best, 0])
            nll.append(-2 * logl[rows, best])
            theta.append(self.grid[best])
        return {"chi2": np.concatenate(chi2), "nll": np.concatenate(nll), "theta": np.concatenate(theta)}
