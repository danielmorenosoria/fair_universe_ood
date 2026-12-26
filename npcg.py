import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from wlood import PeakCounts, PowerSpectrum, noise_estimate

SEED = 20260921
NUISANCE = [2, 3, 4]
SIGMA_HAT = 23


class Summary:
    def __init__(self, mask):
        self.mask = mask
        self.ps = PowerSpectrum(mask.shape)
        self.peaks = PeakCounts(mask)

    def __call__(self, x):
        px = x[self.mask]
        sd = px.std()
        z = (px - px.mean()) / sd
        return np.r_[self.ps.log(x), np.log1p(self.peaks(x)), noise_estimate(x, self.mask, self.ps),
                     np.log(sd), (z**3).mean(), (z**4).mean() - 3]


def noisy_summaries(store, pairs, summary):
    return np.array([summary(store.noisy_map(c, s, np.random.default_rng(SEED + int(c) * 4096 + int(s))))
                     for c, s in pairs])


def mahalanobis(x, mu, icov):
    return np.sqrt(np.einsum("ni,ij,nj->n", x - mu, icov, x - mu))


def nuisance_radius(labels):
    nu = labels[:, NUISANCE]
    z = (nu - nu.mean(0)) / nu.std(0)
    return mahalanobis(z, 0, np.linalg.inv(np.cov(z.T)))


def make_splits(label, n_real=40, tail=0.05, val=0.25):
    pairs = np.stack(np.meshgrid(np.arange(len(label)), np.arange(n_real), indexing="ij"), -1).reshape(-1, 2)
    lab = label[pairs[:, 0], pairs[:, 1]]
    r = nuisance_radius(lab)
    k = round(tail * len(pairs))
    is_tail = np.zeros(len(pairs), bool)
    is_tail[np.argsort(r)[-k:]] = True
    reals = np.random.default_rng(SEED).permutation(n_real)
    is_val = np.isin(pairs[:, 1], reals[:round(val * n_real)])
    order = np.argsort(lab[:, 4])
    m = k // 3 + 1
    dz = np.unique(np.r_[order[:m], order[-m:]])
    return {"train": pairs[~is_tail & ~is_val], "val": pairs[~is_tail & is_val],
            "tail": pairs[is_tail], "tail_dz": pairs[dz]}, r


def robust_z(x, ref):
    c = np.median(ref)
    return (x - c) / (1.4826 * np.median(np.abs(ref - c)))


class MultiRegressor:
    def __init__(self, make, X, Y):
        self.models = [make(j).fit(X, y) for j, y in enumerate(Y.T)]

    def __call__(self, X):
        return np.column_stack([m.predict(X) for m in self.models])


class ConditionalGaussian:
    def __init__(self, S, theta, ridge=1e-3):
        phi = self.basis(theta)
        self.A = np.linalg.lstsq(phi, S, rcond=None)[0]
        cov = np.cov((S - phi @ self.A).T) + ridge * np.eye(S.shape[1])
        self.icov = np.linalg.inv(cov)
        self.const = -0.5 * (S.shape[1] * np.log(2 * np.pi) + np.linalg.slogdet(cov)[1])

    @staticmethod
    def basis(t):
        i, j = np.triu_indices(t.shape[1])
        return np.column_stack([np.ones(len(t)), t, t[:, i] * t[:, j]])

    def log_prob(self, S, theta):
        r = S - self.basis(theta) @ self.A
        return self.const - 0.5 * np.einsum("ni,ij,nj->n", r, self.icov, r)


class ConditionalNull:
    def __init__(self, ell, theta):
        kw = dict(max_iter=120, max_depth=3, min_samples_leaf=40, l2_regularization=1.0)
        self.mu = HistGradientBoostingRegressor(random_state=SEED, **kw).fit(theta, ell)
        r2 = (ell - self.mu.predict(theta)) ** 2
        self.logvar = HistGradientBoostingRegressor(random_state=SEED + 1, **kw).fit(theta, np.log(r2 + 1e-12))

    def z(self, ell, theta):
        return (ell - self.mu.predict(theta)) / np.exp(0.5 * self.logvar.predict(theta))


class NPCG:
    def __init__(self, S_train, theta_train, S_val):
        self.mean, self.std = S_train.mean(0), S_train.std(0) + 1e-9
        X, V = self.scale(S_train), self.scale(S_val)
        self.gbm = MultiRegressor(lambda j: HistGradientBoostingRegressor(max_iter=300, random_state=SEED + j), X, theta_train)
        self.ridge = MultiRegressor(lambda j: Ridge(alpha=1.0), X, theta_train)
        self.density = ConditionalGaussian(X, theta_train)

        prior = self.ridge(X)[:, NUISANCE]
        self.center = np.median(prior, 0)
        self.icov = np.linalg.inv(np.cov(prior.T))

        order = np.random.default_rng(SEED).permutation(len(V))
        i_fit, self.i_cal = np.split(order, [len(V) // 2])
        theta = self.gbm(V)
        ell = self.density.log_prob(V, theta)
        self.null = ConditionalNull(ell[i_fit], theta[i_fit])
        self.ref = self.channels(S_val[self.i_cal])

    def scale(self, S):
        return (S - self.mean) / self.std

    def channels(self, S):
        X = self.scale(S)
        theta = self.gbm(X)
        misfit = np.abs(self.null.z(self.density.log_prob(X, theta), theta))
        return misfit, mahalanobis(self.ridge(X)[:, NUISANCE], self.center, self.icov)

    def __call__(self, S):
        a, b = (robust_z(x, r) for x, r in zip(self.channels(S), self.ref))
        return {"misfit": a, "prior radius": b, "NPCG": np.maximum(a, b)}


def excess(test, ref, n=100):
    alpha = np.logspace(-3, np.log10(0.05), n)
    exceed = (test[:, None] > np.quantile(ref, 1 - alpha)).mean(0)
    var = np.maximum(exceed * (1 - exceed), alpha * (1 - alpha)) / len(test) + alpha * (1 - alpha) / len(ref)
    return {"alpha": alpha, "excess": exceed - alpha, "err": np.sqrt(var),
            "mean": (exceed - alpha).mean(), "mean_err": np.sqrt(var.mean())}


def excess_row(test, cal):
    half = len(cal) // 2
    r, c = excess(test, cal[:half]), excess(cal[half:], cal[:half])
    return {"excess": r["mean"], "err": r["mean_err"], "control": c["mean"], "control err": c["mean_err"]}, r
