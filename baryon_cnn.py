import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from wlood import PIX_ARCMIN, load_mask

SLABS = Path("tng_slabs")
SEED = 20260923
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

config = json.loads((SLABS / "config.json").read_text())
N_STACK, N_AXIS, NORM = config["N_STACK"], config["SLABS_PER_AXIS"], config["NORM"]
KAPPA = config["geometry"]["w_slab"] * config["SCALE"]
TRAIN, TEST = np.arange(2 * N_AXIS), np.arange(2 * N_AXIS, 3 * N_AXIS)


def overdensity(name):
    mass = np.load(SLABS / f"{name}_slabs.npz")["acc"]
    return (mass / mass.mean() - 1).reshape(-1, *mass.shape[-2:])


class SlabPower:
    def __init__(self, n, n_bins=31):
        self.k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None])
        edges = np.r_[0, np.geomspace(1 / n, self.k.max() * 1.0001, n_bins)]
        self.idx = np.digitize(self.k, edges).ravel() - 1
        self.n_bins = n_bins
        self.count = np.maximum(np.bincount(self.idx, minlength=n_bins), 1)
        self.centers = (edges[1:] + edges[:-1]) / 2

    def __call__(self, fields):
        return np.mean([np.bincount(self.idx, (np.abs(np.fft.rfft2(f)) ** 2).ravel(), self.n_bins)[:self.n_bins]
                        for f in fields], 0) / self.count


def match_power(dark, hydro):
    ps = SlabPower(dark.shape[-1])
    p_hydro, p_dark = ps(hydro), ps(dark)
    ok = p_dark > 0
    transfer = np.interp(ps.k, ps.centers[ok], np.sqrt(p_hydro[ok] / p_dark[ok]))
    transfer[0, 0] = 1
    matched = np.array([np.fft.irfft2(np.fft.rfft2(f) * transfer, s=f.shape) for f in dark])
    return matched, ps


class Windows:
    def __init__(self, mask, stride=88, min_observed=0.3):
        self.size = n = min(mask.shape)
        last = mask.shape[0] - n
        starts = np.unique(np.r_[np.arange(0, last + 1, stride), last])
        self.starts = [s for s in starts if mask[s:s + n].mean() >= min_observed]
        self.masks = self.cut(mask).astype(float)
        self.weight = self.masks.mean((1, 2))

    def cut(self, x):
        return np.stack([x[s:s + self.size] for s in self.starts])


windows = Windows(load_mask())


def sigma_noise(ng):
    return 0.4 / np.sqrt(2 * ng * PIX_ARCMIN**2) if ng else 0.0


def kappa_pair(rng, pool, matched, hydro):
    n = hydro.shape[-1]
    pair = np.zeros((2, n, n))
    for i in rng.choice(pool, N_STACK, replace=False):
        shift, turn, flip = rng.integers(0, n, 2), rng.integers(0, 4), rng.integers(0, 2)
        for out, f in zip(pair, (matched, hydro)):
            a = np.rot90(np.roll(f[i], shift, (0, 1)), turn)
            out += a[::-1] if flip else a
    return pair * KAPPA


def batch(rng, pool, n, ng, fields):
    X, size, sigma = [], windows.size, sigma_noise(ng)
    for _ in range(n):
        pair = kappa_pair(rng, pool, *fields)
        x, y = rng.integers(0, pair.shape[-1] - size + 1, 2)
        mask = windows.masks[rng.integers(len(windows.masks))]
        for k in pair:
            k = k[x:x + size, y:y + size]
            X.append((k + rng.normal(0, sigma, k.shape) if sigma else k) * mask)
    X = torch.tensor(np.array(X, np.float32)[:, None] / NORM, device=DEVICE)
    return X, torch.tensor([0.0, 1.0] * n, device=DEVICE)


def network():
    layers = []
    for i, o, k in [(1, 16, 5), (16, 32, 3), (32, 64, 3), (64, 64, 3)]:
        layers += [nn.Conv2d(i, o, k, 2, k // 2), nn.BatchNorm2d(o), nn.ReLU()]
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1)).to(DEVICE)


def train(net, fields, ng, steps, n=16, lr=3e-4):
    rng = np.random.default_rng(SEED + 100 + ng)
    opt = torch.optim.Adam(net.parameters(), lr)
    loss = nn.BCEWithLogitsLoss()
    net.train()
    for _ in range(steps):
        X, y = batch(rng, TRAIN, n, ng, fields)
        opt.zero_grad()
        loss(net(X).squeeze(1), y).backward()
        opt.step()


def load_or_train(path, fields):
    net = network()
    if not path.exists():
        net.load_state_dict(torch.load(SLABS / "cnn_curriculum_ng30.pt", map_location=DEVICE))
        for ng, steps in [(300, 600), (100, 600), (30, 1500)]:
            train(net, fields, ng, steps)
        torch.save(net.state_dict(), path)
    net.load_state_dict(torch.load(path, map_location=DEVICE))
    return net.eval()


@torch.no_grad()
def separation(net, fields, ng, n=600):
    rng = np.random.default_rng(SEED + 901)
    s, y = zip(*[(net(X).squeeze(1).cpu(), y.cpu()) for X, y in (batch(rng, TEST, 50, ng, fields) for _ in range(n // 50))])
    auc = roc_auc_score(torch.cat(y), torch.cat(s))
    return {"auc": auc, "d": np.sqrt(2) * norm.ppf(np.clip(auc, 0.5, 1 - 1e-4))}


@torch.no_grad()
def map_score(net, x):
    X = torch.tensor(windows.cut(x)[:, None].astype(np.float32) / NORM, device=DEVICE)
    return np.average(net(X).squeeze(1).cpu().numpy(), weights=windows.weight)
