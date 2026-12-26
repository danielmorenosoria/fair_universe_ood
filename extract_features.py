from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.preprocessing import StandardScaler
from torch.nn.functional import mse_loss
import torch

from nets import DEVICE, ConvAE, MapDataset, ResNetTiles, SimpleCNN, fit, pixel_stats, predict
from wlood import (CACHE, MapStore, PeakCounts, PowerSpectrum, ProxySet, Scattering,
                   build_proxy_sets, cached)

SETS = ["ind_train", "ind_val", "ind_control", "ood_holdout", "ood_noise_s07", "ood_noise_s13",
        "ood_alt_a05", "ood_alt_a10", "ood_alt_a20"]


def over_maps(source, fn, threads=8):
    with ThreadPoolExecutor(threads) as pool:
        return np.array(list(pool.map(lambda i: fn(source.padded(i)), range(len(source)))))


def main(epochs=15):
    store = MapStore()
    build_proxy_sets(store)
    sets = {n: ProxySet(n) for n in SETS}
    mask = store.mask

    summaries = {
        "ps": PowerSpectrum().log,
        "peak_counts": PeakCounts(mask),
        "scattering": Scattering(mask),
    }
    for tag, fn in summaries.items():
        for n, s in sets.items():
            cached(f"{tag}_{n}", lambda: over_maps(s, fn))

    train = sets["ind_train"]
    mean, std = pixel_stats(train)
    perm = np.random.default_rng(0).permutation(len(train))
    split = int(0.8 * len(train))
    i_fit, i_val = perm[:split], perm[split:]
    theta = train.df[["Omega_m", "S8"]].values
    scaler = StandardScaler().fit(theta[i_fit])
    m = torch.from_numpy(mask).to(DEVICE)

    def data(source, idx=None, labels=None):
        return MapDataset(source, mean, std, labels, idx)

    def regression(model, batch):
        x, t = batch
        return mse_loss(model(x.to(DEVICE)), t.to(DEVICE))

    def masked_mse(model, x):
        x = x.to(DEVICE)
        return ((model(x) - x) ** 2 * m).sum((1, 2, 3)) / m.sum()

    cnn = fit(SimpleCNN(), data(train, i_fit, scaler.transform(theta[i_fit])),
              data(train, i_val, scaler.transform(theta[i_val])), regression, CACHE / "cnn_regressor.pt", epochs)
    ae = fit(ConvAE(), data(train, i_fit), data(train, i_val),
             lambda net, x: masked_mse(net, x).mean(), CACHE / "conv_ae.pt", epochs)
    resnet = ResNetTiles(mask).to(DEVICE).eval()

    for n, s in sets.items():
        d = data(s)
        cached(f"cnnpred_{n}", lambda: scaler.inverse_transform(predict(cnn, d)))
        cached(f"aerecon_{n}", lambda: predict(lambda x: masked_mse(ae, x)[:, None], d))
        cached(f"feat_cnn_{n}", lambda: predict(cnn.features, d))
        cached(f"feat_resnet_{n}", lambda: predict(resnet, d))


if __name__ == "__main__":
    main()
