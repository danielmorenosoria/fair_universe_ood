import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from wlood import MAP_SHAPE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MapDataset(Dataset):
    def __init__(self, source, mean, std, labels=None, indices=None):
        self.X, self.mask = source.X, source.mask
        self.mean, self.std = mean, std
        self.labels = None if labels is None else np.asarray(labels, np.float32)
        self.indices = np.arange(len(source)) if indices is None else indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x = np.zeros(self.mask.shape, np.float32)
        x[self.mask] = self.X[self.indices[i]]
        x = torch.from_numpy((x - self.mean) / self.std)[None]
        return x if self.labels is None else (x, torch.from_numpy(self.labels[i]))


def pixel_stats(source, n=256, seed=0):
    X = source.X
    idx = np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False)
    v = np.asarray(X[np.sort(idx)], np.float64)
    size = len(idx) * source.mask.size
    mean = v.sum() / size
    return float(mean), float(np.sqrt((v**2).sum() / size - mean**2))


class SimpleCNN(nn.Module):
    def __init__(self, n_out=2):
        super().__init__()

        def block(i, o, k, s):
            return [nn.Conv2d(i, o, k, stride=s, padding=k // 2), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]

        self.conv = nn.Sequential(*block(1, 16, 5, 2), *block(16, 32, 3, 1),
                                  *block(32, 64, 3, 1), *block(64, 128, 3, 1))
        with torch.no_grad():
            n = self.conv(torch.zeros(1, 1, *MAP_SHAPE)).numel()
        self.trunk = nn.Sequential(nn.Flatten(), nn.Linear(n, 512), nn.ReLU(), nn.Dropout(0.2),
                                   nn.Linear(512, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(128, n_out))

    def features(self, x):
        return self.trunk(self.conv(x))

    def forward(self, x):
        return self.head(self.features(x))


class ConvAE(nn.Module):
    def __init__(self, latent=8):
        super().__init__()
        ch = [1, 16, 32, 64, 128, 128]
        self.encoder = nn.Sequential(*[l for i, o in zip(ch[:-1], ch[1:]) for l in
                                       (nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())])
        with torch.no_grad():
            self.zshape = self.encoder(torch.zeros(1, 1, *MAP_SHAPE)).shape[1:]
        n = int(np.prod(self.zshape))
        self.down, self.up = nn.Linear(n, latent), nn.Linear(latent, n)
        ch = ch[:0:-1]
        self.decoder = nn.Sequential(*[l for i, o in zip(ch[:-1], ch[1:]) for l in
                                       (nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())],
                                     nn.ConvTranspose2d(16, 1, 4, 2, 1))

    def forward(self, x):
        z = self.down(self.encoder(x).flatten(1))
        y = self.decoder(self.up(z).view(-1, *self.zshape))
        return F.interpolate(y, size=MAP_SHAPE, mode="bilinear", align_corners=False)


class ResNetTiles(nn.Module):
    def __init__(self, mask, tile=176, n_tiles=8):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(net.children())[:-1])
        self.tile, self.n_tiles = tile, n_tiles
        self.register_buffer("mask", torch.from_numpy(mask))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        b, m, t = len(x), self.mask, self.tile
        mu = (x * m).sum((1, 2, 3), keepdim=True) / m.sum()
        var = ((x - mu) ** 2 * m).sum((1, 2, 3), keepdim=True) / m.sum()
        x = (x - mu) / torch.sqrt(var + 1e-12) * m
        x = x[:, :, :t * self.n_tiles].reshape(b * self.n_tiles, 1, t, t).repeat(1, 3, 1, 1)
        x = (torch.tanh(x / 3) * 0.5 + 0.5 - self.mean) / self.std
        return self.backbone(x).flatten(1).view(b, self.n_tiles, -1).mean(1)


def fit(model, train, val, loss_fn, path, epochs=15, batch=32, lr=2e-4):
    model = model.to(DEVICE)
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        return model.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.5)
    best = np.inf
    for _ in range(epochs):
        model.train()
        for b in DataLoader(train, batch, shuffle=True):
            opt.zero_grad(set_to_none=True)
            loss_fn(model, b).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = np.mean([loss_fn(model, b).item() for b in DataLoader(val, batch)])
        sched.step(v)
        if v < best:
            best = v
            torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model.eval()


@torch.no_grad()
def predict(fn, data, batch=16):
    return np.concatenate([fn(x.to(DEVICE)).float().cpu().numpy() for x in DataLoader(data, batch)])
