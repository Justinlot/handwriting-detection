"""Find likely mislabelled characters with cross-validated CNN predictions (confident learning).

Every image gets a prediction from a model that never saw it during training
(k-fold). Images where the model confidently disagrees with the OCR label are
candidates for relabelling / rejection. Nothing is moved; results go to
extracted-data/audit.csv (file, label, pred, p_label, p_pred, top2, p_top2).

Usage:  .venv/bin/python scripts/audit_labels.py [--data extracted-data] [--folds 5] [--epochs 6]
"""
import argparse
import csv
import string
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = list(string.ascii_uppercase + string.digits)
IDX = {c: i for i, c in enumerate(CLASSES)}


def to_mnist(img):
    """Black-on-white crop of any size -> 28x28 float, white-on-black, aspect kept, 20px box."""
    inv = 255 - img
    ys, xs = np.nonzero(inv > 30)
    if len(xs):
        inv = inv[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = inv.shape
    s = 20.0 / max(h, w)
    inv = cv2.resize(inv, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), np.uint8)
    y, x = (28 - inv.shape[0]) // 2, (28 - inv.shape[1]) // 2
    out[y:y + inv.shape[0], x:x + inv.shape[1]] = inv
    return out


class Net(nn.Module):
    def __init__(self, n=len(CLASSES)):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.c3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm2d(32), nn.BatchNorm2d(64), nn.BatchNorm2d(128)
        self.fc1 = nn.Linear(128 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, n)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.bn1(self.c1(x)))
        x = F.max_pool2d(F.relu(self.bn2(self.c2(x))), 2)
        x = F.max_pool2d(F.relu(self.bn3(self.c3(x))), 2)
        return self.fc2(self.drop(F.relu(self.fc1(x.flatten(1)))))


def augment(x):
    """Small random affine jitter (rotation/scale/shift) on a batch."""
    n = x.shape[0]
    ang = (torch.rand(n) - 0.5) * 0.3
    sc = 1 + (torch.rand(n) - 0.5) * 0.2
    tx, ty = (torch.rand(n) - 0.5) * 0.15, (torch.rand(n) - 0.5) * 0.15
    th = torch.stack([torch.stack([sc * torch.cos(ang), -sc * torch.sin(ang), tx], 1),
                      torch.stack([sc * torch.sin(ang), sc * torch.cos(ang), ty], 1)], 1)
    grid = F.affine_grid(th, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


def train_predict(Xtr, ytr, Xte, epochs, seed):
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    steps = epochs * (len(Xtr) // 256 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    # inverse-sqrt class weighting so rare classes (9, Q, J) are not ignored
    cnt = torch.bincount(ytr, minlength=len(CLASSES)).float().clamp(min=1)
    w = (cnt.max() / cnt).sqrt()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 256):
            b = perm[i:i + 256]
            loss = F.cross_entropy(net(augment(Xtr[b])), ytr[b], weight=w, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([F.softmax(net(Xte[i:i + 2048]), 1) for i in range(0, len(Xte), 2048)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="extracted-data")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=6)
    a = ap.parse_args()
    root = Path(a.data)
    with open(root / "manifest.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["label"] in IDX]
    t = time.time()
    X = np.stack([to_mnist(cv2.imread(str(root / r["file"]), cv2.IMREAD_GRAYSCALE)) for r in rows])
    y = np.array([IDX[r["label"]] for r in rows])
    print(f"loaded {len(X)} images in {time.time() - t:.0f}s", flush=True)
    np.savez_compressed(root / "mnist28.npz", X=X, y=y, files=np.array([r["file"] for r in rows]))

    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1) / 255.0
    yt = torch.tensor(y)
    rng = np.random.default_rng(0)
    fold = rng.integers(0, a.folds, len(X))
    probs = torch.zeros(len(X), len(CLASSES))
    for k in range(a.folds):
        t = time.time()
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        probs[te] = train_predict(Xt[tr], yt[tr], Xt[te], a.epochs, k)
        acc = (probs[te].argmax(1) == yt[te]).float().mean().item()
        print(f"fold {k}: agreement with OCR label {acc:.3f} ({time.time() - t:.0f}s)", flush=True)

    p = probs.numpy()
    top = np.argsort(-p, 1)
    with open(root / "audit.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["file", "label", "pred", "p_label", "p_pred", "top2", "p_top2"])
        for i, r in enumerate(rows):
            wr.writerow([r["file"], r["label"], CLASSES[top[i, 0]], f"{p[i, y[i]]:.4f}",
                         f"{p[i, top[i, 0]]:.4f}", CLASSES[top[i, 1]], f"{p[i, top[i, 1]]:.4f}"])
    print(f"overall agreement {(top[:, 0] == y).mean():.3f}; wrote {root / 'audit.csv'}")


if __name__ == "__main__":
    main()
