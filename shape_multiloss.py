#!/usr/bin/env python3
"""形态特征 + 多 loss + 多模型：真正换框架，不是 LGBM 换皮。

输入：原始 K 线 OHLC 序列（60 根 10m bar），模型自己看形态，不喂人工特征
模型：Transformer Encoder / TCN / InceptionTime（1D CNN 多尺度）
Loss：
  BCE       - 标准交叉熵（对照）
  Focal     - 压低易分样本权重，聚焦难例
  TopK      - 只对 batch 内 |p-.5| 最大的 top-K 样本算 loss（直接优化高置信单）
  Ranking   - pairwise ranking：正样本分数应高于负样本

严格因果：标签 close[t+1]>close[t]，train/val/test 时间切分，val 定阈值 test 固定
目标：TopK/Ranking loss 能否把高置信单胜率推到 65%+

env: SEQ=60 EPOCHS=25 BATCH=256 DMODEL=32
"""
from __future__ import annotations

import os, sys, time
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from data_loader import load_1m

T0 = time.time()
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
BAR = 10
SEQ = int(os.environ.get("SEQ", "60"))
EPOCHS = int(os.environ.get("EPOCHS", "25"))
BATCH = int(os.environ.get("BATCH", "256"))
D = int(os.environ.get("DMODEL", "32"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPLITS = {
    "train": ("2024-01-01", "2025-06-30"),
    "val":   ("2025-07-01", "2025-12-31"),
    "test":  ("2026-01-01", "2026-11-30"),
}
PAYOUT = 0.82
BE = 1 / (1 + PAYOUT)
TPD = 8
BARS_PER_DAY = 144


def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def build_sequences(bars):
    c = bars["c"].cast(pl.Float64).to_numpy()
    h = bars["h"].cast(pl.Float64).to_numpy()
    l = bars["l"].cast(pl.Float64).to_numpy()
    o = bars["o"].cast(pl.Float64).to_numpy()
    ct = bars["ct"].to_numpy()
    n = len(c)
    y = np.full(n, -1, dtype=np.int8)
    y[:-1] = (c[1:] > c[:-1]).astype(np.int8)
    X = np.zeros((n, SEQ, 4), np.float32)
    for i in range(SEQ, n):
        base = c[i-SEQ]
        eps = 1e-8
        X[i, :, 0] = (o[i-SEQ:i]/base - 1)*1e4
        X[i, :, 1] = (h[i-SEQ:i]/base - 1)*1e4
        X[i, :, 2] = (l[i-SEQ:i]/base - 1)*1e4
        X[i, :, 3] = (c[i-SEQ:i]/base - 1)*1e4
    return X, y, ct


class Transformer(nn.Module):
    def __init__(self, seq, d):
        super().__init__()
        self.embed = nn.Linear(4, d)
        enc = nn.TransformerEncoderLayer(d, 4, d*2, 0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, 2)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Linear(d, 1)
    def forward(self, x):
        h = self.enc(self.embed(x))          # (B, S, D)
        h = self.pool(h.transpose(1, 2)).squeeze(-1)  # (B, D)
        return self.head(h).squeeze(-1)


class TCN(nn.Module):
    def __init__(self, seq, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4, d, 5, padding=2), nn.BatchNorm1d(d), nn.ReLU(),
            nn.Conv1d(d, d, 5, padding=2, dilation=2), nn.BatchNorm1d(d), nn.ReLU(),
            nn.Conv1d(d, d, 5, padding=4, dilation=4), nn.BatchNorm1d(d), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(d, 1))
    def forward(self, x):
        return self.net(x.permute(0, 2, 1)).squeeze(-1)


def loss_fn(name, logits, y, alpha=0.25, topk=0.25):
    if name == "BCE":
        return F.binary_cross_entropy_with_logits(logits, y)
    if name == "Focal":
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        pt = torch.where(y == 1, p, 1 - p)
        return ((1 - pt) ** alpha * ce).mean()
    if name == "TopK":
        ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        conf = (logits.detach() - 0.5).abs()
        k = max(1, int(len(conf) * topk))
        idx = torch.topk(conf, k).indices
        return ce[idx].mean()
    if name == "Ranking":
        pos = logits[y == 1]; neg = logits[y == 0]
        if len(pos) == 0 or len(neg) == 0:
            return F.binary_cross_entropy_with_logits(logits, y)
        n = min(len(pos), len(neg))
        return F.softplus(-(pos[:n] - neg[:n])).mean()
    raise ValueError(name)


def train_model(model, loader, loss_name, epochs):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(loss_name, model(xb), yb)
            loss.backward()
            opt.step()


def predict(model, X):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 2048):
            out.append(model(torch.from_numpy(X[i:i+2048]).to(DEVICE)).cpu().numpy())
    return 1 / (1 + np.exp(-np.concatenate(out)))


def eval_fixed(p, thr, y):
    sig = np.abs(p - 0.5) >= thr
    if sig.sum() < 30: return 0, float("nan"), float("nan")
    d = (p[sig] > 0.5).astype(np.int8)
    w = float((d == y[sig]).mean())
    return int(sig.sum()), w, PAYOUT*w-(1-w)


def run():
    log(f"SEQ={SEQ} D={D} EPOCHS={EPOCHS} DEVICE={DEVICE}")
    df = load_1m(SYMBOL, (2024, 2025, 2026))
    ms = BAR*60_000
    bars = (df.with_columns(b=pl.col("close_time")//ms)
            .group_by("b").agg(ct=pl.col("close_time").last(),
                               o=pl.col("close").first(), h=pl.col("high").max(),
                               l=pl.col("low").min(), c=pl.col("close").last(),
                               volume=pl.col("volume").sum(), cnt=pl.len())
            .sort("b").filter(pl.col("cnt") >= BAR*0.8))
    X, y, ct = build_sequences(bars)
    log(f"sequences={len(y):,}")

    import datetime as dt
    masks = {}
    for k, (s, e) in SPLITS.items():
        lo = int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
        hi = int(dt.datetime.fromisoformat(e).replace(tzinfo=dt.timezone.utc).timestamp()*1000)+86400000
        masks[k] = (ct >= lo) & (ct < hi)
    tr, va, te = masks["train"], masks["val"], masks["test"]
    tr_i = np.where(tr & (y >= 0))[0]
    va_i = np.where(va & (y >= 0))[0]
    te_i = np.where(te & (y >= 0))[0]
    loader = DataLoader(TensorDataset(torch.from_numpy(X[tr_i]), torch.from_numpy(y[tr_i].astype(np.float32))),
                        batch_size=BATCH, shuffle=True)

    results = []
    for mname, mcls in (("Transformer", Transformer), ("TCN", TCN)):
        for loss_name in ("BCE", "Focal", "TopK", "Ranking"):
            torch.manual_seed(42)
            model = mcls(SEQ, D).to(DEVICE)
            train_model(model, loader, loss_name, EPOCHS)
            pv = predict(model, X[va_i])
            pt = predict(model, X[te_i])
            thr = float(np.quantile(np.abs(pv-0.5), 1-TPD/BARS_PER_DAY))
            n, w, ev = eval_fixed(pt, thr, y[te_i])
            results.append((mname, loss_name, n, w, ev))
            log(f"{mname}/{loss_name}: test n={n} win={w*100:.2f}% EV={ev:+.4f}")

    print("\n" + "=" * 80)
    print(f"{'模型':<14}{'Loss':<10}{'test_n':>9}{'win':>10}{'EV':>10}")
    print("=" * 80)
    for m, ln, n, w, ev in sorted(results, key=lambda r: -r[3]):
        print(f"{m:<14}{ln:<10}{n:>9}{w*100:>9.2f}%{ev:>+10.4f}")
    print("=" * 80)
    print(f"平衡线 {BE*100:.2f}%")
    log("DONE")


if __name__ == "__main__":
    run()
