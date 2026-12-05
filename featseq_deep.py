#!/usr/bin/env python3
"""真正的空白：49 列 lg_ 特征构成 (T,49) 序列 → TCN/Transformer。

之前深度实验都用原始 K 线 4-8 通道，这个是真正 49 列手工特征的时间序列。
已预见的反驳：订单簿 TCN 曾发现「滚动特征已吸收时序，加窗口无增量」——
但那是 150 列 ob 特征，这次是 49 列 lg_ + 不同 loss/注意力，值得验证。

两种头部：
  A 全样本 BCE（对照）
  B 极端样本加权：只用 |s| 大的 thr 段样本加权（模拟现役 thr 思路）
  C TopK loss：batch 内只优化最极端的样本

env: SEQ=32 EPOCHS=20 D=48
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
BNBT = os.path.dirname(ROOT) + "/bn_bt"
sys.path.insert(0, BNBT)
sys.path.insert(0, ROOT)
from data_loader import load_1m
from morph.kline_long import build as kl_build
from morph import h10_signal as hs

T0 = time.time()
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
BAR = 10
SEQ = int(os.environ.get("SEQ", "32"))
EPOCHS = int(os.environ.get("EPOCHS", "20"))
D = int(os.environ.get("D", "48"))
BATCH = 256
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


def build_featseq():
    """1m → 49列 lg_ 特征(1m) → 聚合成 10m bar（取每 10 根最后一根的特征）→ (T,49) 序列。"""
    df = load_1m(SYMBOL, (2024, 2025, 2026))
    log(f"1m {df.height:,} 行")
    out, feats = kl_build(df.select("close_time", "high", "low", "close", "volume"))
    out = out.select(["close_time"] + feats)
    ms = BAR * 60_000
    # 每 10m 桶取最后一根的 49 列特征值
    exprs = [pl.col(f).last().alias(f) for f in feats]
    bars = (out.with_columns(b=pl.col("close_time") // ms)
            .group_by("b").agg(exprs + [pl.col("close_time").last().alias("ct")])
            .sort("b"))
    X = bars.select(feats).to_numpy().astype(np.float32)
    ct = bars["ct"].to_numpy()
    # 标签用 10m close
    c1m = df["close"].cast(pl.Float64).to_numpy()
    ct1m = df["close_time"].to_numpy()
    c10 = bars  # 已有 ct，但没有 close 列；重新取
    close10 = (df.with_columns(b=pl.col("close_time") // ms)
               .group_by("b").agg(pl.col("close").last().alias("c"), pl.col("close_time").last().alias("ct"))
               .sort("b")["c"].to_numpy())
    y = np.full(len(close10), -1, dtype=np.int8)
    y[:-1] = (close10[1:] > close10[:-1]).astype(np.int8)
    log(f"49列特征序列 {X.shape}, y {y.shape}")
    return X, y, ct


def make_seqs(X, y, ct, SEQ):
    n = len(y)
    Xs = np.zeros((n, SEQ, X.shape[1]), np.float32)
    for i in range(SEQ, n):
        Xs[i] = X[i-SEQ+1:i+1]  # 含当前 bar
    return Xs


class TCN(nn.Module):
    def __init__(self, nf, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(nf, d, 3, padding=1), nn.BatchNorm1d(d), nn.ReLU(),
            nn.Conv1d(d, d, 3, padding=2, dilation=2), nn.BatchNorm1d(d), nn.ReLU(),
            nn.Conv1d(d, d, 3, padding=4, dilation=4), nn.BatchNorm1d(d), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(d, 1))
    def forward(self, x):
        return self.net(x.permute(0, 2, 1)).squeeze(-1)


class Transformer(nn.Module):
    def __init__(self, nf, d):
        super().__init__()
        self.embed = nn.Linear(nf, d)
        enc = nn.TransformerEncoderLayer(d, 4, d*2, 0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, 2)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Linear(d, 1)
    def forward(self, x):
        h = self.enc(self.embed(x))
        h = self.pool(h.transpose(1, 2)).squeeze(-1)
        return self.head(h).squeeze(-1)


def train(model, X, y, Xv, yv, loss_name, epochs):
    # 标准化
    mu = X.reshape(-1, X.shape[-1]).mean(0)
    sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    Xn = np.clip((X - mu) / sd, -5, 5)
    Xvn = np.clip((Xv - mu) / sd, -5, 5)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xn), torch.from_numpy(y.astype(np.float32))),
                        batch_size=BATCH, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best = -1; best_state = None; best_ep = 0
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            ce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
            if loss_name == "BCE":
                loss = ce.mean()
            elif loss_name == "TopK":
                conf = (logits.detach() - 0.5).abs()
                k = max(1, int(len(conf) * 0.2))
                loss = ce[torch.topk(conf, k).indices].mean()
            opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.cat([model(torch.from_numpy(Xvn[i:i+2048]).to(DEVICE)).cpu()
                           for i in range(0, len(Xvn), 2048)]).numpy()
        w = float((((p > 0) == (yv > 0.5))).mean())
        if w > best:
            best = w; best_ep = ep + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep + 1 - best_ep >= 8: break
    model.load_state_dict(best_state)
    return model, mu, sd


def predict(model, X, mu, sd):
    Xn = np.clip((X - mu) / sd, -5, 5)
    model.eval()
    with torch.no_grad():
        p = torch.cat([model(torch.from_numpy(Xn[i:i+2048]).to(DEVICE)).cpu()
                       for i in range(0, len(Xn), 2048)]).numpy()
    return 1 / (1 + np.exp(-p))


def eval_thr(p, thr, y):
    sig = np.abs(p - 0.5) >= thr
    if sig.sum() < 30: return 0, float("nan"), float("nan")
    d = (p[sig] > 0.5).astype(np.int8)
    w = float((d == y[sig]).mean())
    return int(sig.sum()), w, PAYOUT*w-(1-w)


def run():
    log(f"SEQ={SEQ} D={D} EPOCHS={EPOCHS} DEVICE={DEVICE}")
    X, y, ct = build_featseq()
    Xs = make_seqs(X, y, ct, SEQ)
    import datetime as dt
    masks = {}
    for k, (s, e) in SPLITS.items():
        lo = int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
        hi = int(dt.datetime.fromisoformat(e).replace(tzinfo=dt.timezone.utc).timestamp()*1000)+86400000
        masks[k] = (ct >= lo) & (ct < hi)
    tr, va, te = masks["train"], masks["val"], masks["test"]
    tr_i = np.where(tr & (y >= 0) & np.isfinite(Xs[:, 0, 0]))[0]
    va_i = np.where(va & (y >= 0) & np.isfinite(Xs[:, 0, 0]))[0]
    te_i = np.where(te & (y >= 0) & np.isfinite(Xs[:, 0, 0]))[0]
    log(f"tr={len(tr_i)} va={len(va_i)} te={len(te_i)}")

    results = []
    for mname, mcls in (("TCN", TCN), ("Transformer", Transformer)):
        for loss_name in ("BCE", "TopK"):
            torch.manual_seed(42)
            model = mcls(X.shape[1], D).to(DEVICE)
            model, mu, sd = train(model, Xs[tr_i], y[tr_i], Xs[va_i], y[va_i], loss_name, EPOCHS)
            pv = predict(model, Xs[va_i], mu, sd)
            pt = predict(model, Xs[te_i], mu, sd)
            thr = float(np.quantile(np.abs(pv-0.5), 1-TPD/BARS_PER_DAY))
            n, w, ev = eval_thr(pt, thr, y[te_i])
            results.append((mname, loss_name, n, w, ev))
            log(f"{mname}/{loss_name}: test n={n} win={w*100:.2f}% EV={ev:+.4f}")

    print("\n" + "=" * 75)
    print(f"{'模型':<14}{'Loss':<9}{'test_n':>9}{'win':>10}{'EV':>10}")
    print("=" * 75)
    for m, ln, n, w, ev in sorted(results, key=lambda r: -r[3]):
        print(f"{m:<14}{ln:<9}{n:>9}{w*100:>9.2f}%{ev:>+10.4f}")
    print("=" * 75)
    print(f"平衡线 {BE*100:.2f}% | 现役 LGBM 基线 63.32%")
    log("DONE")


if __name__ == "__main__":
    run()
