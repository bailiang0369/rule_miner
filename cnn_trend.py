#!/usr/bin/env python3
"""强趋势条件下的 CNN 方向预测：目标胜率 70%+。

和之前所有实验的根本区别：
  1) 输入 = 原始 K 线 OHLC 序列（不是 49 列人工特征）
  2) 训练 = 强趋势样本高权重，震荡样本几乎不参与 loss（focal 加权）
  3) 评估 = 只在「强趋势状态」下的信号看胜率，不强求全体样本准

事件合约口径：
  基础 K = 10m，标签 = 下一根 10m K 涨跌（close[t+1] > close[t]）
  强趋势状态（因果，t 时刻可判定）：过去 K 根 10m K 中至少 M 根同向，
  且累计幅度 > ATR × ratio —— 满足条件的 bar 才算「强势区」，才允许开单。

模型：1D-CNN（3 层卷积 + BN + GAP），输入 32×4（32 根 10m OHLC 归一化），
      输出下一根方向概率。严格时间切分 train/val/test。

env: EPOCHS=30  BATCH=512  SEQ=32  STRONG_K=3  STRONG_M=3  STRONG_ATR=1.0
"""
from __future__ import annotations

import os, sys, time, math
import numpy as np
import polars as pl

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    raise SystemExit("需要 torch（Kaggle 默认有）")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from data_loader import load_1m

T0 = time.time()
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
BAR = 10
SEQ = int(os.environ.get("SEQ", "32"))
EPOCHS = int(os.environ.get("EPOCHS", "30"))
BATCH = int(os.environ.get("BATCH", "512"))
K_STRONG = int(os.environ.get("STRONG_K", "3"))
M_STRONG = int(os.environ.get("STRONG_M", "3"))
ATR_RATIO = float(os.environ.get("STRONG_ATR", "1.0"))
H = 1  # 预测下一根 10m K
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def make_10m(df):
    ms = BAR * 60_000
    return (df.with_columns(b=pl.col("close_time") // ms)
            .group_by("b").agg(
                ct=pl.col("close_time").last(),
                o=pl.col("close").first(),
                h=pl.col("high").max(),
                l=pl.col("low").min(),
                c=pl.col("close").last())
            .sort("b"))


def build_arrays(df):
    c = df["c"].cast(pl.Float64).to_numpy()
    h = df["h"].cast(pl.Float64).to_numpy()
    l = df["l"].cast(pl.Float64).to_numpy()
    o = df["o"].cast(pl.Float64).to_numpy()
    ct = df["ct"].to_numpy()
    n = len(c)

    # 标签：下一根涨跌
    y = np.full(n, -1, dtype=np.int8)
    y[:-1] = (c[1:] > c[:-1]).astype(np.int8)

    # ATR(14)（用 10m bar）
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[c[0], c[:-1]]),
                                       np.abs(l - np.r_[c[0], c[:-1]])))
    atr = pl.Series(tr).rolling_mean(14).to_numpy()

    # 强趋势状态（因果）：过去 K 根全同向 且 累计幅度 > ATR*ratio
    ret = np.r_[0.0, np.diff(c)]
    strong_up = np.zeros(n, dtype=bool)
    strong_dn = np.zeros(n, dtype=bool)
    for i in range(K_STRONG, n):
        seg = ret[i - K_STRONG + 1:i + 1]
        if (seg > 0).all() and seg.sum() > ATR_RATIO * atr[i]:
            strong_up[i] = True
        if (seg < 0).all() and seg.sum() < -ATR_RATIO * atr[i]:
            strong_dn[i] = True
    strong = strong_up | strong_dn
    strong_dir = np.where(strong_up, 1, np.where(strong_dn, 0, -1))
    log(f"强趋势 bar: up={int(strong_up.sum())} dn={int(strong_dn.sum())} "
        f"合计={int(strong.sum())}/{n} = {strong.mean()*100:.1f}%")

    # 序列输入：过去 SEQ 根 OHLC，归一化到「相对首根 close 的百分比」
    X = np.zeros((n, SEQ, 4), dtype=np.float32)
    for i in range(SEQ, n):
        base = c[i - SEQ]
        eps = 1e-8
        X[i, :, 0] = (o[i-SEQ:i] / base - 1) * 1e4
        X[i, :, 1] = (h[i-SEQ:i] / base - 1) * 1e4
        X[i, :, 2] = (l[i-SEQ:i] / base - 1) * 1e4
        X[i, :, 3] = (c[i-SEQ:i] / base - 1) * 1e4
    return X, y, ct, strong, strong_dir


def split_masks(ct):
    import datetime as dt
    sp = {
        "train": ("2024-01-01", "2025-06-30"),
        "val":   ("2025-07-01", "2025-12-31"),
        "test":  ("2026-01-01", "2026-11-30"),
    }
    out = {}
    for k, (s, e) in sp.items():
        lo = int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
        hi = int(dt.datetime.fromisoformat(e).replace(tzinfo=dt.timezone.utc).timestamp()*1000) + 86400000
        out[k] = (ct >= lo) & (ct < hi)
        log(f"  {k}: {int(out[k].sum()):,} bars")
    return out


class CNN(nn.Module):
    def __init__(self, seq, ch=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(),
            nn.Linear(ch, 16), nn.ReLU(), nn.Linear(16, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    log(f"DEVICE={DEVICE} SEQ={SEQ} BAR={BAR}m EPOCHS={EPOCHS}")

    df1 = load_1m(SYMBOL, (2024, 2025, 2026))
    df = make_10m(df1)
    log(f"10m bar {df.height:,}")
    X, y, ct, strong, strong_dir = build_arrays(df)
    masks = split_masks(ct)

    # 有效样本：标签有效 + 序列有效 + 在强趋势中
    valid = (y >= 0)
    Xtr = X[masks["train"] & valid & strong]
    ytr = y[masks["train"] & valid & strong]
    log(f"train 强趋势样本 {len(ytr):,}")

    if len(ytr) < 500:
        raise SystemExit("强趋势样本太少，调小 STRONG_K/STRONG_M/STRONG_ATR")

    # 强趋势样本内部：方向均衡采样（避免全是多）
    up = np.where(ytr == 1)[0]; dn = np.where(ytr == 0)[0]
    log(f"train 强趋势方向: up={len(up)} dn={len(dn)}")
    m = min(len(up), len(dn))
    rng = np.random.default_rng(42)
    idx = np.concatenate([rng.choice(up, m, replace=False), rng.choice(dn, m, replace=False)])
    rng.shuffle(idx)
    Xb, yb = torch.from_numpy(Xtr[idx]).float().permute(0, 2, 1), torch.from_numpy(ytr[idx]).float()
    loader = DataLoader(TensorDataset(Xb, yb), batch_size=BATCH, shuffle=True)

    # val：强趋势样本（做 early stop）
    val_m = masks["val"] & valid & strong
    Xv = torch.from_numpy(X[val_m]).float().permute(0, 2, 1)
    yv = torch.from_numpy(y[val_m]).float()
    log(f"val 强趋势样本 {len(yv):,}")

    model = CNN(SEQ).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    best_val, best_ep = 0.0, 0
    for ep in range(EPOCHS):
        model.train()
        losses = []
        for xb, ybb in loader:
            xb, ybb = xb.to(DEVICE), ybb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), ybb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            pv = torch.cat([model(Xv[i:i+2048].to(DEVICE)).cpu()
                            for i in range(0, len(Xv), 2048)]).sigmoid().numpy()
        wv = float(((pv >= 0.5) == (yv.numpy() > 0.5)).mean()) if len(pv) else 0
        log(f"ep{ep+1:02d} loss={np.mean(losses):.4f} val_strong_win={wv*100:.2f}% (n={len(pv)})")
        if wv > best_val:
            best_val, best_ep = wv, ep + 1
            torch.save(model.state_dict(), os.path.join(ROOT, "cnn_best.pt"))
        if ep + 1 - best_ep >= 8:
            log("early stop")
            break

    # test 评估：分「强趋势」和「全体」
    model.load_state_dict(torch.load(os.path.join(ROOT, "cnn_best.pt")))
    model.eval()
    tm = masks["test"] & valid
    Xt = torch.from_numpy(X[tm]).float().permute(0, 2, 1)
    yt = y[tm]
    st = strong[tm]
    sdir = strong_dir[tm]
    with torch.no_grad():
        pt = torch.cat([model(Xt[i:i+2048].to(DEVICE)).cpu()
                        for i in range(0, len(Xt), 2048)]).sigmoid().numpy()
    pred = (pt >= 0.5).astype(np.int8)
    win = (pred == yt)

    print("\n" + "=" * 78)
    print(f"[TEST] best_ep={best_ep} val_strong={best_val*100:.2f}%")
    print(f"全体: {win.mean()*100:.2f}% ({len(win)} bars)")
    for name, mask in (("强趋势", st), ("非强趋势", ~st)):
        if mask.sum() > 30:
            print(f"{name}: {win[mask].mean()*100:.2f}% ({int(mask.sum())} bars)")

    # 顺势一致：强趋势里，模型预测方向 == 强趋势方向 的胜率
    agree = st & (pred == sdir)
    if agree.sum() > 30:
        print(f"强趋势内顺势单: {win[agree].mean()*100:.2f}% ({int(agree.sum())} bars)")
    # 高置信 top-K（强趋势内按 |p-.5| 排序）
    conf = np.abs(pt - 0.5)
    conf_strong = np.where(st, conf, -1)
    for pct in (0.05, 0.1, 0.2):
        k = max(30, int(st.sum() * pct))
        top = np.argsort(-conf_strong)[:k]
        print(f"强趋势 top{pct*100:.0f}% 置信: {win[top].mean()*100:.2f}% ({k} bars)")
    print("=" * 78)
    log("DONE")


if __name__ == "__main__":
    main()
