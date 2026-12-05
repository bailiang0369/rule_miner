#!/usr/bin/env python3
"""LGBM(49列截面) + CNN(原始K线形态) 融合 —— 利用两者 corr~0.2 的互补性。

之前 kline_dl 实验：LGBM AUC 0.6125、CNN static 0.5458、corr=0.198，
但等权融合反被拉低到 0.5625（因为 CNN 太弱）。这次用：
  - LGBM 用现役 49 列（截面）
  - CNN 用原始 60 根 K 线形态（序列）
  - 融合权重 w 在 val 上扫（0/0.1/0.2/0.3/0.5），test 只验 val 选出的
  - 评估：val 定阈值 + test 固定，top 8 单/天 胜率

env: EPOCHS=15
"""
from __future__ import annotations

import os, sys, time
import numpy as np
import polars as pl
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from data_loader import load_1m
from featseq_deep import kl_build   # 复用内联的 49 列特征

T0 = time.time()
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
BAR = 10
SEQ = 60
EPOCHS = 15
D = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [42, 43, 44, 45, 46]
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


class ShapeCNN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4, d, 5, padding=2), nn.BatchNorm1d(d), nn.ReLU(),
            nn.Conv1d(d, d, 5, padding=2, dilation=2), nn.BatchNorm1d(d), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(d, 1))
    def forward(self, x):
        return self.net(x.permute(0, 2, 1)).squeeze(-1)


def eval_thr(p, thr, y):
    sig = np.abs(p - 0.5) >= thr
    if sig.sum() < 20: return 0, float("nan"), float("nan")
    d = (p[sig] > 0.5).astype(np.int8)
    w = float((d == y[sig]).mean())
    return int(sig.sum()), w, PAYOUT*w-(1-w)


def run():
    log(f"DEVICE={DEVICE} SEQ={SEQ}")
    df = load_1m(SYMBOL, (2024, 2025, 2026), full=True)
    out, feats = kl_build(df)
    ms = BAR*60_000
    agg = [pl.col(f).last().alias(f) for f in feats]
    bars_feat = (out.with_columns(b=pl.col("close_time")//ms)
                 .group_by("b").agg(agg + [pl.col("close_time").last().alias("ct")]).sort("b"))
    bars_raw = (df.with_columns(b=pl.col("close_time")//ms)
                .group_by("b").agg(pl.col("close").last().alias("c"),
                                   pl.col("high").max().alias("h"), pl.col("low").min().alias("l"),
                                   pl.col("close").first().alias("o"),
                                   pl.col("close_time").last().alias("ct")).sort("b"))
    ct = bars_raw["ct"].to_numpy()
    c = bars_raw["c"].cast(pl.Float64).to_numpy()
    o = bars_raw["o"].cast(pl.Float64).to_numpy()
    h = bars_raw["h"].cast(pl.Float64).to_numpy()
    l = bars_raw["l"].cast(pl.Float64).to_numpy()
    Xlgb = np.nan_to_num(bars_feat.select(feats).to_numpy().astype(np.float32), nan=0, posinf=0, neginf=0)
    n = len(c)
    y = np.full(n, -1, dtype=np.int8)
    y[:-1] = (c[1:] > c[:-1]).astype(np.int8)

    # CNN 形态序列
    Xcnn = np.zeros((n, SEQ, 4), np.float32)
    for i in range(SEQ, n):
        base = c[i-SEQ]
        Xcnn[i,:,0] = (o[i-SEQ:i]/base-1)*1e4
        Xcnn[i,:,1] = (h[i-SEQ:i]/base-1)*1e4
        Xcnn[i,:,2] = (l[i-SEQ:i]/base-1)*1e4
        Xcnn[i,:,3] = (c[i-SEQ:i]/base-1)*1e4
    Xcnn = np.nan_to_num(Xcnn, nan=0, posinf=0, neginf=0)
    log(f"LGBM {Xlgb.shape} CNN {Xcnn.shape}")

    import datetime as dt
    masks = {}
    for k,(s,e) in SPLITS.items():
        lo = int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
        hi = int(dt.datetime.fromisoformat(e).replace(tzinfo=dt.timezone.utc).timestamp()*1000)+86400000
        masks[k] = (ct>=lo)&(ct<hi)
    tr, va, te = masks["train"], masks["val"], masks["test"]
    tri = np.where(tr & (y>=0))[0]; vai = np.where(va & (y>=0))[0]; tei = np.where(te & (y>=0))[0]

    # ---- LGBM 5 seed ----
    pl_lgb = {}
    for nm, ii in (("va", vai), ("te", tei)):
        p = np.zeros(len(ii))
        for seed in SEEDS:
            m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=31,
                                   min_child_samples=100, subsample=0.8, colsample_bytree=0.8,
                                   random_state=seed, n_jobs=-1, verbosity=-1)
            m.fit(Xlgb[tri], y[tri])
            p += m.predict_proba(Xlgb[ii])[:,1]/len(SEEDS)
        pl_lgb[nm] = p
    log(f"LGBM done. val AUC={roc_auc_score(y[vai],pl_lgb['va']):.4f}")

    # ---- CNN ----
    torch.manual_seed(42)
    model = ShapeCNN(D).to(DEVICE)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xcnn[tri]), torch.from_numpy(y[tri].astype(np.float32))),
                        batch_size=256, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    for ep in range(EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            loss.backward(); opt.step()
    def cpred(ii):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(torch.from_numpy(Xcnn[ii][j:j+2048]).to(DEVICE)).cpu()
                              for j in range(0,len(ii),2048)]).sigmoid().numpy()
    pc_va, pc_te = cpred(vai), cpred(tei)
    log(f"CNN done. val AUC={roc_auc_score(y[vai],pc_va):.4f} corr(LGB,CNN)={np.corrcoef(pl_lgb['va'],pc_va)[0,1]:.3f}")

    # ---- 融合：val 扫权重 ----
    print("\n" + "=" * 78)
    print(f"{'w_cnn':>7}{'val_auc':>10}{'test_n':>9}{'win':>10}{'EV':>10}")
    print("=" * 78)
    results = []
    for wc in (0, 0.1, 0.2, 0.3, 0.5, 1.0):
        pv = (1-wc)*pl_lgb["va"] + wc*pc_va
        pt = (1-wc)*pl_lgb["te"] + wc*pc_te
        auc = roc_auc_score(y[vai], pv)
        thr = float(np.quantile(np.abs(pv-0.5), 1-TPD/BARS_PER_DAY))
        n, w, ev = eval_thr(pt, thr, y[tei])
        results.append((wc, auc, n, w, ev))
        print(f"{wc:>7.1f}{auc:>10.4f}{n:>9}{w*100:>9.2f}%{ev:>+10.4f}")
    print("=" * 78)
    best = max([r for r in results if r[1]>0], key=lambda r: r[1])
    print(f"VAL 选 w_cnn={best[0]} (val AUC={best[1]:.4f}) → test win={best[3]*100:.2f}% EV={best[4]:+.4f}")
    # 分月稳定性（w=0.2 和 w=0）
    for wc in (0, 0.2):
        pt = (1-wc)*pl_lgb["te"] + wc*pc_te
        thr = float(np.quantile(np.abs((1-wc)*pl_lgb["va"]+wc*pc_va-0.5), 1-TPD/BARS_PER_DAY))
        sig = np.abs(pt-0.5) >= thr
        d = (pt[sig]>0.5).astype(np.int8)
        ysig = y[tei][sig]
        months = pl.Series(ct[tei][sig]).cast(pl.Datetime("ms")).dt.strftime("%Y-%m").to_numpy()
        print(f"\n--- w_cnn={wc} 分月 ---")
        for m in np.unique(months):
            mk = months == m
            if mk.sum() >= 10:
                print(f"  {m}: n={mk.sum():3d} win={float((d[mk]==ysig[mk]).mean())*100:.1f}%")
    print(f"\n平衡线 {BE*100:.2f}%")
    log("DONE")


if __name__ == "__main__":
    run()
