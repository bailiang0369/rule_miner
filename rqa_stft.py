#!/usr/bin/env python3
"""RQA（递推量化分析）+ STFT 时频特征 → XGBoost/LGBM，移植到 10m 事件合约。

从收益率序列本身提取非线性动力学结构（不依赖订单流/资金费/跨所）。
RQA 特征: RR/DET/LAM/Lmax/TT/ENTR_diag/ENTR_vert
STFT 特征: 各频段能量占比、主频、谱熵、谱质心

严格因果评估:
  标签 close[t+1] > close[t]（10m bar 下一根 = h10 事件合约）
  val 定阈值 + test 固定阈值逐 bar 开单
  对照: 仅 RQA / RQA+STFT / 现役 30 列 DSL 特征

env: BAR=10 LOOKBACK=48 M=8 TAU=1 EPS_Q=0.1
"""
from __future__ import annotations

import os, sys, time
import numpy as np
import polars as pl
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from data_loader import load_1m
from rule_dsl import compute_features

T0 = time.time()
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
BAR = int(os.environ.get("BAR", "10"))
LOOKBACK = int(os.environ.get("LOOKBACK", "48"))  # 48 根 10m = 8 小时
M = int(os.environ.get("M", "8"))
TAU = int(os.environ.get("TAU", "1"))
EPS_Q = float(os.environ.get("EPS_Q", "0.10"))
SEEDS = [42, 43, 44]
TPD = 8
BARS_PER_DAY = 144
SPLITS = {
    "train": ("2024-01-01", "2025-06-30"),
    "val":   ("2025-07-01", "2025-12-31"),
    "test":  ("2026-01-01", "2026-11-30"),
}
PAYOUT = 0.82


def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def embed(series, m, tau):
    x = np.asarray(series, float)
    n = len(x); L = n - (m - 1) * tau
    if L <= 2: return None
    idx = np.arange(L)[:, None] + np.arange(m)[None, :] * tau
    return x[idx]


def rle_lengths(mask):
    out = []; run = 0
    for v in mask:
        if v: run += 1
        elif run: out.append(run); run = 0
    if run: out.append(run)
    return out


def entropy(lens):
    lens = np.asarray(lens, int)
    if len(lens) == 0: return 0.0
    _, c = np.unique(lens, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def rqa_one(series, m=M, tau=TAU, eps_q=EPS_Q):
    emb = embed(series, m, tau)
    if emb is None:
        return np.zeros(8)
    d = np.sqrt(((emb[:, None, :] - emb[None, :, :]) ** 2).sum(-1))
    eps = np.quantile(d[np.triu_indices(len(d), 1)], eps_q)
    R = d <= eps
    np.fill_diagonal(R, False)
    N = max(R.size, 1)
    rr = R.sum() / N
    # 对角线（排除主对角线）
    dls = []
    for k in range(1, R.shape[0]):
        dls += [l for l in rle_lengths(np.diagonal(R, k)) if l > 1]
    # 垂直线
    vls = [l for l in rle_lengths(R.T.ravel()) if l > 1]
    denom = max(R.sum(), 1)
    det = sum(dls) / denom if dls else 0.0
    lam = sum(vls) / denom if vls else 0.0
    lmax = max(dls) if dls else 0
    vmax = max(vls) if vls else 0
    tt = float(np.mean(vls)) if vls else 0.0
    e_diag = entropy(dls)
    e_vert = entropy(vls)
    return np.array([rr, det, lam, lmax, vmax, tt, e_diag, e_vert], float)


def stft_one(series, nfft=16):
    """收益率序列的 STFT 频段能量（简化：用 FFT 滑动窗）。"""
    if len(series) < nfft:
        return np.zeros(6)
    s = np.asarray(series, float)
    s = s - s.mean()
    # 分 4 段各 nfft，取 FFT
    segs = [s[i:i+nfft] for i in range(0, len(s)-nfft+1, max(nfft//2, 1))]
    if not segs:
        return np.zeros(6)
    spec = np.mean([np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 for x in segs], axis=0)
    tot = spec.sum() + 1e-12
    bands = np.array_split(spec, 4)
    pw = np.array([b.sum() / tot for b in bands])
    centroid = float((np.arange(len(spec)) * spec).sum() / tot)
    peak = int(np.argmax(spec))
    return np.r_[pw, centroid / max(len(spec)-1, 1), peak / max(len(spec)-1, 1)]


def build_features(ret):
    n = len(ret)
    rqa = np.full((n, 8), np.nan)
    stft = np.full((n, 6), np.nan)
    for t in range(LOOKBACK, n):
        w = ret[t-LOOKBACK:t]  # 不含 t，因果
        rqa[t] = rqa_one(w)
        stft[t] = stft_one(w)
    return rqa, stft


def fit_predict(X, y, Xev):
    p = np.zeros(len(Xev))
    for seed in SEEDS:
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05,
                               num_leaves=31, min_child_samples=100,
                               subsample=0.8, colsample_bytree=0.8,
                               random_state=seed, n_jobs=-1, verbosity=-1)
        m.fit(X, y)
        p += m.predict_proba(Xev)[:, 1] / len(SEEDS)
    return p


def eval_thr(p, thr, y, ct):
    sig = np.abs(p - 0.5) >= thr
    n = int(sig.sum())
    if n < 30: return n, float("nan"), float("nan")
    d = (p[sig] > 0.5).astype(np.int8)
    w = float((d == y[sig]).mean())
    ev = PAYOUT * w - (1 - w)
    return n, w, ev


def run():
    log(f"BAR={BAR}m LOOKBACK={LOOKBACK} M={M} TAU={TAU} EPS_Q={EPS_Q}")
    df = load_1m(SYMBOL, (2024, 2025, 2026))
    ms = BAR * 60_000
    bars = (df.with_columns(b=pl.col("close_time") // ms)
            .group_by("b").agg(ct=pl.col("close_time").last(),
                               o=pl.col("close").first(), h=pl.col("high").max(),
                               l=pl.col("low").min(), c=pl.col("close").last(),
                               volume=pl.col("volume").sum(), cnt=pl.len())
            .sort("b").filter(pl.col("cnt") >= BAR * 0.8))
    ct = bars["ct"].to_numpy(); close = bars["c"].to_numpy(); n = len(close)
    ret = np.r_[0.0, np.diff(close) / np.clip(close[:-1], 1e-12, None)]
    log(f"bars={n}, 开始计算 RQA+STFT（每根 bar 一个 lookback 窗口）...")

    rqa, stft = build_features(ret)
    log(f"RQA+STFT 完成")

    feat = compute_features(bars.rename({"c":"close","h":"high","l":"low"}))
    raw = {"close","high","low","volume","ct","b","o"}
    dsl = [c for c in feat if c not in raw and np.asarray(feat[c]).ndim == 1 and len(feat[c]) == n]
    X_dsl = np.column_stack([np.nan_to_num(np.asarray(feat[c],dtype=np.float64),nan=0,posinf=0,neginf=0).astype(np.float32) for c in dsl])

    RQA_COLS = ["RR","DET","LAM","Lmax","Vmax","TT","EntrD","EntrV"]
    STFT_COLS = ["P0","P1","P2","P3","Centroid","Peak"]
    for c, arr in [(RQA_COLS[0], rqa[:,0])]: pass  # 命名仅日志用

    y = np.full(n, -1, dtype=np.int8)
    y[:-1] = (close[1:] > close[:-1]).astype(np.int8)

    import datetime as dt
    masks = {}
    for k, (s, e) in SPLITS.items():
        lo = int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
        hi = int(dt.datetime.fromisoformat(e).replace(tzinfo=dt.timezone.utc).timestamp()*1000) + 86400000
        masks[k] = (ct >= lo) & (ct < hi)
    tr, va, te = masks["train"], masks["val"], masks["test"]
    valid = np.isfinite(rqa[:,0]) & np.isfinite(stft[:,0]) & (y >= 0)
    log(f"有效样本 {int(valid.sum()):,}")

    configs = {
        "RQA_only":       rqa,
        "RQA+STFT":       np.column_stack([rqa, stft]),
        "DSL_only":       X_dsl,
        "ALL":            np.column_stack([rqa, stft, X_dsl]),
    }

    print("\n" + "=" * 90)
    print(f"{'配置':<14}{'AUC_val':>10}{'test_n':>9}{'win':>9}{'EV':>10}")
    print("=" * 90)
    for name, X in configs.items():
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        pv = fit_predict(X[tr & valid], y[tr & valid], X[va & valid])
        pt = fit_predict(X[tr & valid], y[tr & valid], X[te & valid])
        auc = roc_auc_score(y[va & valid], pv)
        thr = float(np.quantile(np.abs(pv - 0.5), 1 - TPD/BARS_PER_DAY))
        nn, w, ev = eval_thr(pt, thr, y[te & valid], ct[te & valid])
        print(f"{name:<14}{auc:>10.4f}{nn:>9}{w*100:>8.2f}%{ev:>+10.4f}")
        log(f"{name}: AUC={auc:.4f} win={w*100:.2f}% n={nn}")
    print("=" * 90)
    log("DONE")


if __name__ == "__main__":
    run()
