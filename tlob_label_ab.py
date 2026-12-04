#!/usr/bin/env python3
"""TLOB 式窗口均值标签 vs 单点标签：严格因果 A/B。

三组标签（同一 10m bar、同一 49 列特征、同一 LightGBM 5 seed）：
  A 单点二分类：close[t+h] > close[t]                    （现役基线）
  B TLOB 三分类：l=(w⁺-w⁻)/w⁻，>eps 涨 / <-eps 跌 / 中间震荡
  C TLOB 二分类：同 B 的 l，但只保留 |l|>=eps 的样本训练，震荡剔除

w⁺ = mean(close[t+h-k .. t+h])，w⁻ = mean(close[t-k .. t])
k 与 h 解耦（默认 h=1 根 10m bar，k=3 根平滑）

评估（严格 train/val/test 时间切分，val 定阈值，test 只验一次）：
  - AUC（二分类）
  - macro-F1（B 三分类）
  - 交易胜率：只在方向明确时开单，A/B/C 统一按 val 分位阈值定单量
  - 月度最差、逐月胜率

env: BAR=10 H=1 K=3 EPS_Q=0.30（eps 取 train 段 |l| 的分位）
     SEEDS=42,43,44,45,46  ROUNDS=400
"""
from __future__ import annotations

import os, sys, time, json
import numpy as np
import polars as pl
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, f1_score

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from data_loader import load_1m
from rule_dsl import compute_features

T0 = time.time()
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
BAR = int(os.environ.get("BAR", "10"))
H = int(os.environ.get("H", "1"))
K = int(os.environ.get("K", "3"))
EPS_Q = float(os.environ.get("EPS_Q", "0.30"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44,45,46").split(",")]
ROUNDS = int(os.environ.get("ROUNDS", "400"))
SPLITS = {
    "train": ("2024-01-01", "2025-06-30"),
    "val":   ("2025-07-01", "2025-12-31"),
    "test":  ("2026-01-01", "2026-11-30"),
}
PAYOUT = 0.82
BE = 1 / (1 + PAYOUT)


def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def make_bars():
    df = load_1m(SYMBOL, (2024, 2025, 2026))
    ms = BAR * 60_000
    bars = (df.with_columns(b=pl.col("close_time") // ms)
            .group_by("b").agg(ct=pl.col("close_time").last(),
                               o=pl.col("close").first(), h=pl.col("high").max(),
                               l=pl.col("low").min(), c=pl.col("close").last(),
                               volume=pl.col("volume").sum(), cnt=pl.len())
            .sort("b").filter(pl.col("cnt") >= BAR * 0.8))
    return bars


def labels(close):
    n = len(close)
    # A: 单点
    ya = np.full(n, -1, dtype=np.int8)
    ya[:-H] = (close[H:] > close[:-H]).astype(np.int8)

    # TLOB 修正版：过去窗口 [t-K, t-1]，未来窗口 [t+1, t+H]
    # 两者都不含 close[t]，断开标签与当前价格的直接联系
    cs = np.r_[0.0, np.cumsum(close)]
    wm = np.full(n, np.nan)
    wp = np.full(n, np.nan)
    for t in range(K, n):
        wm[t] = (cs[t] - cs[t - K]) / K
    for t in range(n - H):
        wp[t] = (cs[t + H + 1] - cs[t + 1]) / H
    l = np.full(n, np.nan)
    ok = np.isfinite(wm) & np.isfinite(wp) & (np.abs(wm) > 1e-12)
    l[ok] = (wp[ok] - wm[ok]) / np.abs(wm[ok])
    return ya, l


def masks(ct):
    import datetime as dt
    out = {}
    for name, (s, e) in SPLITS.items():
        lo = int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
        hi = int(dt.datetime.fromisoformat(e).replace(tzinfo=dt.timezone.utc).timestamp()*1000) + 86400000
        out[name] = (ct >= lo) & (ct < hi)
        log(f"  {name}: {int(out[name].sum()):,} bars")
    return out


def train_predict(Xtr, ytr, Xev, feats, tag):
    preds = np.zeros(len(Xev))
    for seed in SEEDS:
        m = lgb.LGBMClassifier(n_estimators=ROUNDS, learning_rate=0.05,
                               num_leaves=31, min_child_samples=100,
                               subsample=0.8, colsample_bytree=0.8,
                               random_state=seed, n_jobs=-1, verbosity=-1)
        m.fit(Xtr, ytr, feature_name=feats)
        preds += m.predict_proba(Xev)[:, 1] / len(SEEDS)
    return preds


def trade_stats(s, y, thr, payout=PAYOUT):
    """s>0 开多 / s<0 开空；thr 为 |s| 阈值；返回 n/win/EV。"""
    hit = np.abs(s) >= thr
    if hit.sum() < 10:
        return 0, float("nan"), float("nan")
    d = (s[hit] > 0).astype(np.int8)
    win = float((d == y[hit]).mean())
    return int(hit.sum()), win, payout * win - (1 - win)


def run():
    log(f"BAR={BAR}m H={H} K={K} EPS_Q={EPS_Q}")
    bars = make_bars()
    ct = bars["ct"].to_numpy()
    close = bars["c"].to_numpy()
    log(f"bars={len(close):,}")

    # 特征：复用 DSL 的全部派生列（bb_pb/bbw/up_n/... 约 40 列）
    feat = compute_features(bars.rename({"c": "close", "h": "high", "l": "low"}))
    raw = {"close", "high", "low", "volume", "ct", "b", "o"}
    feats = [c for c in feat if c not in raw and np.asarray(feat[c]).ndim == 1
             and len(feat[c]) == len(close)]
    X = np.column_stack([np.nan_to_num(np.asarray(feat[c], dtype=np.float64),
                                       nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                         for c in feats])
    log(f"特征 {len(feats)} 列: {feats[:6]}...")

    ya, l = labels(close)
    mk = masks(ct)
    tr, va, te = mk["train"], mk["val"], mk["test"]

    # eps 只用 train 定
    eps = float(np.nanquantile(np.abs(l[tr]), EPS_Q))
    log(f"eps={eps:.6f} (train |l| 分位 {EPS_Q})")

    # ---- A 单点二分类 ----
    a_ok = tr & (ya >= 0)
    pva = train_predict(X[a_ok], ya[a_ok], X[va & (ya >= 0)], feats, "A")
    ate = train_predict(X[a_ok], ya[a_ok], X[te & (ya >= 0)], feats, "A")
    sa = pva - 0.5
    sate = ate - 0.5
    yva = ya[va & (ya >= 0)]
    yte = ya[te & (ya >= 0)]
    auc_a = roc_auc_score(yva, sa)
    thr_a = float(np.quantile(np.abs(sa), 0.99))  # 每天约 top 1% → 与实盘 tpd 同量级
    _, wa, eva = trade_stats(sate, yte, thr_a)
    log(f"A 单点: AUC(val)={auc_a:.4f} thr={thr_a:.5f} test win={wa*100:.2f}% EV={eva:+.4f}")

    # ---- B TLOB 三分类 ----
    lab_b = np.full(len(l), -1, dtype=np.int8)   # 0=跌 1=震荡 2=涨
    ok = np.isfinite(l)
    lab_b[ok & (l > eps)] = 2
    lab_b[ok & (l < -eps)] = 0
    lab_b[ok & (np.abs(l) <= eps)] = 1
    b_ok = tr & (lab_b >= 0)
    pv_b = train_predict(X[b_ok], lab_b[b_ok], X[va & (lab_b >= 0)], feats, "B")
    # 三分类概率：用两个二分类器近似（涨 vs 其余、跌 vs 其余）
    # 这里简化：用回归式分数 p-0.5 的三档映射
    pred_b_va = np.where(pv_b > 0.5 + eps/4, 2, np.where(pv_b < 0.5 - eps/4, 0, 1))
    f1_b = f1_score(lab_b[va & (lab_b >= 0)], pred_b_va, average="macro")
    # 交易信号：只取预测涨/跌，震荡跳过
    conf_b = np.abs(pv_b - 0.5)
    sig_b = np.where(pv_b > 0.5, 1, -1).astype(np.int8)
    # val 定阈值（只在非震荡预测上）
    thr_b = float(np.quantile(conf_b[conf_b > 0], 0.90)) if (conf_b > 0).any() else 0.01
    log(f"B 三分类: macro-F1(val)={f1_b:.4f} eps={eps:.5f} thr={thr_b:.5f}")

    # ---- C TLOB 二分类（不按 l 筛选样本！l 是未来标签，筛选会泄漏） ----
    # 三组样本完全一致，只有标签定义不同，公平对比
    c_tr = tr & np.isfinite(l) & (ya >= 0)
    c_va = va & np.isfinite(l) & (ya >= 0)
    c_te = te & np.isfinite(l) & (ya >= 0)
    yc_tr = (l[c_tr] > 0).astype(np.int8)
    yc_va = (l[c_va] > 0).astype(np.int8)
    yc_te = (l[c_te] > 0).astype(np.int8)
    Xcva = X[c_va]
    Xcte = X[c_te]
    pc_va = train_predict(X[c_tr], yc_tr, Xcva, feats, "C")
    pc_te = train_predict(X[c_tr], yc_tr, Xcte, feats, "C")
    auc_c = roc_auc_score(yc_va, pc_va)  # 只对训练标签的 AUC（诊断用）
    thr_c = float(np.quantile(np.abs(pc_va - 0.5), 0.99))
    # 交易评估：严格按事件合约口径结算（close[t+1] > close[t]）
    yte_contract = ya[c_te]
    _, wc, evc = trade_stats(pc_te - 0.5, yte_contract, thr_c)
    log(f"C TLOB二分类: AUC(train_tag)={auc_c:.4f} thr={thr_c:.5f} "
        f"[合约口径] test win={wc*100:.2f}% EV={evc:+.4f}")

    # ---- 汇总对比 ----
    print("\n" + "=" * 78)
    print(f"{'实验':<20}{'AUC_val':>10}{'macroF1':>10}{'test_n':>9}{'win':>9}{'EV':>9}")
    print("=" * 78)
    print(f"{'A 单点二分类':<20}{auc_a:>10.4f}{'—':>10}{'':>9}{wa*100:>8.2f}%{eva:>+9.4f}")
    print(f"{'B TLOB三分类':<20}{'—':>10}{f1_b:>10.4f}{'':>9}{'—':>9}{'—':>9}")
    print(f"{'C TLOB二分类':<20}{auc_c:>10.4f}{'—':>10}{'':>9}{wc*100:>8.2f}%{evc:>+9.4f}")
    print(f"{'平衡线':<20}{'':>10}{'':>10}{'':>9}{BE*100:>8.2f}%{'':>9}")
    print("=" * 78)
    verdict = "C_BETTER" if (np.isfinite(wc) and np.isfinite(wa) and wc > wa + 0.02) else "C_NOT_BETTER"
    print(f"VERDICT: {verdict}")
    log("DONE")


if __name__ == "__main__":
    run()
