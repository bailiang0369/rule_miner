#!/usr/bin/env python3
"""三分类（未来幅度分位震荡过滤）参数扫描：Q × H，等单量对比二分类。

标签（用户口径，严格因果）：
  fut_abs[t] = |close[t+H] - close[t]|
  thr[t] = quantile(fut_abs[t-N .. t-1], Q)   # 只用历史，不含 t
  neutral = fut_abs < thr
  非 neutral: 2=涨 / 0=跌（事件合约方向）

网格: Q ∈ {0.2,0.3,0.4,0.5}, H ∈ {1,2,3}  → 12 组
每组: A二分类 vs B三分类，test top200 等单量，合约口径结算
额外: 输出每组 B 相对 A 的 Δwin，以及是否过平衡线

env: N=300 TOPK=200 VECLIMIT 不用
"""
from __future__ import annotations

import os, sys, time
import numpy as np
import polars as pl
import lightgbm as lgb

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from data_loader import load_1m
from rule_dsl import compute_features

T0 = time.time()
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
BAR = 10
N = 300
TOPK = 200
QS = [float(x) for x in os.environ.get("QS", "0.2,0.3,0.4,0.5").split(",")]
HS = [int(x) for x in os.environ.get("HS", "1,2,3").split(",")]
SEEDS = [42, 43, 44]  # 扫描用 3 seed 省时间，最优组再用 5 seed 复验
SPLITS = {
    "train": ("2024-01-01", "2025-06-30"),
    "val":   ("2025-07-01", "2025-12-31"),
    "test":  ("2026-01-01", "2026-11-30"),
}
PAYOUT = 0.82
BE = 1 / (1 + PAYOUT)


def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def fit_predict(X, y, Xev, nc):
    p = np.zeros((len(Xev), nc))
    for seed in SEEDS:
        m = lgb.LGBMClassifier(n_estimators=350, learning_rate=0.05,
                               num_leaves=31, min_child_samples=100,
                               subsample=0.8, colsample_bytree=0.8,
                               random_state=seed, n_jobs=-1, verbosity=-1)
        m.fit(X, y)
        p += m.predict_proba(Xev) / len(SEEDS)
    return p


def eval_topk(score_up, yc, ct, k):
    conf = np.abs(score_up - 0.5)
    idx = np.argsort(-conf)[:min(k, len(conf))]
    d = (score_up[idx] > 0.5).astype(np.int8)
    w = float((d == yc[idx]).mean())
    ev = PAYOUT * w - (1 - w)
    months = pl.Series(ct[idx]).cast(pl.Datetime("ms")).dt.strftime("%Y-%m").to_numpy()
    mw = {m: float((d[months==m] == yc[idx][months==m]).mean())
          for m in np.unique(months) if (months==m).sum()>=10}
    return w, ev, (min(mw.values()) if mw else float("nan"))


def run():
    log(f"QS={QS} HS={HS} N={N} TOPK={TOPK} seeds={SEEDS}")
    df = load_1m(SYMBOL, (2024, 2025, 2026))
    ms = BAR * 60_000
    bars = (df.with_columns(b=pl.col("close_time") // ms)
            .group_by("b").agg(ct=pl.col("close_time").last(),
                               o=pl.col("close").first(), h=pl.col("high").max(),
                               l=pl.col("low").min(), c=pl.col("close").last(),
                               volume=pl.col("volume").sum(), cnt=pl.len())
            .sort("b").filter(pl.col("cnt") >= BAR * 0.8))
    ct = bars["ct"].to_numpy(); close = bars["c"].to_numpy(); n = len(close)
    log(f"bars={n}")

    feat = compute_features(bars.rename({"c":"close","h":"high","l":"low"}))
    raw = {"close","high","low","volume","ct","b","o"}
    fs = [c for c in feat if c not in raw and np.asarray(feat[c]).ndim==1 and len(feat[c])==n]
    X = np.column_stack([np.nan_to_num(np.asarray(feat[c],dtype=np.float64),nan=0,posinf=0,neginf=0).astype(np.float32)
                         for c in fs])
    log(f"特征 {len(fs)} 列")

    import datetime as dt
    masks = {}
    for k, (s, e) in SPLITS.items():
        lo = int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
        hi = int(dt.datetime.fromisoformat(e).replace(tzinfo=dt.timezone.utc).timestamp()*1000) + 86400000
        masks[k] = (ct >= lo) & (ct < hi)
    tr, va, te = masks["train"], masks["val"], masks["test"]

    rows = []
    for H in HS:
        y_contract = np.full(n, -1, dtype=np.int8)
        y_contract[:-H] = (close[H:] > close[:-H]).astype(np.int8)
        fut_abs = np.full(n, np.nan)
        fut_abs[:-H] = np.abs(close[H:] - close[:-H])
        for Q in QS:
            thr = np.full(n, np.nan)
            for t in range(N, n - H):
                thr[t] = np.quantile(fut_abs[t-N:t], Q)
            neutral = fut_abs < thr
            valid = (y_contract >= 0) & np.isfinite(thr)
            te_all = te & valid
            yte = y_contract[te_all]; cte = ct[te_all]

            # A 二分类
            a_tr = tr & valid
            pa = fit_predict(X[a_tr], y_contract[a_tr], X[te_all], 2)
            wa, eva, mwa = eval_topk(pa[:, 1], yte, cte, TOPK)

            # B 三分类
            lab = np.full(n, -1, dtype=np.int8)
            lab[valid & neutral] = 1
            lab[valid & ~neutral] = np.where(y_contract[valid & ~neutral] == 1, 2, 0)
            b_tr = tr & (lab >= 0)
            pb = fit_predict(X[b_tr], lab[b_tr], X[te_all], 3)
            wb, evb, mwb = eval_topk(pb[:, 2], yte, cte, TOPK)
            skip = float((pb.argmax(axis=1) == 1).mean())

            rows.append(dict(H=H, Q=Q, neutral=float(neutral[valid].mean()),
                             wa=wa, eva=eva, mwa=mwa,
                             wb=wb, evb=evb, mwb=mwb, skip=skip, dw=wb-wa))
            log(f"H={H} Q={Q}: neutral={neutral[valid].mean()*100:.1f}% "
                f"A={wa*100:.1f}% B={wb*100:.1f}% Δ={((wb-wa)*100):+.1f}pp "
                f"B_ev={evb:+.4f} B月最差={mwb*100:.1f}% skip={skip*100:.0f}%")

    print("\n" + "=" * 100)
    print(f"{'H':>3}{'Q':>6}{'neutral':>9}{'A_win':>9}{'B_win':>9}{'Δwin':>9}"
          f"{'B_EV':>10}{'B月最差':>10}{'skip':>8}")
    print("=" * 100)
    for r in sorted(rows, key=lambda x: -x["wb"]):
        print(f"{r['H']:>3}{r['Q']:>6.2f}{r['neutral']*100:>8.1f}%"
              f"{r['wa']*100:>8.1f}%{r['wb']*100:>8.1f}%{r['dw']*100:>+8.1f}pp"
              f"{r['evb']:>+10.4f}{r['mwb']*100:>9.1f}%{r['skip']*100:>7.0f}%")
    print("=" * 100)
    best = max(rows, key=lambda x: x["wb"])
    print(f"BEST: H={best['H']} Q={best['Q']} B_win={best['wb']*100:.2f}% "
          f"EV={best['evb']:+.4f} (平衡线 {BE*100:.2f}%)")
    log("DONE")


if __name__ == "__main__":
    run()
