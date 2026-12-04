#!/usr/bin/env python3
"""用户定义三分类（实体幅度震荡过滤）vs 二分类：严格等单量对照。

标签（用户口径，因果）：
  body[t] = |close[t] - open[t]|
  neutral[t] = body[t] < quantile(body[t-300..t-1], 0.30)   # 只用过去300根，不含 t
  非 neutral 的 bar: y = 1 if close[t+1] > close[t] else 0   # 事件合约方向

模型：
  A 二分类：LGBM 拟合所有非 neutral 的涨跌标签；交易取 |p-.5| top-K
  B 三分类：LGBM 拟合 3 类（0=跌 1=震荡 2=涨）；交易取 P(涨) 或 P(跌) 高者，跳过震荡

评估：严格等单量对比（每组取相同的 top-K 单），合约口径结算 win = (方向==close[t+1]>close[t])
指标：胜率、EV@0.82、月度最差

env: BAR=10 H=1 N=300 Q=0.30 TOPK=200（test 段取 top200 单比较）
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
BAR = int(os.environ.get("BAR", "10"))
H = int(os.environ.get("H", "1"))
N = int(os.environ.get("N", "300"))
Q = float(os.environ.get("Q", "0.30"))
TOPK = int(os.environ.get("TOPK", "200"))
SEEDS = [42, 43, 44, 45, 46]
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
    return (df.with_columns(b=pl.col("close_time") // ms)
            .group_by("b").agg(ct=pl.col("close_time").last(),
                               o=pl.col("close").first(), h=pl.col("high").max(),
                               l=pl.col("low").min(), c=pl.col("close").last(),
                               volume=pl.col("volume").sum(), cnt=pl.len())
            .sort("b").filter(pl.col("cnt") >= BAR * 0.8))


def masks(ct):
    import datetime as dt
    out = {}
    for k, (s, e) in SPLITS.items():
        lo = int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
        hi = int(dt.datetime.fromisoformat(e).replace(tzinfo=dt.timezone.utc).timestamp()*1000) + 86400000
        out[k] = (ct >= lo) & (ct < hi)
        log(f"  {k}: {int(out[k].sum()):,}")
    return out


def fit_predict(X, y, Xev, n_class, tag):
    p = np.zeros((len(Xev), n_class))
    for seed in SEEDS:
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05,
                               num_leaves=31, min_child_samples=100,
                               subsample=0.8, colsample_bytree=0.8,
                               random_state=seed, n_jobs=-1, verbosity=-1)
        m.fit(X, y)
        p += m.predict_proba(Xev) / len(SEEDS)
    return p


def eval_topk(score, y_contract, ct_ev, k):
    """score: (n,2) [P_down, P_up] 或二分类 [1-p, p]；取 top-k |P_up-.5|"""
    conf = np.abs(score[:, 1] - 0.5)
    idx = np.argsort(-conf)[:min(k, len(conf))]
    d = (score[idx, 1] > 0.5).astype(np.int8)
    win = float((d == y_contract[idx]).mean())
    ev = PAYOUT * win - (1 - win)
    months = pl.Series(ct_ev[idx]).cast(pl.Datetime("ms")).dt.strftime("%Y-%m").to_numpy()
    mw = {m: float((d[months == m] == y_contract[idx][months == m]).mean())
          for m in np.unique(months) if (months == m).sum() >= 10}
    return win, ev, len(idx), (min(mw.values()) if mw else float("nan"))


def run():
    log(f"BAR={BAR} H={H} N={N} Q={Q} TOPK={TOPK}")
    bars = make_bars()
    ct = bars["ct"].to_numpy()
    n = len(ct)
    close = bars["c"].to_numpy(); op = bars["o"].to_numpy()
    log(f"bars={n}")

    # 因果震荡标签：|close[t+H]-close[t]| < 过去 N 根「已完成的未来幅度」的 Q 分位
    # thr[t] 只用 fut_abs[t-N .. t-1]，不含 t，严格因果
    fut = np.full(n, np.nan)
    fut[:-H] = np.abs(close[H:] - close[:-H])
    thr = np.full(n, np.nan)
    for t in range(N, n - H):
        thr[t] = np.quantile(fut[t-N:t], Q)
    neutral = fut < thr
    y_contract = np.full(n, -1, dtype=np.int8)
    y_contract[:-H] = (close[H:] > close[:-H]).astype(np.int8)
    log(f"neutral={neutral[N:].mean()*100:.1f}% (定义: |c[t+H]-c[t]| < 过去{N}根{Q:.0%}分位)")

    feat = compute_features(bars.rename({"c":"close","h":"high","l":"low"}))
    raw = {"close", "high", "low", "volume", "ct", "b", "o"}
    fs = [c for c in feat if c not in raw and np.asarray(feat[c]).ndim == 1 and len(feat[c]) == n]
    X = np.column_stack([np.nan_to_num(np.asarray(feat[c],dtype=np.float64),nan=0,posinf=0,neginf=0).astype(np.float32)
                         for c in fs])
    log(f"特征 {len(fs)} 列")

    mk = masks(ct); tr, va, te = mk["train"], mk["val"], mk["test"]
    valid = ~neutral & (y_contract >= 0) & np.isfinite(thr)

    # 公平对比：两组候选池都是全部 test bar（y_contract 有效）
    te_all = te & (y_contract >= 0) & np.isfinite(thr)
    yte_all = y_contract[te_all]
    cte_all = ct[te_all]

    # ---- A 二分类：训练只用一个点涨跌标签（全部样本） ----
    a_tr = tr & (y_contract >= 0) & np.isfinite(thr)
    p_te_a = fit_predict(X[a_tr], y_contract[a_tr], X[te_all], 2, "A")
    wa, eva, na, mwa = eval_topk(p_te_a, yte_all, cte_all, TOPK)
    log(f"A 二分类: test top{TOPK} win={wa*100:.2f}% EV={eva:+.4f} 月最差={mwa*100:.1f}%")

    # ---- B 三分类：0=跌 1=震荡 2=涨，全部样本训练 ----
    lab_b = np.full(n, -1, dtype=np.int8)
    base = (y_contract >= 0) & np.isfinite(thr)
    lab_b[base & neutral] = 1
    lab_b[base & ~neutral] = np.where(y_contract[base & ~neutral] == 1, 2, 0)
    b_tr = tr & (lab_b >= 0)
    p_te_b = fit_predict(X[b_tr], lab_b[b_tr], X[te_all], 3, "B")
    # 三分类分数 [P_dn, P_neu, P_up] → [1-P_up, P_up]
    score_b = np.column_stack([1 - p_te_b[:, 2], p_te_b[:, 2]])
    wb, evb, nb, mwb = eval_topk(score_b, yte_all, cte_all, TOPK)
    skip = float((p_te_b.argmax(axis=1) == 1).mean())
    log(f"B 三分类: test top{TOPK} win={wb*100:.2f}% EV={evb:+.4f} 月最差={mwb*100:.1f}% "
        f"震荡跳过率={skip*100:.1f}%")

    print("\n" + "=" * 78)
    print(f"{'实验':<16}{'test_n':>9}{'win':>10}{'EV@0.82':>11}{'月最差':>10}")
    print("=" * 78)
    print(f"{'A 二分类':<16}{na:>9}{wa*100:>9.2f}%{eva:>+11.4f}{mwa*100:>9.1f}%")
    print(f"{'B 三分类':<16}{nb:>9}{wb*100:>9.2f}%{evb:>+11.4f}{mwb*100:>9.1f}%")
    print(f"{'平衡线':<16}{'':>9}{BE*100:>9.2f}%{'':>11}{'':>10}")
    print("=" * 78)
    print("VERDICT: " + ("B_BETTER" if wb > wa + 0.01 else "B_NOT_BETTER"))
    log("DONE")


if __name__ == "__main__":
    run()
