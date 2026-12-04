#!/usr/bin/env python3
"""三分类 vs 二分类：严格因果阈值评估（修正 topK 前视错误）。

只测 H=1（10m bar → 下一根 = h10 事件合约，无 20min 品种）。

阈值口径（现役一致）：
  thr = quantile(|p_val - 0.5|, 1 - tpd/144)   # val 段定，test 段固定不变
  test 段逐 bar: |p - 0.5| >= thr → 按方向开单
  统计胜率（合约口径 close[t+1]>close[t]）、EV、实际单/天

三分类标签（用户口径，严格因果）：
  fut_abs[t] = |close[t+1]-close[t]|
  thr_neu[t] = quantile(fut_abs[t-300..t-1], Q)  # 不含 t
  neutral = fut_abs < thr_neu
  非 neutral: 2=涨 0=跌

对比: tpd ∈ {4, 8, 12} 单/天; Q ∈ {0.2, 0.3, 0.4}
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
H = 1
N = 300
QS = [float(x) for x in os.environ.get("QS", "0.2,0.3,0.4").split(",")]
TPDS = [int(x) for x in os.environ.get("TPDS", "4,8,12").split(",")]
SEEDS = [42, 43, 44]
SPLITS = {
    "train": ("2024-01-01", "2025-06-30"),
    "val":   ("2025-07-01", "2025-12-31"),
    "test":  ("2026-01-01", "2026-11-30"),
}
PAYOUT = 0.82
BE = 1 / (1 + PAYOUT)
BARS_PER_DAY = 144  # 10m bar


def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def fit_predict(X, y, Xev, nc):
    p = np.zeros((len(Xev), nc))
    for seed in SEEDS:
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05,
                               num_leaves=31, min_child_samples=100,
                               subsample=0.8, colsample_bytree=0.8,
                               random_state=seed, n_jobs=-1, verbosity=-1)
        m.fit(X, y)
        p += m.predict_proba(Xev) / len(SEEDS)
    return p


def eval_fixed_thr(p_up, thr, yc, ct):
    """test 段逐 bar 固定阈值开单，返回 n/单每天/win/EV/月最差。"""
    sig = np.abs(p_up - 0.5) >= thr
    n = int(sig.sum())
    if n < 30:
        return n, 0, float("nan"), float("nan"), float("nan")
    d = (p_up[sig] > 0.5).astype(np.int8)
    w = float((d == yc[sig]).mean())
    ev = PAYOUT * w - (1 - w)
    months = pl.Series(ct[sig]).cast(pl.Datetime("ms")).dt.strftime("%Y-%m").to_numpy()
    mw = {m: float((d[months==m] == yc[sig][months==m]).mean())
          for m in np.unique(months) if (months==m).sum()>=10}
    nd = len(np.unique(pl.Series(ct).cast(pl.Datetime("ms")).dt.strftime("%Y-%m-%d").to_numpy()))
    return n, n/max(nd,1), w, ev, (min(mw.values()) if mw else float("nan"))


def run():
    log(f"H={H} QS={QS} TPDS={TPDS} N={N} seeds={SEEDS}")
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

    yc = np.full(n, -1, dtype=np.int8)
    yc[:-H] = (close[H:] > close[:-H]).astype(np.int8)
    fut_abs = np.full(n, np.nan)
    fut_abs[:-H] = np.abs(close[H:] - close[:-H])

    rows = []
    for Q in QS:
        thr_neu = np.full(n, np.nan)
        for t in range(N, n - H):
            thr_neu[t] = np.quantile(fut_abs[t-N:t], Q)
        neutral = fut_abs < thr_neu
        valid = (yc >= 0) & np.isfinite(thr_neu)

        # A 二分类（全样本训练）
        a_tr = tr & (yc >= 0)
        pa_va = fit_predict(X[a_tr], yc[a_tr], X[va & (yc >= 0)], 2)
        pa_te = fit_predict(X[a_tr], yc[a_tr], X[te & (yc >= 0)], 2)
        yva = yc[va & (yc >= 0)]; cva = ct[va & (yc >= 0)]
        yte = yc[te & (yc >= 0)]; cte = ct[te & (yc >= 0)]

        # B 三分类
        lab = np.full(n, -1, dtype=np.int8)
        lab[valid & neutral] = 1
        lab[valid & ~neutral] = np.where(yc[valid & ~neutral] == 1, 2, 0)
        b_tr = tr & (lab >= 0)
        pb_va = fit_predict(X[b_tr], lab[b_tr], X[va & (lab >= 0)], 3)
        pb_te = fit_predict(X[b_tr], lab[b_tr], X[te & (lab >= 0)], 3)
        yvb = yc[va & (lab >= 0)]; cvb = ct[va & (lab >= 0)]
        ytb = yc[te & (lab >= 0)]; ctb = ct[te & (lab >= 0)]

        for tpd in TPDS:
            # 因果等单量：先用 val 段的 A 阈值定目标命中数，再搜索 B 阈值使 val 命中数相同
            target_rate = tpd / BARS_PER_DAY
            ta = float(np.quantile(np.abs(pa_va[:,1]-0.5), 1 - target_rate))
            n_target = int((np.abs(pa_va[:,1]-0.5) >= ta).sum())
            conf_b = np.abs(pb_va[:,2]-0.5)
            tb = float(np.sort(conf_b)[len(conf_b) - n_target])  # B 取同样多个
            na, da, wa, eva, mwa = eval_fixed_thr(pa_te[:,1], ta, yte, cte)
            nb, db, wb, evb, mwb = eval_fixed_thr(pb_te[:,2], tb, ytb, ctb)
            rows.append(dict(Q=Q, tpd=tpd, na=na, da=da, wa=wa, eva=eva, mwa=mwa,
                             nb=nb, db=db, wb=wb, evb=evb, mwb=mwb, dw=wb-wa))
            log(f"Q={Q} tpd={tpd}: A n={na}({da:.1f}/天) win={wa*100:.1f}% ev={eva:+.3f} | "
                f"B n={nb}({db:.1f}/天) win={wb*100:.1f}% ev={evb:+.3f} Δ={((wb-wa)*100):+.1f}pp")

    print("\n" + "=" * 108)
    print(f"{'Q':>5}{'tpd':>5}{'A_n':>7}{'A/天':>7}{'A_win':>8}{'A_EV':>9}"
          f"{'B_n':>7}{'B/天':>7}{'B_win':>8}{'B_EV':>9}{'Δwin':>8}")
    print("=" * 108)
    for r in rows:
        print(f"{r['Q']:>5.2f}{r['tpd']:>5}{r['na']:>7}{r['da']:>7.1f}"
              f"{r['wa']*100:>7.1f}%{r['eva']:>+9.3f}{r['nb']:>7}{r['db']:>7.1f}"
              f"{r['wb']*100:>7.1f}%{r['evb']:>+9.3f}{r['dw']*100:>+7.1f}pp")
    print("=" * 108)
    best = max(rows, key=lambda x: x["wb"] if np.isfinite(x["wb"]) else 0)
    print(f"BEST B: Q={best['Q']} tpd={best['tpd']} win={best['wb']*100:.2f}% "
          f"EV={best['evb']:+.4f} (平衡线 {BE*100:.2f}%)")
    log("DONE")


if __name__ == "__main__":
    run()
