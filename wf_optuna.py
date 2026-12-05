#!/usr/bin/env python3
"""复刻现役逐月 WF + Optuna 系统超参搜索 —— 修正「一次训练全年固定阈值」的错误。

现役 h10 63.32% 的关键：逐月 walk-forward，每月：
  1) 用过去 WIN_DAYS=1460 天重训 5 seed
  2) 用 thr 段（最近 10% 数据）定阈值 = quantile(|p-.5|, 1-tpd/1440)
  3) 在 test 月按该月阈值开单
我们之前所有实验都是一次训练+全年固定阈值 → 市场状态变化后阈值失效 → 只有 56%

本脚本：
  - 严格复刻现役 WF（ WIN_DAYS=1460, tpd=8, 5 seed）
  - Optuna 搜索 LGBM 超参（50 trial，目标 val AUC）
  - 对比：默认参数 vs Optuna 最优
  - 输出：逐月胜率、总胜率、EV、月最差

env: TRIALS=50 WIN_DAYS=1460 START=2026-01 END=2026-11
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
from featseq_deep import kl_build

T0 = time.time()
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
BAR = 10
WIN_DAYS = int(os.environ.get("WIN_DAYS", "1460"))
TRIALS = int(os.environ.get("TRIALS", "50"))
SEEDS = [42, 43, 44, 45, 46]
TPD = 8
BARS_PER_DAY = 144
START = os.environ.get("START", "2026-01")
END = os.environ.get("END", "2026-11")
PAYOUT = 0.82
BE = 1 / (1 + PAYOUT)


def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def run():
    log(f"WF WIN_DAYS={WIN_DAYS} TRIALS={TRIALS} START={START} END={END}")
    df = load_1m(SYMBOL, (2020, 2021, 2022, 2023, 2024, 2025, 2026), full=True)
    out, feats = kl_build(df)
    ms = BAR*60_000
    agg = [pl.col(f).last().alias(f) for f in feats]
    bars = (out.with_columns(b=pl.col("close_time")//ms)
            .group_by("b").agg(agg + [pl.col("close_time").last().alias("ct")]).sort("b"))
    ct = bars["ct"].to_numpy()
    c10 = (df.with_columns(b=pl.col("close_time")//ms)
           .group_by("b").agg(pl.col("close").last().alias("c"), pl.col("close_time").last().alias("ct"))
           .sort("b")["c"].to_numpy())
    X = np.nan_to_num(bars.select(feats).to_numpy().astype(np.float32), nan=0, posinf=0, neginf=0)
    y = np.full(len(c10), -1, dtype=np.int8)
    y[:-1] = (c10[1:] > c10[:-1]).astype(np.int8)
    months_all = pl.Series(ct).cast(pl.Datetime("ms")).dt.strftime("%Y-%m").to_numpy()
    months = sorted(set(m for m in months_all if START <= m <= END))
    log(f"bars={len(y):,} months={months[0]}~{months[-1]} ({len(months)}个)")

    # 找 optuna
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        HAS_OPT = True
    except ImportError:
        HAS_OPT = False
        log("optuna 不可用，用默认参数")

    def fit_pred(tr_i, ev_i, params=None):
        pp = params or dict(n_estimators=400, learning_rate=0.05, num_leaves=31,
                            min_child_samples=100, subsample=0.8, colsample_bytree=0.8)
        p = np.zeros(len(ev_i))
        for seed in SEEDS:
            m = lgb.LGBMClassifier(**pp, random_state=seed, n_jobs=-1, verbosity=-1)
            m.fit(X[tr_i], y[tr_i])
            p += m.predict_proba(X[ev_i])[:,1]/len(SEEDS)
        return p

    # ---- 参数：env PARAMS=optuna|default ----
    PMODE = os.environ.get("PARAMS", "default")
    if PMODE == "optuna":
        best_params = {'n_estimators': 236, 'learning_rate': 0.032227171509973264,
                       'num_leaves': 56, 'min_child_samples': 282,
                       'subsample': 0.9532936802978013, 'colsample_bytree': 0.8331432307925223,
                       'reg_lambda': 2.7707717501388336}
    else:
        best_params = dict(n_estimators=int(os.environ.get("ROUNDS", "800")), learning_rate=0.05,
                           num_leaves=31, min_child_samples=100, subsample=0.8, colsample_bytree=0.8)
    log(f"参数模式={PMODE} {best_params}")
    if False and HAS_OPT:  # 禁用搜索
        o_tr = np.where((months_all >= "2024-01") & (months_all <= "2025-05") & (y>=0))[0]
        o_va = np.where((months_all >= "2025-06") & (months_all <= "2025-09") & (y>=0))[0]
        def objective(trial):
            pp = dict(
                n_estimators=trial.suggest_int("n_estimators", 200, 1200),
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
                num_leaves=trial.suggest_int("num_leaves", 15, 63),
                min_child_samples=trial.suggest_int("min_child_samples", 50, 300),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                reg_lambda=trial.suggest_float("reg_lambda", 0.1, 10, log=True),
            )
            p = fit_pred(o_tr, o_va, pp)
            return roc_auc_score(y[o_va], p)
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=TRIALS, timeout=600)
        best_params = study.best_params
        log(f"Optuna best AUC={study.best_value:.4f} params={best_params}")

    # ---- 逐月 WF 评估 ----
    results = []
    import datetime as dt
    for m in months:
        yy, mm = int(m[:4]), int(m[5:7])
        d0 = dt.datetime(yy, mm, 1, tzinfo=dt.timezone.utc)
        d1 = dt.datetime(yy + (mm==12), (mm%12)+1, 1, tzinfo=dt.timezone.utc)
        m_start = int(d0.timestamp()*1000)
        m_end = int(d1.timestamp()*1000)
        lo = m_start - WIN_DAYS * 86400000
        tr_all = np.where((ct >= lo) & (ct < m_start) & (y>=0))[0]
        te_i = np.where((ct >= m_start) & (ct < m_end) & (y>=0))[0]
        if len(tr_all) < 50000 or len(te_i) < 500:
            log(f"{m}: skip tr={len(tr_all)} te={len(te_i)}")
            continue
        # thr 段：train 尾部 10%
        cut = int(len(tr_all)*0.9)
        tr_i, thr_i = tr_all[:cut], tr_all[cut:]
        p_thr = fit_pred(tr_i, thr_i, best_params)
        p_te = fit_pred(tr_all, te_i, best_params)
        # 多 tpd：一次训练，多种阈值分位（tpd=1~2 对应现役 1m tpd8 的 0.56% 严格度）
        for tpd in (1, 2, 3, 4, 6, 8):
            thr = float(np.quantile(np.abs(p_thr-0.5), 1-tpd/BARS_PER_DAY))
            sig = np.abs(p_te-0.5) >= thr
            if sig.sum() < 5: continue
            d = (p_te[sig]>0.5).astype(np.int8)
            w = float((d==y[te_i][sig]).mean())
            ev = PAYOUT*w-(1-w)
            results.append((f"{m}_t{tpd}", int(sig.sum()), w, ev))
            log(f"{m} tpd={tpd}: thr={thr:.5f} n={sig.sum()} win={w*100:.1f}% EV={ev:+.3f}")

    print("\n" + "=" * 70)
    print(f"{'月':<9}{'n':>7}{'win':>10}{'EV':>10}")
    print("=" * 70)
    for m, nn, w, ev in results:
        print(f"{m:<9}{nn:>7}{w*100:>9.1f}%{ev:>+10.4f}")
    if results:
        print("=" * 70)
        for tpd in (1, 2, 3, 4, 6, 8):
            rr = [r for r in results if r[0].endswith(f"_t{tpd}")]
            if not rr: continue
            tot_n = sum(r[1] for r in rr)
            tot_w = sum(r[1]*r[2] for r in rr)/tot_n
            print(f"tpd={tpd:2d}: {tot_n:5d}单 win={tot_w*100:.2f}% "
                  f"EV={PAYOUT*tot_w-(1-tot_w):+.4f} 月最差={min(r[2] for r in rr)*100:.1f}%")
            log(f"FINAL tpd={tpd}: win={tot_w*100:.2f}%")
    log("DONE")


if __name__ == "__main__":
    run()
