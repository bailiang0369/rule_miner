#!/usr/bin/env python3
"""完全复刻现役 h10：1m bar 原生 WF，tpd=8（真 0.56% 严格度）。

和现役唯一差异：允许 Optuna 参数 vs 默认参数对比。
现役基线：63.32% @ 7.4 单/天，AUC 0.5366，月最差 55.74%

env: PARAMS=optuna|default ROUNDS=2000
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
H = 10  # 1m bar 预测 10 根后 = 10min
WIN_DAYS = 1460
TPDS = [int(x) for x in os.environ.get("TPDS", "4,6,8,12").split(",")]
PARAMS = os.environ.get("PARAMS", "default")
ROUNDS = int(os.environ.get("ROUNDS", "2000"))
SEEDS = [42, 43, 44, 45, 46]
BARS_PER_DAY = 1440
PAYOUT = 0.82
BE = 1/(1+PAYOUT)
START, END = os.environ.get("START","2026-01"), os.environ.get("END","2026-11")


def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def run():
    log(f"1m原生WF H={H} PARAMS={PARAMS} ROUNDS={ROUNDS} TPDS={TPDS}")
    df = load_1m(SYMBOL, (2020,2021,2022,2023,2024,2025,2026), full=True)
    out, feats = kl_build(df)
    X = np.nan_to_num(out.select(feats).to_numpy().astype(np.float32), nan=0,posinf=0,neginf=0)
    c = df["close"].cast(pl.Float64).to_numpy()
    ct = df["close_time"].to_numpy()
    y = np.full(len(c), -1, dtype=np.int8)
    y[:-H] = (c[H:] > c[:-H]).astype(np.int8)
    ym = pl.Series(ct).cast(pl.Datetime("ms")).dt.strftime("%Y-%m").to_numpy()
    log(f"1m bars={len(c):,} feats={len(feats)}")

    if PARAMS == "optuna":
        params = {'n_estimators':236,'learning_rate':0.0322,'num_leaves':56,
                  'min_child_samples':282,'subsample':0.953,'colsample_bytree':0.833,'reg_lambda':2.77}
    else:
        params = dict(n_estimators=ROUNDS, learning_rate=0.05, num_leaves=31,
                      min_child_samples=100, subsample=0.8, colsample_bytree=0.8)
    log(f"params={params}")

    import datetime as dt
    months = sorted(m for m in set(ym) if START <= m <= END)
    tt = time.time()
    for m in months:
        yy, mm = int(m[:4]), int(m[5:7])
        d0 = dt.datetime(yy,mm,1,tzinfo=dt.timezone.utc)
        d1 = dt.datetime(yy+(mm==12),(mm%12)+1,1,tzinfo=dt.timezone.utc)
        ms0, ms1 = int(d0.timestamp()*1000), int(d1.timestamp()*1000)
        lo = ms0 - WIN_DAYS*86400000
        tr_all = np.where((ct>=lo)&(ct<ms0)&(y>=0))[0]
        te_i = np.where((ct>=ms0)&(ct<ms1)&(y>=0))[0]
        if len(tr_all)<100000 or len(te_i)<1000:
            log(f"{m}: skip tr={len(tr_all)} te={len(te_i)}"); continue
        cut = int(len(tr_all)*0.9)
        tr_i, thr_i = tr_all[:cut], tr_all[cut:]
        def fit_pred(a,b):
            p = np.zeros(len(b))
            for s in SEEDS:
                mo = lgb.LGBMClassifier(**params, random_state=s, n_jobs=-1, verbosity=-1)
                mo.fit(X[a], y[a])
                p += mo.predict_proba(X[b])[:,1]/len(SEEDS)
            return p
        p_thr = fit_pred(tr_i, thr_i)
        p_te = fit_pred(tr_all, te_i)
        for tpd in TPDS:
            thr = float(np.quantile(np.abs(p_thr-0.5), 1-tpd/BARS_PER_DAY))
            sig = np.abs(p_te-0.5)>=thr
            if sig.sum()<5: continue
            d = (p_te[sig]>0.5).astype(np.int8)
            w = float((d==y[te_i][sig]).mean())
            log(f"{m} tpd={tpd}: n={sig.sum()} win={w*100:.1f}% EV={PAYOUT*w-(1-w):+.3f}")
        log(f"  [{time.time()-tt:.0f}s] {m} done")
    log("DONE")


if __name__ == "__main__":
    run()
