#!/usr/bin/env python3
"""TabPFN 探针：2025 表格基础模型，专治小样本分类。检查可用性 + 在 h10 49列上快速评估。

TabPFN v2 是 transformer 预训练在百万合成表格上，对 10K 行以内表格有奇效。
我们的 train 78K 行，可抽样到 10K 试。
"""
from __future__ import annotations
import os, sys, time
import numpy as np
from sklearn.metrics import roc_auc_score

T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)

try:
    from tabpfn import TabPFNClassifier
    log("tabpfn import OK")
except Exception as e:
    log(f"tabpfn NOT available: {e}")
    try:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn"], check=True, timeout=300)
        from tabpfn import TabPFNClassifier
        log("tabpfn installed")
    except Exception as e2:
        log(f"install failed: {e2}")
        raise SystemExit(0)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lgb_cnn_ensemble import load_1m, kl_build, eval_thr
import polars as pl

SYMBOL = "BTCUSDT"
BAR = 10
df = load_1m(SYMBOL, (2024, 2025, 2026), full=True)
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

import datetime as dt
def mk(s,e):
    lo = int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
    hi = int(dt.datetime.fromisoformat(e).replace(tzinfo=dt.timezone.utc).timestamp()*1000)+86400000
    return (ct>=lo)&(ct<hi)
tr = mk("2025-01-01","2025-06-30"); va = mk("2025-07-01","2025-12-31"); te = mk("2026-01-01","2026-11-30")
tri = np.where(tr&(y>=0))[0]; vai = np.where(va&(y>=0))[0]; tei = np.where(te&(y>=0))[0]

# TabPFN 限制~10K 行：train 抽样 10K，val/test 分批预测
rng = np.random.default_rng(42)
sub = rng.choice(tri, min(10000,len(tri)), replace=False)
log(f"train sub={len(sub)} val={len(vai)} test={len(tei)} feats={len(feats)}")

clf = TabPFNClassifier(device="cuda", n_estimators=4)
clf.fit(X[sub], y[sub])
log("fitted")

def predict(ii):
    p = np.zeros(len(ii))
    for j in range(0, len(ii), 1000):
        p[j:j+1000] = clf.predict_proba(X[ii[j:j+1000]])[:,1]
    return p
pv = predict(vai); pt = predict(tei)
log(f"val AUC={roc_auc_score(y[vai],pv):.4f}")
thr = float(np.quantile(np.abs(pv-0.5), 1-8/144))
n, w, ev = eval_thr(pt, thr, y[tei])
log(f"TabPFN test n={n} win={w*100:.2f}% EV={ev:+.4f} (平衡线 54.95%)")
