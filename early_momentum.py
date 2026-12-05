#!/usr/bin/env python3
"""验证 PF midprice 信号的可迁移版本：窗口开始后早期动量 → 同向开单。

核心洞察（来自 crypto_pred_arb_code/STRATEGY_SUMMARY.md:47-52）：
  PF midprice > 0.56 本质 = BTC 当前价已高于窗口 strike（起始价）一截
  → 用币安现货价直接算这个偏离，不需要预测市场盘口

策略：
  10m 窗口（事件合约 h10），strike = 窗口第一根 1m bar 的 open
  窗口开始后第 N 分钟（N=1,2,3,5,10）：price_N vs strike 偏离
  偏离 > thr → 同向开单，持有到窗口结束（结算 = close[t+10] > close[t]）
  偏离 < thr → 跳过（neutral）

对照：PF 的 [0.44,0.56] 阈值 ≈ 偏离 ±5~10%（取决于做市商定价），
      我们扫 ±0.05%/0.1%/0.2%/0.3%/0.5%

严格因果：只用窗口内前 N 分钟数据，结算用窗口最后一根 close。
"""
from __future__ import annotations

import os, sys, time
import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from data_loader import load_1m

T0 = time.time()
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
WIN = 10  # 10 分钟窗口
N_LIST = [1, 2, 3, 5]  # 入场观察点（窗口内第 N 分钟）
THRS = [0.0005, 0.001, 0.002, 0.003, 0.005]
SPLITS = {
    "train": ("2024-01-01", "2025-06-30"),
    "val":   ("2025-07-01", "2025-12-31"),
    "test":  ("2026-01-01", "2026-11-30"),
}
PAYOUT = 0.82
BE = 1/(1+PAYOUT)


def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def run():
    log(f"WIN={WIN}m N={N_LIST} THRS={THRS}")
    df = load_1m(SYMBOL, (2024, 2025, 2026))
    c = df["close"].cast(pl.Float64).to_numpy()
    o = c  # strike = 窗口第一根 1m close（与事件合约开单价一致）
    ct = df["close_time"].to_numpy()
    n = len(c)
    log(f"1m bars={n:,}")

    # 聚合成 WIN 分钟窗口：每 WIN 根 1m 为一组（按 close_time//ms 对齐）
    ms = WIN*60_000
    b = df["close_time"] // ms
    # 取每个窗口的起始 idx 和结束 idx
    groups = df.with_columns(b=b).group_by("b").agg(
        start=pl.col("close_time").first(), end=pl.col("close_time").last(),
        cnt=pl.len())
    groups = groups.sort("b")
    # 用位置索引：每 WIN 根连续 1m（过滤完整窗口）
    windows = []
    for i in range(0, n - WIN + 1, WIN):
        windows.append(i)
    log(f"完整窗口 {len(windows):,}")

    import datetime as dt
    masks_ct = {}
    for k,(s,e) in SPLITS.items():
        lo = int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
        hi = int(dt.datetime.fromisoformat(e).replace(tzinfo=dt.timezone.utc).timestamp()*1000)+86400000
        masks_ct[k] = (lo, hi)

    print("\n" + "=" * 92)
    print(f"{'N':>3}{'阈值':>8}{'段':>6}{'n':>8}{'win':>9}{'EV':>9}")
    print("=" * 92)
    for N in N_LIST:
        for thr in THRS:
            stats = {k: dict(n=0, w=0) for k in SPLITS}
            for wi in windows:
                if wi + WIN > n: continue
                strike = o[wi]  # 窗口第一根 open = 用于计算「早期偏离」的参考价（因果可读）
                anchor = c[wi + N - 1]  # 开单时刻价格 = 事件合约锚定价
                settle = c[wi + WIN - 1]  # 窗口最后收盘 = 结算价
                if strike <= 0 or anchor <= 0: continue
                dev = (anchor - strike) / strike  # 早期动量（只用窗口内已发生的数据）
                if abs(dev) < thr: continue
                direction = 1 if dev > 0 else 0
                # 事件合约结算：结算价 vs 开单锚定价（不是窗口起始价！）
                win = int((settle > anchor) == (direction == 1))
                wct = ct[wi]
                for seg,(lo,hi) in masks_ct.items():
                    if lo <= wct < hi:
                        stats[seg]["n"] += 1
                        stats[seg]["w"] += win
                        break
            va = stats["val"]; te = stats["test"]
            if va["n"] < 30 or te["n"] < 30: continue
            vw = va["w"]/va["n"]; tw = te["w"]/te["n"]
            ev = PAYOUT*tw-(1-tw)
            print(f"{N:>3}{thr*100:>7.2f}%{'val':>6}{va['n']:>8}{vw*100:>8.1f}%{'':>9}")
            print(f"{'':>3}{'':>8}{'test':>6}{te['n']:>8}{tw*100:>8.1f}%{ev:>+9.4f}")
    print("=" * 92)
    print(f"平衡线 {BE*100:.2f}%")
    log("DONE")


if __name__ == "__main__":
    run()
