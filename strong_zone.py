#!/usr/bin/env python3
"""复刻直播博主的「强势区连续同向做单」——之前一直没认真测的方法。

核心区别（和之前所有实验不同）：
  不是每根 bar 独立预测方向，而是：
  1) 检测「强势区」进入（因果条件）
  2) 区内每根 10m bar 开同向事件合约（连续开单）
  3) 直到反向条件/最大持有根数退出
  4) 统计区内所有单的胜率（合约口径 close[t+1]>close[t]）

强势区定义（多个变体，纯因果）：
  Z1: 连续 K 根同向 K 线
  Z2: close 突破过去 N 根最高/最低
  Z3: 连续 K 根站在 MA 上/下 + 实体放大
  Z4: 布林带沿上轨/下轨走 + 带宽扩张

env: BAR=10 MAXHOLD=10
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
BAR = int(os.environ.get("BAR", "10"))
MAXHOLD = int(os.environ.get("MAXHOLD", "10"))
SPLITS = {
    "train": ("2024-01-01", "2025-06-30"),
    "val":   ("2025-07-01", "2025-12-31"),
    "test":  ("2026-01-01", "2026-11-30"),
}
PAYOUT = 0.82
BE = 1 / (1 + PAYOUT)


def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def streaks(x):
    """连续同向计数，返回 up_run/down_run。"""
    n = len(x); up = np.zeros(n, int); dn = np.zeros(n, int)
    for i in range(1, n):
        up[i] = up[i-1] + 1 if x[i] > 0 else 0
        dn[i] = dn[i-1] + 1 if x[i] < 0 else 0
    return up, dn


def zone_signals(o, c, h, l, vol):
    """返回 dict: zone_name -> (entry_long bool, entry_short bool, exit bool)。"""
    n = len(c)
    ret = np.r_[0.0, np.diff(c)]
    up_run, dn_run = streaks(ret)
    ma20 = pl.Series(c).rolling_mean(20).to_numpy()
    hh = pl.Series(c).rolling_max(20).to_numpy()
    ll = pl.Series(c).rolling_min(20).to_numpy()
    body = np.abs(c - o) / np.clip(o, 1e-12, None)
    vma = pl.Series(vol).rolling_mean(20).to_numpy()

    zones = {}
    # Z1: 连续 K 根同向
    for K in (2, 3, 4):
        entry_l = up_run >= K
        entry_s = dn_run >= K
        # 退出：出现反向根
        exit_l = ret < 0
        exit_s = ret > 0
        zones[f"Z1_K{K}"] = (entry_l, entry_s, exit_l, exit_s)
    # Z2: 突破过去 N 根高低
    for N in (10, 20):
        entry_l = c > np.r_[np.full(N, np.nan), hh[:-N]]
        entry_s = c < np.r_[np.full(N, np.nan), ll[:-N]]
        zones[f"Z2_N{N}"] = (entry_l, entry_s, c < ma20, c > ma20)
    # Z3: 站 MA 上/下 + 放量
    entry_l = (c > ma20) & (up_run >= 2) & (vol > 1.3 * vma)
    entry_s = (c < ma20) & (dn_run >= 2) & (vol > 1.3 * vma)
    zones["Z3_MAvol"] = (entry_l, entry_s, c < ma20, c > ma20)
    # Z4: 大实体顺势
    entry_l = (c > o) & (body > 0.003) & (up_run >= 2)
    entry_s = (c < o) & (body > 0.003) & (dn_run >= 2)
    zones["Z4_body"] = (entry_l, entry_s, c < o, c > o)
    return zones


def simulate_zone(entry, exit_sig, direction, ct, y, mask):
    """在强势区内连续开单：区内每根 bar 开 direction 向单，直到 exit 或 MAXHOLD。
    返回所有开单的 (idx, win)。"""
    n = len(ct)
    trades = []
    i = 0
    while i < n:
        if not mask[i] or not entry[i]:
            i += 1
            continue
        d = direction  # 常量方向（进入强势区时确定）
        hold = 0
        j = i
        while j < n and mask[j] and hold < MAXHOLD:
            trades.append((j, int(d == y[j])))
            hold += 1
            if exit_sig[j] and j > i:  # 退出信号（至少持有一根）
                break
            j += 1
        i = j if j > i else i + 1
    return trades


def stats(trades):
    if not trades: return 0, float("nan"), float("nan"), 0
    wins = sum(w for _, w in trades)
    n = len(trades)
    winrate = wins / n
    ev = PAYOUT * winrate - (1 - winrate)
    # 最长连亏
    streak = best = 0
    for _, w in trades:
        if w: streak = 0
        else:
            streak += 1; best = max(best, streak)
    return n, winrate, ev, best


def run():
    log(f"BAR={BAR}m MAXHOLD={MAXHOLD}")
    df = load_1m(SYMBOL, (2024, 2025, 2026))
    ms = BAR * 60_000
    bars = (df.with_columns(b=pl.col("close_time") // ms)
            .group_by("b").agg(ct=pl.col("close_time").last(),
                               o=pl.col("close").first(), h=pl.col("high").max(),
                               l=pl.col("low").min(), c=pl.col("close").last(),
                               volume=pl.col("volume").sum(), cnt=pl.len())
            .sort("b").filter(pl.col("cnt") >= BAR * 0.8))
    o = bars["o"].to_numpy(); c = bars["c"].to_numpy(); h = bars["h"].to_numpy()
    l = bars["l"].to_numpy(); v = bars["volume"].to_numpy(); ct = bars["ct"].to_numpy()
    n = len(c)
    y = np.full(n, -1, dtype=np.int8)
    y[:-1] = (c[1:] > c[:-1]).astype(np.int8)
    log(f"bars={n}")

    import datetime as dt
    masks = {}
    for k, (s, e) in SPLITS.items():
        lo = int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
        hi = int(dt.datetime.fromisoformat(e).replace(tzinfo=dt.timezone.utc).timestamp()*1000) + 86400000
        masks[k] = (ct >= lo) & (ct < hi)
    zones = zone_signals(o, c, h, l, v)

    print("\n" + "=" * 100)
    print(f"{'强势区':<12}{'方向':<6}{'val_n':>8}{'val_win':>9}{'test_n':>8}{'test_win':>10}"
          f"{'EV':>9}{'最长连亏':>10}")
    print("=" * 100)
    for zname, (el, es, xl, xs) in zones.items():
        for d, entry, exit_sig in ((1, el, xl), (0, es, xs)):
            # val 统计
            tv = simulate_zone(entry, exit_sig, d, ct, y, masks["val"])
            nv, wv, _, _ = stats(tv)
            # test 统计
            tt = simulate_zone(entry, exit_sig, d, ct, y, masks["test"])
            nt, wt, evt, maxloss = stats(tt)
            print(f"{zname:<12}{'多' if d else '空':<6}{nv:>8}{wv*100:>8.1f}%"
                  f"{nt:>8}{wt*100:>9.1f}%{evt:>+9.4f}{maxloss:>10}")
    print("=" * 100)
    print(f"平衡线 {BE*100:.2f}%")
    log("DONE")


if __name__ == "__main__":
    run()
