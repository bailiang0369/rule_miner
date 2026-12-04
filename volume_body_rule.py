#!/usr/bin/env python3
"""复刻 GitHub 高胜率规则：放量 + 大实体 → 跟方向。

来源：AGI-Super-Team 回测存档（2026-09-02）
  R2: 放量≥2x + 实体≥0.5% → 15min 内先到 +1% 的比率 71.4%（987 次，前后5天差<2pp）

移植到事件合约：
  10m bar，信号 = vol_ratio[t]>=VR 且 body[t]>=BODY 且方向=sign(close[t]-open[t])
  标签 = close[t+1] > close[t]（h10 合约结算口径）
  参数在 val 段扫，test 段只验选出的参数一次

env: BAR=10 VRS=1.5,2,2.5 BODYS=0.003,0.005,0.008 H=1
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
H = int(os.environ.get("H", "1"))
VRS = [float(x) for x in os.environ.get("VRS", "1.5,2,2.5").split(",")]
BODYS = [float(x) for x in os.environ.get("BODYS", "0.003,0.005,0.008").split(",")]
VW = 20  # 成交量均值窗口
SPLITS = {
    "train": ("2024-01-01", "2025-06-30"),
    "val":   ("2025-07-01", "2025-12-31"),
    "test":  ("2026-01-01", "2026-11-30"),
}
PAYOUT = 0.82
BE = 1 / (1 + PAYOUT)


def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def stats(sig, direction, y, ct):
    n = int(sig.sum())
    if n < 10:
        return dict(n=n, win=float("nan"), ev=float("nan"), perday=0, mw=float("nan"))
    w = float((direction[sig] == y[sig]).mean())
    ev = PAYOUT * w - (1 - w)
    days = len(np.unique(ct // 86400000))
    months = pl.Series(ct[sig]).cast(pl.Datetime("ms")).dt.strftime("%Y-%m").to_numpy()
    mw = {m: float((direction[sig][months==m] == y[sig][months==m]).mean())
          for m in np.unique(months) if (months==m).sum()>=10}
    return dict(n=n, win=w, ev=ev, perday=n/max(days,1), mw=min(mw.values()) if mw else float("nan"))


def run():
    log(f"BAR={BAR}m H={H} VRS={VRS} BODYS={BODYS} VW={VW}")
    df = load_1m(SYMBOL, (2024, 2025, 2026))
    ms = BAR * 60_000
    bars = (df.with_columns(b=pl.col("close_time") // ms)
            .group_by("b").agg(ct=pl.col("close_time").last(),
                               o=pl.col("close").first(), h=pl.col("high").max(),
                               l=pl.col("low").min(), c=pl.col("close").last(),
                               volume=pl.col("volume").sum(), cnt=pl.len())
            .sort("b").filter(pl.col("cnt") >= BAR * 0.8))
    o = bars["o"].to_numpy(); c = bars["c"].to_numpy(); v = bars["volume"].to_numpy()
    ct = bars["ct"].to_numpy(); n = len(c)
    log(f"bars={n}")

    y = np.full(n, -1, dtype=np.int8)
    y[:-H] = (c[H:] > c[:-H]).astype(np.int8)
    body = np.abs(c - o) / np.clip(o, 1e-12, None)
    direction = (c > o).astype(np.int8)
    vma = pl.Series(v).rolling_mean(VW).to_numpy()
    vol_ratio = v / np.clip(vma, 1e-12, None)

    import datetime as dt
    masks = {}
    for k, (s, e) in SPLITS.items():
        lo = int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
        hi = int(dt.datetime.fromisoformat(e).replace(tzinfo=dt.timezone.utc).timestamp()*1000) + 86400000
        masks[k] = (ct >= lo) & (ct < hi)
    tr, va, te = masks["train"], masks["val"], masks["test"]

    # val 扫参数，按「win 且单量足够」选
    rows = []
    for vr in VRS:
        for bd in BODYS:
            sig = np.isfinite(vol_ratio) & (vol_ratio >= vr) & (body >= bd) & (y >= 0)
            sv = stats(sig & va, direction, y, ct)
            st = stats(sig & te, direction, y, ct)  # 仅诊断，不用于选参
            rows.append((vr, bd, sv, st))
            log(f"VR={vr} BODY={bd}: val n={sv['n']} win={sv['win']*100:.1f}% "
                f"({sv['perday']:.1f}/天) | test n={st['n']} win={st['win']*100:.1f}% EV={st['ev']:+.4f}")

    # 选参：val 上单量 >= 200 且 win 最高
    valid = [r for r in rows if r[2]["n"] >= 200 and np.isfinite(r[2]["win"])]
    best = max(valid, key=lambda r: r[2]["win"]) if valid else max(rows, key=lambda r: r[2]["win"])
    vr, bd, sv, st = best
    print("\n" + "=" * 88)
    print(f"{'VR':>5}{'BODY':>7}{'val_n':>8}{'val_win':>9}{'/天':>7}"
          f"{'test_n':>8}{'test_win':>10}{'EV':>9}{'月最差':>9}")
    print("=" * 88)
    for vr_, bd_, sv_, st_ in sorted(rows, key=lambda r: -r[2]["win"]):
        print(f"{vr_:>5.1f}{bd_*100:>6.1f}%{sv_['n']:>8}{sv_['win']*100:>8.1f}%"
              f"{sv_['perday']:>7.1f}{st_['n']:>8}{st_['win']*100:>9.1f}%"
              f"{st_['ev']:>+9.4f}{st_['mw']*100:>8.1f}%")
    print("=" * 88)
    print(f"VAL 选定: VR={vr} BODY={bd} (val win={sv['win']*100:.1f}%, n={sv['n']})")
    print(f"TEST 验证: win={st['win']*100:.2f}% n={st['n']} EV={st['ev']:+.4f} "
          f"月最差={st['mw']*100:.1f}% (平衡线 {BE*100:.2f}%)")
    print("VERDICT: " + ("ABOVE_BE" if st['win'] > BE else "BELOW_BE"))
    log("DONE")


if __name__ == "__main__":
    run()
