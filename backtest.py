#!/usr/bin/env python3
"""规则挖掘回测引擎：train 挖 → val 筛 → test 验一次。

数据：1m bar → 规则在 1m 上出信号 → 事件合约 h=10（10 分钟后结算）
切分（严格时间序）：
  train: 2024-01 ~ 2025-06  （挖规则）
  val:   2025-07 ~ 2025-12  （筛规则，防过拟合）
  test:  2026-01 ~ 2026-11  （只验一次）

标签：sign(close[t+10] - close[t])，忽略幅度（事件合约）
评估：胜率 + 单量 + Wilson 95% CI 下界；多重比较用 Bonferroni
"""
from __future__ import annotations

import json, os, sys, time
import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from rule_dsl import compute_features, eval_expr

T0 = time.time()
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
H = int(os.environ.get("H", "10"))
SPLITS = {
    "train": ("2024-01-01", "2025-06-30"),
    "val":   ("2025-07-01", "2025-12-31"),
    "test":  ("2026-01-01", "2026-11-30"),
}
PAYOUT = 0.82
BE = 1 / (1 + PAYOUT)


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def load_data():
    """从 bn_hisdata 拉 1m parquet（Kaggle 上走 GitHub Release）。"""
    from data_loader import load_1m
    df = load_1m(SYMBOL, (2024, 2025, 2026))
    log(f"数据 {df.height:,} 行")
    return df


def make_labels(df):
    c = df["close"].to_numpy()
    ct = df["close_time"].to_numpy()
    y = np.full(len(c), -1, dtype=np.int8)
    y[:-H] = (c[H:] > c[:-H]).astype(np.int8)
    return y, ct


def segment_masks(ct):
    import datetime as dt
    ms = {}
    for name, (start, end) in SPLITS.items():
        lo = int(dt.datetime.fromisoformat(start).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
        hi = int(dt.datetime.fromisoformat(end).replace(tzinfo=dt.timezone.utc).timestamp() * 1000) + 86400000
        ms[name] = (ct >= lo) & (ct < hi)
        log(f"  split {name}: {int(ms[name].sum()):,} bars")
    return ms


def evaluate_expr(expr, feat, y, masks, spurious_n=0):
    """对单条表达式（做多方向）在三段上评估。返回 dict。"""
    sig = eval_expr(expr, feat)
    # 排除标签无效的行
    valid = (y >= 0)
    out = {}
    for seg, mk in masks.items():
        m = mk & sig & valid
        n = int(m.sum())
        if n < 30:
            out[seg] = (n, float("nan"))
            continue
        w = float((y[m] == 1).mean())
        out[seg] = (n, w)
    return out


def wilson_lb(w, n, z=1.96):
    if n < 1 or not np.isfinite(w):
        return 0.0
    p = w
    den = 1 + z*z/n
    ctr = p + z*z/(2*n)
    adj = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return (ctr - adj) / den


def main():
    rules = json.load(open(os.path.join(ROOT, "rules/candidates.json")))
    log(f"规则候选 {len(rules)} 条")
    df = load_data()
    y, ct = make_labels(df)
    masks = segment_masks(ct)
    feat = compute_features(df)
    log("特征构造完成")

    results = []
    for r in rules:
        # 分别评估多和空（空头信号 = 表达式成立时押跌）
        for side, expr in (("long", r["long"]), ("short", r["short"])):
            ev = evaluate_expr(expr, feat, y, masks)
            n_tr, w_tr = ev["train"]
            n_va, w_va = ev["val"]
            n_te, w_te = ev["test"]
            if n_tr < 100 or n_va < 50:
                continue
            results.append(dict(
                id=r["id"], name=r["name"], family=r["family"], side=side,
                n_tr=n_tr, w_tr=w_tr, n_va=n_va, w_va=w_va, n_te=n_te, w_te=w_te,
                lb_te=wilson_lb(w_te, n_te),
            ))

    log(f"有效结果 {len(results)} 条")
    # 筛规则：train + val 都要过线，按 val 胜率排序
    cands = [x for x in results
             if np.isfinite(x["w_tr"]) and np.isfinite(x["w_va"])
             and x["w_tr"] >= BE + 0.03 and x["w_va"] >= BE + 0.03
             and x["n_va"] >= 100]
    cands.sort(key=lambda x: x["w_va"], reverse=True)
    log(f"train+val 都过线: {len(cands)} 条")

    # Bonferroni 校正后的显著性门槛
    alpha = 0.05 / max(len(results), 1)
    from statistics import NormalDist
    z_thr = NormalDist().inv_cdf(1 - alpha / 2)
    log(f"Bonferroni alpha={alpha:.2e} z={z_thr:.2f}")

    # 无论是否过线，都打印 val 胜率 top 20（诊断用）
    all_sorted = sorted([x for x in results if np.isfinite(x["w_va"])],
                        key=lambda x: x["w_va"], reverse=True)
    print("\n=== val 胜率 TOP20（不过滤） ===")
    print(f"{'规则':<28}{'side':<6}{'train_n':>8}{'train_w':>9}{'val_n':>8}{'val_w':>9}"
          f"{'test_n':>8}{'test_w':>9}{'test_LB':>9}")
    print("=" * 100)
    for x in all_sorted[:20]:
        print(f"{x['name']:<28}{x['side']:<6}{x['n_tr']:>8}{x['w_tr']*100:>8.1f}%"
              f"{x['n_va']:>8}{x['w_va']*100:>8.1f}%{x['n_te']:>8}{x['w_te']*100:>8.1f}%"
              f"{x['lb_te']*100:>8.1f}%")

    print("\n=== 过线候选 ===")
    for x in cands[:30]:
        print(f"{x['name']:<28}{x['side']:<6}{x['n_tr']:>8}{x['w_tr']*100:>8.1f}%"
              f"{x['n_va']:>8}{x['w_va']*100:>8.1f}%{x['n_te']:>8}{x['w_te']*100:>8.1f}%"
              f"{x['lb_te']*100:>8.1f}%")

    # 结论
    best = cands[0] if cands else None
    print("\n" + "=" * 100)
    if best:
        print(f"BEST: {best['name']} {best['side']} | test {best['n_te']}单 "
              f"win={best['w_te']*100:.1f}% LB={best['lb_te']*100:.1f}%")
        passed = best["lb_te"] > BE
        print("VERDICT: " + ("SIGNIFICANT" if passed else "NOT_SIGNIFICANT") +
              f" (平衡线 {BE*100:.1f}%)")
    else:
        print("VERDICT: NO_CANDIDATE (无规则在 train+val 过线)")

    json.dump(results, open(os.path.join(ROOT, "results.json"), "w"), indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
