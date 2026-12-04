#!/usr/bin/env python3
"""规则 DSL：用字符串表达式描述布林带+形态组合，向量化计算信号。

每条规则 = (name, long_expr, short_expr, freq)
  - long_expr/short_expr: Python 表达式，变量是预计算的 numpy 数组
  - 表达式求值为 bool 数组（条件成立的 bar），框架取 signal = 1（多）/ -1（空）
  - freq: 'every'（每根满足条件都出单）或 'state'（状态机：进入条件后连续出单直到退出）

可用变量（全部因果，t 时刻只含 <=t 的数据）：
  bb_pb       : %B = (close - lower)/(upper - lower), 0~1
  bbw         : 带宽比 = (upper-lower)/middle
  bbw_chg     : bbw 相对 20 根前的变化率
  mid_slope   : 中轨 20 根斜率 (mid[t]/mid[t-20]-1)
  close_ma20  : close / ma20 - 1
  ret1        : 1 根收益 bp
  up_n        : 最近 n 根阳线数（n=3,5,10）
  dn_n        : 最近 n 根阴线数
  close_up_mid: 连续收在中轨上方的根数
  close_dn_mid: 连续收在中轨下方的根数
  hi_n        : close 是否最近 n 根最高
  lo_n        : close 是否最近 n 根最低
  vol_z       : 成交量 z-score（20根）
"""
from __future__ import annotations

import numpy as np
import polars as pl


def compute_features(df: pl.DataFrame, bb_n=20, bb_k=2.0) -> dict:
    """从 1m OHLCV DF 计算所有 DSL 变量，返回 numpy dict。"""
    c = df["close"].cast(pl.Float64).to_numpy()
    h = df["high"].cast(pl.Float64).to_numpy()
    l = df["low"].cast(pl.Float64).to_numpy()
    v = df["volume"].cast(pl.Float64).to_numpy() if "volume" in df.columns else np.ones(len(c))
    n = len(c)

    mid = pl.Series(c).rolling_mean(bb_n).to_numpy()
    std = pl.Series(c).rolling_std(bb_n).to_numpy()
    up, lo = mid + bb_k * std, mid - bb_k * std
    span = np.clip(up - lo, 1e-12, None)
    pb = (c - lo) / span
    bbw = span / np.clip(mid, 1e-12, None)
    bbw_chg = np.r_[np.full(20, np.nan), bbw[20:] / np.clip(bbw[:-20], 1e-12, None) - 1]
    mid_slope = np.r_[np.full(20, np.nan), mid[20:] / np.clip(mid[:-20], 1e-12, None) - 1]
    close_ma20 = c / np.clip(mid, 1e-12, None) - 1
    ret1 = np.r_[0.0, c[1:] / np.clip(c[:-1], 1e-12, None) - 1]

    is_up = (ret1 > 0).astype(np.int32)
    is_dn = (ret1 < 0).astype(np.int32)
    feat = dict(
        close=c, high=h, low=l, volume=v,
        bb_pb=pb, bbw=bbw, bbw_chg=bbw_chg, mid_slope=mid_slope,
        close_ma20=close_ma20, ret1=ret1,
        bb_upper=up, bb_lower=lo, bb_mid=mid,
    )
    for k in (2, 3, 4, 5, 10, 20):
        feat[f"up_{k}"] = pl.Series(is_up).rolling_sum(k).to_numpy()
        feat[f"dn_{k}"] = pl.Series(is_dn).rolling_sum(k).to_numpy()
    # 连续收在中轨上/下
    above = (c > mid).astype(np.int32)
    below = (c < mid).astype(np.int32)
    feat["close_up_mid"] = _streak(above)
    feat["close_dn_mid"] = _streak(below)
    for k in (5, 10, 20):
        feat[f"hi_{k}"] = (c == pl.Series(c).rolling_max(k).to_numpy()).astype(np.int8)
        feat[f"lo_{k}"] = (c == pl.Series(c).rolling_min(k).to_numpy()).astype(np.int8)
    vm = pl.Series(v).rolling_mean(20).to_numpy()
    vs = pl.Series(v).rolling_std(20).to_numpy()
    feat["vol_z"] = (v - vm) / np.clip(vs, 1e-12, None)
    return feat


def _streak(x: np.ndarray) -> np.ndarray:
    """连续为 1 的根数（重置为 0）。"""
    out = np.zeros(len(x), dtype=np.int32)
    run = 0
    for i, val in enumerate(x):
        run = run + 1 if val else 0
        out[i] = run
    return out


def eval_expr(expr: str, feat: dict) -> np.ndarray:
    """安全求值表达式为 bool 数组。只允许 feat 里的变量名和 numpy 函数。"""
    allowed = {"np": np, **feat}
    try:
        r = eval(expr, {"__builtins__": {}}, allowed)
        return np.asarray(r, dtype=bool)
    except Exception:
        return np.zeros(len(next(iter(feat.values()))), dtype=bool)


def signals_from_rule(rule: dict, feat: dict, mode: str = "every") -> tuple[np.ndarray, np.ndarray]:
    """返回 (long_signal, short_signal) bool 数组。mode='state' 时尚未实现，返回 every。"""
    le = eval_expr(rule["long"], feat)
    se = eval_expr(rule["short"], feat)
    return le, se
