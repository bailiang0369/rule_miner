#!/usr/bin/env python3
"""规则候选生成器：基于图中形态假设，参数化展开成 600+ 条规则。

图中假设：
  - 大量"涨"信号在中轨上方/附近 → close 站上中轨 + %B 中高位
  - "落袋"在上轨回落 → 但事件合约不主动平仓，所以只看出单条件
  - 横盘段连续 4/6/8 连胜 → 低波动 + 中轨附近反复做多
  - 跌破下轨才出"空" → %B 极低做空
"""
import json

rules = []
def add(name, long, short, family):
    rules.append(dict(id=len(rules), name=name, family=family,
                      long=long, short=short))

# === 族 A: 中轨附近做多（图中最密集的信号形态） ===
for pb_lo in (0.45, 0.5, 0.55):
    for pb_hi in (0.75, 0.85, 0.95):
        for slope_min in (-0.0005, 0, 0.0005):
            for up_thr in (2, 3):
                add(f"A_pb{pb_lo}_{pb_hi}_sl{slope_min}_up{up_thr}",
                    f"(bb_pb>={pb_lo})&(bb_pb<={pb_hi})&(mid_slope>={slope_min})&(up_{up_thr}>={up_thr-1})",
                    f"(bb_pb<={1-pb_hi+0.05})&(mid_slope<={-slope_min})&(dn_{up_thr}>={up_thr-1})",
                    "mid_band")

# === 族 B: 带宽收窄后的中轨突破（震荡段连胜形态） ===
for bbw_q in (0.3, 0.5, 0.7):
    for pb_thr in (0.5, 0.6, 0.7):
        for streak in (2, 3, 5):
            add(f"B_bbw{bbw_q}_pb{pb_thr}_st{streak}",
                f"(bbw_chg<{bbw_q/10:.3f})&(bb_pb>{pb_thr})&(close_up_mid>={streak})",
                f"(bbw_chg<{bbw_q/10:.3f})&(bb_pb<{1-pb_thr})&(close_dn_mid>={streak})",
                "bb_squeeze")

# === 族 C: 上轨/下轨边界 + 斜率（趋势段） ===
for pb_hi in (0.85, 0.9, 0.95):
    for slope in (0.001, 0.002, 0.003):
        for hi_n in (5, 10):
            add(f"C_pb{pb_hi}_sl{slope}_hi{hi_n}",
                f"(bb_pb>{pb_hi})&(mid_slope>{slope})&(hi_{hi_n}==1)",
                f"(bb_pb<{1-pb_hi})&(mid_slope<{-slope})&(lo_{hi_n}==1)",
                "boundary")

# === 族 D: 阳线序列 + 位置（纯 K 线形态） ===
for seq in (3, 4, 5):
    for pb_lo in (0.4, 0.5, 0.6):
        for vol_z in (0.5, 1.0):
            add(f"D_seq{seq}_pb{pb_lo}_v{vol_z}",
                f"(up_{seq}=={seq})&(bb_pb>{pb_lo})&(vol_z<{vol_z})",
                f"(dn_{seq}=={seq})&(bb_pb<{1-pb_lo})&(vol_z<{vol_z})",
                "kline_seq")

# === 族 E: 均值回归（下轨做多/上轨做空，对照组） ===
for pb in (0.05, 0.1, 0.15, 0.2):
    for slope in (-0.001, 0, 0.001):
        add(f"E_pb{pb}_sl{slope}",
            f"(bb_pb<{pb})&(mid_slope>{slope})",
            f"(bb_pb>{1-pb})&(mid_slope<{-slope})",
            "mean_revert")

print(f"生成 {len(rules)} 条规则")
with open("rules/candidates.json", "w") as f:
    json.dump(rules, f, indent=1)
from collections import Counter
print("分族:", dict(Counter(r["family"] for r in rules)))
