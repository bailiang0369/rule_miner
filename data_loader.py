#!/usr/bin/env python3
"""独立数据下载：GitHub Release vision-base 1m klines，不依赖 bn_bt。"""
import os, time, requests
import polars as pl

REPO = "bailiang0369/bn_hisdata"
TAG = "vision-base"
CACHE = "/tmp/kdtrend"
ASSETS = None


def fetch(name: str) -> str:
    global ASSETS
    os.makedirs(CACHE, exist_ok=True)
    dst = os.path.join(CACHE, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 1e6:
        return dst
    if ASSETS is None:
        j = requests.get(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}", timeout=60).json()
        ASSETS = {a["name"]: a for a in j["assets"]}
    a = ASSETS[name]
    h = {"Accept": "application/octet-stream"}
    if os.environ.get("GH_TOKEN"):
        h["Authorization"] = f"Bearer {os.environ['GH_TOKEN']}"
    url = f"https://api.github.com/repos/{REPO}/releases/assets/{a['id']}"
    part = dst + ".part"
    for attempt in range(1, 9):
        done = os.path.getsize(part) if os.path.exists(part) else 0
        if done >= a["size"]:
            break
        try:
            r = requests.get(url, headers={**h, "Range": f"bytes={done}-"}, timeout=120)
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code}")
            with open(part, "ab") as f:
                f.write(r.content)
        except Exception as e:
            print(f"  [dl] {name} attempt {attempt}: {e}", flush=True)
            time.sleep(2 ** min(attempt, 4))
    os.replace(part, dst)
    return dst


def load_1m(symbol="BTCUSDT", years=(2024, 2025, 2026), full=False):
    frames = []
    for y in years:
        p = fetch(f"{symbol}_1m_klines_{y}.parquet")
        d = pl.read_parquet(p)
        if "volume" not in d.columns:
            d = d.with_columns((pl.col("um_buy_vol") + pl.col("um_sell_vol")).alias("volume"))
        if full:
            cols = [c for c in ("close_time", "high", "low", "close", "volume",
                                "um_buy_vol", "um_sell_vol", "spot_buy_vol", "spot_sell_vol",
                                "spot_close") if c in d.columns]
            frames.append(d.select(cols))
        else:
            frames.append(d.select("close_time", "high", "low", "close", "volume"))
    return pl.concat(frames, how="vertical_relaxed").sort("close_time").unique(subset=["close_time"], keep="last")
