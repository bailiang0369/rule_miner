#!/usr/bin/env python3
"""真正的空白：49 列 lg_ 特征构成 (T,49) 序列 → TCN/Transformer。

之前深度实验都用原始 K 线 4-8 通道，这个是真正 49 列手工特征的时间序列。
已预见的反驳：订单簿 TCN 曾发现「滚动特征已吸收时序，加窗口无增量」——
但那是 150 列 ob 特征，这次是 49 列 lg_ + 不同 loss/注意力，值得验证。

两种头部：
  A 全样本 BCE（对照）
  B 极端样本加权：只用 |s| 大的 thr 段样本加权（模拟现役 thr 思路）
  C TopK loss：batch 内只优化最极端的样本

env: SEQ=32 EPOCHS=20 D=48
"""
from __future__ import annotations

import os, sys, time
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from data_loader import load_1m

def kl_build(df):
    """内联 kline_long.build 的 49 列 lg_ 特征（不依赖 bn_bt）。"""
    cols = df.columns
    c = pl.col("close").cast(pl.Float64)
    r1 = (c / c.shift(1)).log() * 1e4
    e = []
    for k in (5, 15, 30, 60, 120, 240, 480, 1440):
        e.append(((c / c.shift(k)).log() * 1e4).alias(f"lg_ret{k}"))
    for n in (15, 60, 240, 1440):
        ma = c.rolling_mean(n, min_samples=max(2, n//2))
        e.append(((c/ma-1)*1e4).alias(f"lg_madev{n}"))
        e.append(((ma/ma.shift(n)-1)*1e4).alias(f"lg_maslope{n}"))
        e.append(r1.rolling_std(n, min_samples=max(3, n//2)).alias(f"lg_rv{n}"))
    vm = pl.col("volume").cast(pl.Float64).rolling_mean(1440, min_samples=720)
    vs = pl.col("volume").cast(pl.Float64).rolling_std(1440, min_samples=720)
    vz = (pl.col("volume").cast(pl.Float64) - vm)/(vs+1e-9)
    e += [vz.alias("lg_volz"), (pl.col("volume").cast(pl.Float64)/(vm+1e-9)).alias("lg_volratio"),
          (r1.sign()*vz).rolling_mean(60, min_samples=30).alias("lg_volprice_60")]
    tb = pl.col("um_buy_vol").cast(pl.Float64)/(pl.col("volume").cast(pl.Float64)+1e-9) if "um_buy_vol" in cols else pl.col("volume").cast(pl.Float64)*0
    e.append(tb.alias("lg_taker"))
    for n in (15, 60, 240):
        e.append(tb.rolling_mean(n, min_samples=max(2, n//2)).alias(f"lg_taker{n}"))
    for n in (60, 240, 1440):
        lo = c.rolling_min(n, min_samples=max(2, n//2)); hi = c.rolling_max(n, min_samples=max(2, n//2))
        e.append(((c-lo)/(hi-lo+1e-9)).alias(f"lg_pos{n}"))
    ar = r1.abs()
    for n in (60, 240):
        e.append((r1.rolling_sum(n).abs()/(ar.rolling_sum(n)+1e-9)).alias(f"lg_er{n}"))
    ct = pl.col("close_time")
    hour = ((ct//3_600_000)%24).cast(pl.Float64); dow = ((ct//86_400_000)%7).cast(pl.Float64)
    e += [(hour*(2*np.pi/24)).sin().alias("lg_hour_sin"), (hour*(2*np.pi/24)).cos().alias("lg_hour_cos"),
          (dow*(2*np.pi/7)).sin().alias("lg_dow_sin"), (dow*(2*np.pi/7)).cos().alias("lg_dow_cos"),
          (((ct//60_000)%1440)%480).cast(pl.Float64).alias("lg_funding_phase")]
    if "spot_close" in cols:
        basis = (c/pl.col("spot_close").cast(pl.Float64)-1)*1e4
        e += [basis.alias("lg_basis"), (basis-basis.shift(60)).alias("lg_basis_chg60"),
              basis.rolling_mean(60, min_samples=30).alias("lg_basis_ma60")]
    out = df.with_columns(e)
    e2 = []
    for n in (15, 60, 240, 1440):
        if f"lg_rv{n}" in out.columns:
            e2.append((pl.col(f"lg_ret{n}")/(pl.col(f"lg_rv{n}")+1e-9)).alias(f"lg_zret{n}"))
    for a_, b_ in ((15,60),(60,240),(240,1440)):
        e2.append((pl.col(f"lg_rv{a_}")/(pl.col(f"lg_rv{b_}")+1e-9)).alias(f"lg_rvr{a_}_{b_}"))
    out = out.with_columns(e2)
    # flow 特征（h10_signal.add_flow 内联）
    need = ("um_buy_vol", "um_sell_vol", "spot_buy_vol", "spot_sell_vol")
    if all(x in out.columns for x in need):
        um = ((pl.col("um_buy_vol")-pl.col("um_sell_vol"))/(pl.col("um_buy_vol")+pl.col("um_sell_vol")+1e-9))
        sp = ((pl.col("spot_buy_vol")-pl.col("spot_sell_vol"))/(pl.col("spot_buy_vol")+pl.col("spot_sell_vol")+1e-9))
        ef = [um.alias("lg_flow_um"), sp.alias("lg_flow_spot"), (um-sp).alias("lg_flow_div")]
        for n in (15, 60):
            ef += [um.rolling_mean(n, min_samples=max(2,n//2)).alias(f"lg_flow_um{n}"),
                   (um-sp).rolling_mean(n, min_samples=max(2,n//2)).alias(f"lg_flow_div{n}"),
                   (um-sp).rolling_std(n, min_samples=max(2,n//2)).alias(f"lg_flow_divstd{n}")]
        out = out.with_columns(ef)
    feats = [x for x in out.columns if x.startswith("lg_")]
    return out, feats

T0 = time.time()
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
BAR = 10
SEQ = int(os.environ.get("SEQ", "32"))
EPOCHS = int(os.environ.get("EPOCHS", "20"))
D = int(os.environ.get("D", "48"))
BATCH = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPLITS = {
    "train": ("2024-01-01", "2025-06-30"),
    "val":   ("2025-07-01", "2025-12-31"),
    "test":  ("2026-01-01", "2026-11-30"),
}
PAYOUT = 0.82
BE = 1 / (1 + PAYOUT)
TPD = 8
BARS_PER_DAY = 144


def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def build_featseq():
    """1m → 49列 lg_ 特征(1m) → 聚合成 10m bar（取每 10 根最后一根的特征）→ (T,49) 序列。"""
    df = load_1m(SYMBOL, (2024, 2025, 2026), full=True)
    log(f"1m {df.height:,} 行 cols={df.columns}")
    out, feats = kl_build(df)
    out = out.select(["close_time"] + feats)
    ms = BAR * 60_000
    # 每 10m 桶取最后一根的 49 列特征值
    exprs = [pl.col(f).last().alias(f) for f in feats]
    bars = (out.with_columns(b=pl.col("close_time") // ms)
            .group_by("b").agg(exprs + [pl.col("close_time").last().alias("ct")])
            .sort("b"))
    X = bars.select(feats).to_numpy().astype(np.float32)
    ct = bars["ct"].to_numpy()
    # 标签用 10m close
    c1m = df["close"].cast(pl.Float64).to_numpy()
    ct1m = df["close_time"].to_numpy()
    c10 = bars  # 已有 ct，但没有 close 列；重新取
    close10 = (df.with_columns(b=pl.col("close_time") // ms)
               .group_by("b").agg(pl.col("close").last().alias("c"), pl.col("close_time").last().alias("ct"))
               .sort("b")["c"].to_numpy())
    y = np.full(len(close10), -1, dtype=np.int8)
    y[:-1] = (close10[1:] > close10[:-1]).astype(np.int8)
    log(f"49列特征序列 {X.shape}, y {y.shape}")
    return X, y, ct


def make_seqs(X, y, ct, SEQ):
    n = len(y)
    Xs = np.zeros((n, SEQ, X.shape[1]), np.float32)
    for i in range(SEQ, n):
        Xs[i] = X[i-SEQ+1:i+1]  # 含当前 bar
    return Xs


class TCN(nn.Module):
    def __init__(self, nf, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(nf, d, 3, padding=1), nn.BatchNorm1d(d), nn.ReLU(),
            nn.Conv1d(d, d, 3, padding=2, dilation=2), nn.BatchNorm1d(d), nn.ReLU(),
            nn.Conv1d(d, d, 3, padding=4, dilation=4), nn.BatchNorm1d(d), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(d, 1))
    def forward(self, x):
        return self.net(x.permute(0, 2, 1)).squeeze(-1)


class Transformer(nn.Module):
    def __init__(self, nf, d):
        super().__init__()
        self.embed = nn.Linear(nf, d)
        enc = nn.TransformerEncoderLayer(d, 4, d*2, 0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, 2)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Linear(d, 1)
    def forward(self, x):
        h = self.enc(self.embed(x))
        h = self.pool(h.transpose(1, 2)).squeeze(-1)
        return self.head(h).squeeze(-1)


def train(model, X, y, Xv, yv, loss_name, epochs):
    # 标准化（先清 NaN/Inf）
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Xv = np.nan_to_num(Xv, nan=0.0, posinf=0.0, neginf=0.0)
    mu = X.reshape(-1, X.shape[-1]).mean(0)
    sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    Xn = np.clip((X - mu) / sd, -5, 5)
    Xvn = np.clip((Xv - mu) / sd, -5, 5)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xn), torch.from_numpy(y.astype(np.float32))),
                        batch_size=BATCH, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    from sklearn.metrics import roc_auc_score
    best = -1; best_state = None; best_ep = 0
    log(f"train正类率={y.mean():.3f} val正类率={yv.mean():.3f}")
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            ce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
            if loss_name == "BCE":
                loss = ce.mean()
            elif loss_name == "TopK":
                conf = (logits.detach() - 0.5).abs()
                k = max(1, int(len(conf) * 0.2))
                loss = ce[torch.topk(conf, k).indices].mean()
            opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.cat([model(torch.from_numpy(Xvn[i:i+2048]).to(DEVICE)).cpu()
                           for i in range(0, len(Xvn), 2048)]).numpy()
        w = float((((p > 0) == (yv > 0.5))).mean())
        auc = roc_auc_score(yv, p) if len(np.unique(yv)) > 1 else 0.5
        if auc > best:
            best = auc; best_ep = ep + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        log(f"  ep{ep+1} val_win={w*100:.2f}% val_auc={auc:.4f}")
        if ep + 1 - best_ep >= 8: break
    model.load_state_dict(best_state)
    return model, mu, sd


def predict(model, X, mu, sd):
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Xn = np.clip((X - mu) / sd, -5, 5)
    model.eval()
    with torch.no_grad():
        p = torch.cat([model(torch.from_numpy(Xn[i:i+2048]).to(DEVICE)).cpu()
                       for i in range(0, len(Xn), 2048)]).numpy()
    return 1 / (1 + np.exp(-p))


def eval_thr(p, thr, y):
    sig = np.abs(p - 0.5) >= thr
    if sig.sum() < 30: return 0, float("nan"), float("nan")
    d = (p[sig] > 0.5).astype(np.int8)
    w = float((d == y[sig]).mean())
    return int(sig.sum()), w, PAYOUT*w-(1-w)


def run():
    log(f"SEQ={SEQ} D={D} EPOCHS={EPOCHS} DEVICE={DEVICE}")
    X, y, ct = build_featseq()
    Xs = make_seqs(X, y, ct, SEQ)
    import datetime as dt
    masks = {}
    for k, (s, e) in SPLITS.items():
        lo = int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()*1000)
        hi = int(dt.datetime.fromisoformat(e).replace(tzinfo=dt.timezone.utc).timestamp()*1000)+86400000
        masks[k] = (ct >= lo) & (ct < hi)
    tr, va, te = masks["train"], masks["val"], masks["test"]
    tr_i = np.where(tr & (y >= 0) & np.isfinite(Xs[:, 0, 0]))[0]
    va_i = np.where(va & (y >= 0) & np.isfinite(Xs[:, 0, 0]))[0]
    te_i = np.where(te & (y >= 0) & np.isfinite(Xs[:, 0, 0]))[0]
    log(f"tr={len(tr_i)} va={len(va_i)} te={len(te_i)}")

    results = []
    for mname, mcls in (("TCN", TCN), ("Transformer", Transformer)):
        for loss_name in ("BCE", "TopK"):
            torch.manual_seed(42)
            model = mcls(X.shape[1], D).to(DEVICE)
            model, mu, sd = train(model, Xs[tr_i], y[tr_i], Xs[va_i], y[va_i], loss_name, EPOCHS)
            pv = predict(model, Xs[va_i], mu, sd)
            pt = predict(model, Xs[te_i], mu, sd)
            thr = float(np.quantile(np.abs(pv-0.5), 1-TPD/BARS_PER_DAY))
            log(f"{mname}/{loss_name} p分布: val |p-.5| med={np.median(np.abs(pv-.5)):.5f} "
                f"max={np.max(np.abs(pv-.5)):.5f} | test med={np.median(np.abs(pt-.5)):.5f} "
                f"max={np.max(np.abs(pt-.5)):.5f} thr={thr:.5f} "
                f"test>thr={int((np.abs(pt-.5)>=thr).sum())}")
            n, w, ev = eval_thr(pt, thr, y[te_i])
            results.append((mname, loss_name, n, w, ev))
            log(f"{mname}/{loss_name}: test n={n} win={w*100:.2f}% EV={ev:+.4f}")

    print("\n" + "=" * 75)
    print(f"{'模型':<14}{'Loss':<9}{'test_n':>9}{'win':>10}{'EV':>10}")
    print("=" * 75)
    for m, ln, n, w, ev in sorted(results, key=lambda r: -r[3]):
        print(f"{m:<14}{ln:<9}{n:>9}{w*100:>9.2f}%{ev:>+10.4f}")
    print("=" * 75)
    print(f"平衡线 {BE*100:.2f}% | 现役 LGBM 基线 63.32%")
    log("DONE")


if __name__ == "__main__":
    run()
