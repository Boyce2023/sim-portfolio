#!/opt/homebrew/bin/python3.13
"""Build full A-share Microcap-Beta vs 212-Sector-Excess-Correlation driver table.

Outputs (shared by astock / astock2 / astock3 / research):
  1. sim-portfolio/data/mainline_master/stock_microcap_vs_sector_driver_latest.parquet
  2. sim-portfolio/data/mainline_master/microcap_sector_agnostic_pool.json
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from infra.common_ops import atomic_write_json

L3_PATH = REPO / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
PQ_PATH = REPO / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
OUT_PQ = REPO / "sim-portfolio/data/mainline_master/stock_microcap_vs_sector_driver_latest.parquet"
OUT_JSON = REPO / "sim-portfolio/data/mainline_master/microcap_sector_agnostic_pool.json"


def _corr_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a0 = a - np.nanmean(a, axis=1, keepdims=True)
    b0 = b - np.nanmean(b, axis=1, keepdims=True)
    an = np.where(np.isnan(a0), 0.0, a0)
    bn = np.where(np.isnan(b0), 0.0, b0)
    denom = np.linalg.norm(an, axis=1, keepdims=True) * np.linalg.norm(bn, axis=1, keepdims=True).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 1e-12, (an @ bn.T) / denom, np.nan)


def main() -> int:
    l3 = json.loads(L3_PATH.read_text(encoding="utf-8"))
    df = pd.read_parquet(PQ_PATH, columns=["ticker", "date", "high", "low", "close", "adj_close", "amount", "oshare"])
    df["code6"] = df["ticker"].astype(str).str.slice(0, 6)
    dates = sorted(df["date"].unique())[-260:]
    df = df[df["date"].isin(dates)].sort_values(["code6", "date"])
    df["ret"] = df.groupby("code6")["adj_close"].pct_change(fill_method=None)
    prev_c = df.groupby("code6")["close"].shift(1)
    df["tr_pct"] = np.maximum(df["high"] - df["low"], np.maximum((df["high"] - prev_c).abs(), (df["low"] - prev_c).abs())) / prev_c * 100

    last_dt = dates[-1]
    snap = df[df["date"] == last_dt].set_index("code6")
    mcap_yi = (snap["close"] * snap["oshare"] / 1e8).to_dict()
    micro_codes = {c for c, v in mcap_yi.items() if pd.notna(v) and 0 < v < 30}
    mkt = df.groupby("date")["ret"].mean()
    micro = df[df["code6"].isin(micro_codes)].groupby("date")["ret"].mean()
    df["ex"] = df["ret"] - df["date"].map(mkt)

    piv_raw = df.pivot_table(index="date", columns="code6", values="ret").reindex(dates[1:])
    piv_ex = df.pivot_table(index="date", columns="code6", values="ex").reindex(dates[1:])
    codes = [c for c in piv_ex.columns if piv_ex[c].tail(250).notna().sum() >= 180]
    raw_250 = piv_raw[codes].tail(250).to_numpy().T
    ex_250, ex_60 = piv_ex[codes].tail(250).to_numpy().T, piv_ex[codes].tail(60).to_numpy().T

    seg_names, seg_250, seg_60 = [], [], []
    for l1, segs in l3["l1_segments"].items():
        for seg in segs:
            cs = [c for c in seg["codes"] if c in piv_ex.columns]
            if len(cs) >= 3:
                s = piv_ex[cs].mean(axis=1)
                seg_names.append(f"{l1}/{seg['seg']}")
                seg_250.append(s.tail(250).to_numpy())
                seg_60.append(s.tail(60).to_numpy())

    c_micro = _corr_mat(raw_250, micro.reindex(piv_raw.index).tail(250).to_numpy()[None, :]).ravel()
    c_mkt = _corr_mat(raw_250, mkt.reindex(piv_raw.index).tail(250).to_numpy()[None, :]).ravel()
    m250 = _corr_mat(ex_250, np.vstack(seg_250))
    m60 = _corr_mat(ex_60, np.vstack(seg_60))
    idx250 = np.where(np.all(np.isnan(m250), axis=1), 0, np.nan_to_num(m250, nan=-2.0).argmax(axis=1))
    idx60 = np.where(np.all(np.isnan(m60), axis=1), 0, np.nan_to_num(m60, nan=-2.0).argmax(axis=1))
    max250, max60 = m250[np.arange(len(codes)), idx250], m60[np.arange(len(codes)), idx60]

    atr60 = df[df["date"].isin(dates[-60:])].groupby("code6")["tr_pct"].mean().to_dict()
    amt20 = (df[df["date"].isin(dates[-20:])].groupby("code6")["amount"].median() / 1e8).to_dict()
    out = pd.DataFrame({
        "code6": codes, "mcap_yi": [round(float(mcap_yi.get(c, 0) or 0), 2) for c in codes],
        "med_amt20_yi": [round(float(amt20.get(c, 0) or 0), 3) for c in codes],
        "atr60_pct": [round(float(atr60.get(c, 0) or 0), 2) for c in codes],
        "micro_corr_250d": np.round(c_micro, 3), "mkt_corr_250d": np.round(c_mkt, 3),
        "max_l3_ex_corr_250d": np.round(max250, 3), "top_l3_250d": [seg_names[i] for i in idx250],
        "max_l3_ex_corr_60d": np.round(max60, 3), "top_l3_60d": [seg_names[i] for i in idx60],
    })
    out["driver_tag"] = np.where(
        out["max_l3_ex_corr_250d"] >= 0.45, "SECTOR_DRIVEN",
        np.where((out["micro_corr_250d"] >= 0.45) & (out["max_l3_ex_corr_250d"] < 0.30), "PURE_MICROCAP_NO_SECTOR",
                 np.where(out["max_l3_ex_corr_250d"] < 0.30, "IDIOSYNCRATIC_NO_SECTOR", "MIXED_WEAK_SECTOR")),
    )
    out.to_parquet(OUT_PQ, index=False)
    pure_mc = out[out["driver_tag"] == "PURE_MICROCAP_NO_SECTOR"].sort_values("micro_corr_250d", ascending=False)
    reviewed_mc_path = REPO / "sim-portfolio/data/mainline_master/microcap_reviewed_buwen_20261223.json"
    reviewed_mc_items = json.loads(reviewed_mc_path.read_text(encoding="utf-8")).get("items", []) if reviewed_mc_path.exists() else []
    reviewed_mc_codes = [str(x["code"]) for x in reviewed_mc_items if isinstance(x, dict) and x.get("code")]
    merged_pure_codes = list(dict.fromkeys(pure_mc["code6"].tolist() + reviewed_mc_codes))
    summary = {
        "as_of_date": str(last_dt)[:10], "l3_sectors_scanned": len(seg_names), "total_stocks": len(out),
        "driver_tag_counts": out["driver_tag"].value_counts().to_dict(),
        "definition": {
            "PURE_MICROCAP_NO_SECTOR": "micro_corr_250d >= 0.45 AND max_l3_ex_corr_250d < 0.30 (跟30亿以下微盘走、扣大盘后与全市场257行业几乎零相关)",
            "SECTOR_DRIVEN": "max_l3_ex_corr_250d >= 0.45 (真行业驱动)",
            "IDIOSYNCRATIC_NO_SECTOR": "micro_corr_250d < 0.45 AND max_l3_ex_corr_250d < 0.30 (既不跟行业也不跟微盘，独立筹码/庄股)",
            "MIXED_WEAK_SECTOR": "0.30 <= max_l3_ex_corr_250d < 0.45 (弱行业联动)",
        },
        "parquet_path": str(OUT_PQ.relative_to(REPO)),
        "pure_microcap_codes": merged_pure_codes,
        "reviewed_microcap_count": len(reviewed_mc_items),
        "reviewed_microcap_pool": reviewed_mc_items,
        "reviewed_examples_beauty": out[out["code6"].isin(["300849", "300955", "603059", "301009", "000615", "300740", "300658", "301108"])].to_dict("records"),
    }
    atomic_write_json(OUT_JSON, summary, indent=2)
    print(json.dumps({k: summary[k] for k in ("as_of_date", "l3_sectors_scanned", "total_stocks", "driver_tag_counts")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
