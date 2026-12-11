#!/opt/homebrew/bin/python3.13
import os
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
W1B_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_b_paofu_swing"
W1B_CACHE = W1B_DIR / "_cache"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave2_5m_20261211/w2_b2_paofu_5m"

if str(W1B_DIR) not in sys.path:
    sys.path.insert(0, str(W1B_DIR))

from step1c_pwl_and_paired_exit_isval import score_variants  # noqa: E402
from w1b_exec_lib import CUTOFF_924_HI, CUTOFF_924_LO, calc_fee_rates  # noqa: E402
from w1b_eval_lib import build_pool_by_ent  # noqa: E402


def _round2_scalar(x: float) -> float:
    return float(np.floor(float(x) * 100.0 + 0.5 + 1e-9) / 100.0)


def load_w1b_assets(cutoff: str = "2026-12-10") -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Load exact W1_B execution matrix, panel, and L5.1 traces (truncated <= cutoff)."""
    z = np.load(W1B_CACHE / "w1b_px_20261210.npz", allow_pickle=False)
    dates_all = z["dates"].astype("<U10")
    t_cut = int(np.sum(dates_all <= cutoff))
    px = {k: z[k][:t_cut] if z[k].ndim >= 1 and len(z[k]) == len(dates_all) else z[k] for k in z.files}
    px["T"] = t_cut
    px["N"] = len(px["codes"])
    px["d2i"] = {str(d): i for i, d in enumerate(px["dates"])}
    px["c2m"] = {str(c): j for j, c in enumerate(px["codes"])}
    z.close()

    df = pd.read_parquet(W1B_CACHE / "w1b_panel_20261210.parquet", filters=[("date", "<=", cutoff)])
    df = df.sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    with open(W1B_CACHE / "l51_traces_20261202.pkl", "rb") as f:
        l51_data = pickle.load(f)
    return px, df, l51_data


def load_5m_union(req_keys: set[tuple[str, str]], cutoff: str = "2026-12-10") -> pd.DataFrame:
    """Load union of wave2_astock2_5m_pit + all_strategies_5m_complete_pit deduped by [date, c6, hhmm_int]."""
    cols = ["c6", "date", "open", "high", "low", "close", "volume", "amount", "hhmm_int"]
    p1 = pd.read_parquet(DATA_DIR / "wave2_astock2_5m_pit.parquet", columns=cols)
    p2 = pd.read_parquet(DATA_DIR / "all_strategies_5m_complete_pit.parquet", columns=cols)
    u = pd.concat([p1, p2], ignore_index=True)
    del p1, p2
    u["date"] = u["date"].astype(str).str[:10]
    u["c6"] = u["c6"].astype(str).str.zfill(6)
    u = u[u["date"] <= cutoff].drop_duplicates(["date", "c6", "hhmm_int"], keep="first")
    idx_tuples = list(zip(u["date"].tolist(), u["c6"].tolist()))
    mask = [k in req_keys for k in idx_tuples]
    u = u.loc[mask].sort_values(["date", "c6", "hhmm_int"], kind="mergesort").reset_index(drop=True)
    return u


def attach_raw_ref_prices(cands: pd.DataFrame, cutoff: str = "2026-12-10") -> pd.DataFrame:
    """Attach Table 1 pre_close on T0 and exact a_daily+a_delisted_daily qfq ratio (adj_close/close) on T0."""
    keys = set(zip(cands["entry_date"].tolist(), cands["code6"].tolist()))

    sf = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "pre_close"],
        filters=[("date", "<=", cutoff)],
    )
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["c6"] = sf["code6"].astype(str).str.zfill(6)
    sf_m = [k in keys for k in zip(sf["date"].tolist(), sf["c6"].tolist())]
    sf = sf.loc[sf_m, ["date", "c6", "pre_close"]].drop_duplicates(["date", "c6"], keep="first")

    ad = pd.read_parquet(
        DATA_DIR / "cn_hk_price_db/a_daily.parquet",
        columns=["date", "ticker", "open", "close", "adj_close", "qfq_factor"],
    )
    adl = pd.read_parquet(
        DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet",
        columns=["date", "ticker", "open", "close", "adj_close", "qfq_factor"],
    )
    raw = pd.concat([ad, adl], ignore_index=True)
    del ad, adl
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw[raw["date"] <= cutoff].copy()
    raw["c6"] = raw["ticker"].astype(str).str[:6]
    rm = [k in keys for k in zip(raw["date"].tolist(), raw["c6"].tolist())]
    raw = raw.loc[rm].drop_duplicates(["date", "c6"], keep="first").copy()
    ac_v = np.where(np.isfinite(raw["adj_close"]) & (raw["adj_close"] > 0), raw["adj_close"], raw["close"])
    raw["qr_raw"] = (ac_v / raw["close"]).astype(np.float64)
    raw = raw.rename(columns={"open": "raw_open_ad", "close": "raw_close_ad", "qfq_factor": "qfq_factor_ad"})

    out = cands.merge(sf, left_on=["entry_date", "code6"], right_on=["date", "c6"], how="left")
    out = out.drop(columns=[c for c in ("date", "c6") if c in out.columns])
    out = out.merge(
        raw[["date", "c6", "raw_open_ad", "raw_close_ad", "qr_raw", "qfq_factor_ad"]],
        left_on=["entry_date", "code6"], right_on=["date", "c6"], how="left",
    )
    out = out.drop(columns=[c for c in ("date", "c6") if c in out.columns])
    out["limit_up_raw"] = [_round2_scalar(pc * 1.20) for pc in out["pre_close"].to_numpy(np.float64)]
    return out


def build_w1b_top1_bars(
    cutoff: str = "2026-12-10", variant: str = "V1_PWL_STRICT", excl_924: bool = True,
) -> dict[str, Any]:
    """Build exact W1_B Top-1 candidate table and precomputed 48-bar 5m matrices + IS volume curve."""
    px, df, l51_data = load_w1b_assets(cutoff)
    i1_cut = int(px["T"]) - 1
    dates = px["dates"]
    specs = score_variants(df)
    sp = specs[variant]
    gap = df["t1_open_gap_pct"].fillna(99).to_numpy(np.float64)
    glo, ghi = sp["gap"]
    m = sp["mask"] & (gap >= glo) & (gap <= ghi)
    pool = build_pool_by_ent(df, m, sp["sc"], sp["tie"], i1_cut)

    rows = []
    for et, rids in sorted(pool.items()):
        ed = str(dates[et])
        if excl_924 and CUTOFF_924_LO <= ed <= CUTOFF_924_HI:
            continue
        rid = rids[0]
        rows.append({
            "ent_t": int(et),
            "sig_ti": int(df["sig_ti"].iat[rid]),
            "j": int(df["j"].iat[rid]),
            "entry_date": ed,
            "sig_date": str(df["date"].iat[rid]),
            "code6": str(df["code6"].iat[rid]).zfill(6),
            "name": str(df["name"].iat[rid]),
            "t1_open_gap_pct": float(df["t1_open_gap_pct"].iat[rid]),
            "amt_20d_mean_yi": float(df["amt_20d_mean"].iat[rid]),
            "avm20_s": float(df["avm20"].iat[rid]),
            "adv_pct_s": float(df["adv_pct"].iat[rid]),
            "score": float(sp["sc"][rid]),
            "tie": float(sp["tie"][rid]),
        })
    cands = pd.DataFrame(rows)
    cands = attach_raw_ref_prices(cands, cutoff)

    req_keys = set(zip(cands["entry_date"].tolist(), cands["code6"].tolist()))
    u5 = load_5m_union(req_keys, cutoff)

    # Volume unit verification
    sub_v = u5[(u5["volume"] > 0) & (u5["close"] > 0)]
    vol_ratio = (sub_v["amount"] / (sub_v["volume"] * sub_v["close"])).median()

    # Build indexed (N_cands, 48) arrays
    key_to_idx = {(r.entry_date, r.code6): i for i, r in enumerate(cands.itertuples(index=False))}
    hhmm_ref = np.sort(u5["hhmm_int"].unique())
    assert len(hhmm_ref) == 48, f"Expected 48 bars, got {len(hhmm_ref)}"
    h2b = {int(h): b for b, h in enumerate(hhmm_ref)}

    N = len(cands)
    op = np.full((N, 48), np.nan, dtype=np.float64)
    hi = np.full((N, 48), np.nan, dtype=np.float64)
    lo = np.full((N, 48), np.nan, dtype=np.float64)
    cl = np.full((N, 48), np.nan, dtype=np.float64)
    vol = np.zeros((N, 48), dtype=np.float64)
    amt = np.zeros((N, 48), dtype=np.float64)
    has_5m = np.zeros(N, dtype=bool)

    for (ds, c6), g in u5.groupby(["date", "c6"], sort=False):
        idx = key_to_idx.get((ds, c6))
        if idx is None or len(g) != 48:
            continue
        bs = np.array([h2b[int(h)] for h in g["hhmm_int"].to_numpy()], dtype=np.int32)
        op[idx, bs] = g["open"].to_numpy(np.float64)
        hi[idx, bs] = g["high"].to_numpy(np.float64)
        lo[idx, bs] = g["low"].to_numpy(np.float64)
        cl[idx, bs] = g["close"].to_numpy(np.float64)
        vol[idx, bs] = g["volume"].to_numpy(np.float64)
        amt[idx, bs] = g["amount"].to_numpy(np.float64)
        has_5m[idx] = True

    cum_amt = np.cumsum(amt, axis=1)
    cum_vol = np.cumsum(vol, axis=1)
    vwap = np.where(cum_vol > 0, cum_amt / np.maximum(cum_vol, 1.0), cl)
    pre_c = cands["pre_close"].to_numpy(np.float64)[:, None]
    ret_cl = cl / pre_c - 1.0
    ret_op = op / pre_c - 1.0

    # Strictly causal IS (2021-2023) intraday cumulative amount fraction curve
    is_m = (cands["entry_date"].to_numpy() <= "2023-12-31") & has_5m
    day_tot = np.maximum(cum_amt[is_m, -1:], 1.0)
    frac_is = np.mean(cum_amt[is_m] / day_tot, axis=0)

    # Projected intraday volume ratio vs T-1 20d mean amount (strictly causal)
    amt20_yuan = np.maximum(cands["amt_20d_mean_yi"].to_numpy(np.float64) * 1e8, 5e6)[:, None]
    proj_vol_ratio = (cum_amt / np.maximum(frac_is[None, :], 1e-4)) / amt20_yuan

    return {
        "px": px, "df": df, "l51_data": l51_data, "cands": cands,
        "hhmm": hhmm_ref, "h2b": h2b, "has_5m": has_5m, "vol_unit_med": float(vol_ratio),
        "op": op, "hi": hi, "lo": lo, "cl": cl, "vol": vol, "amt": amt,
        "cum_amt": cum_amt, "cum_vol": cum_vol, "vwap": vwap,
        "ret_cl": ret_cl, "ret_op": ret_op, "frac_is": frac_is, "proj_vol_ratio": proj_vol_ratio,
    }
