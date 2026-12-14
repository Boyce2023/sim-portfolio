#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w4b_data.py — Load S5_Base/S5_Plus pools, V3 ledgers with PIT features, and stk_map."""
from __future__ import annotations

import json, os, pickle, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RD = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
T4 = RD / "track4_v3_critic"
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
W2A_DIR = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2a_main_factor_trim"
W2B_DIR = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2b_main_exit_and_switch"

for _p in (T4, W3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_joint_eval import load_track1_fast_ctx  # noqa: E402
from _t2_yield_data import load_universal_stk_map  # noqa: E402


def _norm_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["code6"] = out["code6"].astype(str).str.zfill(6)
    out["buy_date"] = out["buy_date"].astype(str).str[:10]
    out["exit_date"] = out["exit_date"].astype(str).str[:10]
    sd_col = "sig_date" if "sig_date" in out.columns else "signal_date"
    out["sig_date"] = out[sd_col].astype(str).str[:10] if sd_col in out.columns else ""
    if "gross_ret" not in out.columns and "net_ret_080" in out.columns:
        out["gross_ret"] = (1.0 + out["net_ret_080"].astype(float)) / 0.992 - 1.0
    if "score" not in out.columns:
        out["score"] = 0.0
    out["score"] = out["score"].fillna(0.0).astype(float)
    if "buy_hhmm" not in out.columns:
        out["buy_hhmm"] = 925
    if "exit_hhmm" not in out.columns:
        out["exit_hhmm"] = 1500
    return out


def load_v3_enriched() -> dict[str, pd.DataFrame]:
    """Load all 6 adoptable V3 subaccount ledgers with full PIT entry/market features."""
    y4 = _norm_df(pd.read_parquet(RD / "track1_y4a_y5/y4a/opt_trades.parquet"))
    y4p = pd.read_parquet(
        RD / "track1_y4a_y5/_cache/y4a_pool.parquet",
        columns=["date", "code6", "t0_open_ret", "t1_amt_yi", "t1_mkt_t", "t1_ret"],
    )
    y4p["date"] = y4p["date"].astype(str).str[:10]
    y4p["code6"] = y4p["code6"].astype(str).str.zfill(6)
    y4 = y4.merge(y4p.drop_duplicates(["date", "code6"]), left_on=["buy_date", "code6"], right_on=["date", "code6"], how="left")

    y5 = _norm_df(pd.read_parquet(RD / "track1_y4a_y5/y5/opt_trades.parquet"))
    y5p = pd.read_parquet(
        RD / "track1_y4a_y5/_cache/y5_pool.parquet",
        columns=["date", "code6", "t0_open_ret", "t1_amt_yi", "t1_amt_vs_ma5", "t1_lb_promo", "t1_max_stk_45d"],
    )
    y5p["date"] = y5p["date"].astype(str).str[:10]
    y5p["code6"] = y5p["code6"].astype(str).str.zfill(6)
    y5 = y5.merge(y5p.drop_duplicates(["date", "code6"]), left_on=["buy_date", "code6"], right_on=["date", "code6"], how="left")
    y5["score"] = y5["score"].where(y5["score"] > 0, y5["t1_max_stk_45d"].fillna(0.0))

    abn = _norm_df(pd.read_parquet(RD / "track2_abn_m5b/abn_combo/opt_trades.parquet"))
    m5b = _norm_df(pd.read_parquet(RD / "track2_abn_m5b/m5b/opt_trades.parquet"))
    d20 = _norm_df(pd.read_parquet(RD / "track3_20cm_4b/duli20cm/opt_trades.parquet"))
    c1 = _norm_df(pd.read_parquet(RD / "track3_20cm_4b/c1_deepdip/opt_trades.parquet"))

    return {
        "Abn_All": abn,
        "Abn_S4Pure": abn[abn["leg"] == "S4_Pure"].copy(),
        "Abn_C3": abn[abn["leg"] == "C3_A14"].copy(),
        "Y5_V3": y5,
        "Y4a_V3": y4,
        "M5b_V3": m5b,
        "C1_V3": c1,
        "Duli20cm_V3": d20,
    }


def make_cand_rows(
    df: pd.DataFrame,
    tag_name: str,
    prev_all: dict[str, str],
    ice_3d_max: dict[str, int],
    *,
    is_tier2: bool = True,
    sub_prio: float = 0.0,
    promo_prio: float = 14.0,
    t2_yield_rule: str = "uncond",
    t2_yield_thr: float = 0.0,
    t2_yield_scope: str = "all_t1",
) -> pd.DataFrame:
    """Convert any V3 trade DataFrame into standardized forward-mirror candidate rows."""
    if df is None or df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for r in df.to_dict("records"):
        bd = str(r["buy_date"])[:10]
        bh = int(r.get("buy_hhmm", 925))
        prev_td = prev_all.get(bd, "")
        sd_raw = r.get("sig_date", r.get("signal_date", ""))
        sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_td
        if bh < 1450 and prev_td and (not sd or sd >= bd):
            sd = prev_td
        mpj = r.get("mtm_pairs_json")
        if not mpj or (isinstance(mpj, float) and np.isnan(mpj)):
            continue
        segs = json.loads(mpj) if isinstance(mpj, str) else mpj
        if not segs:
            continue
        gr = r.get("gross_ret", np.nan)
        if pd.isna(gr) or not np.isfinite(float(gr)):
            continue
        zd_k = prev_td if bh >= 1450 else sd
        sid_val = "tier2_fill" if is_tier2 else f"inj_{tag_name}"
        rows.append({
            "buy_date": bd, "sig_date": sd, "buy_hhmm": bh,
            "exit_date": str(r["exit_date"])[:10], "exit_hhmm": int(r.get("exit_hhmm", 1500)),
            "code6": str(r["code6"]).zfill(6), "name": str(r.get("name", "")),
            "sid": sid_val, "strategy": tag_name, "tier": f"inj_{tag_name}",
            "score": float(r.get("score", 0.0) or 0.0),
            "gross_ret": float(gr),
            "net_ret": float((1.0 + float(gr)) * 0.992 - 1.0),
            "is_untrig": False,
            "mtm_pairs_json": json.dumps(segs),
            "tie_amt_bps": float(r.get("tie_amt_bps", 0.0) or 0.0),
            "is_wide": False,
            "is_tier2": bool(is_tier2),
            "is_inj": True,
            "inj_name": tag_name,
            "t2_sub_prio": float(sub_prio),
            "promo_prio": float(promo_prio),
            "t2_yield_rule": str(t2_yield_rule),
            "t2_yield_thr": float(t2_yield_thr),
            "t2_yield_scope": str(t2_yield_scope),
            "mkt_ice_3d_max": int(ice_3d_max.get(zd_k, 0)),
        })
    return pd.DataFrame(rows)


def load_w4b_env() -> dict[str, Any]:
    """Load shared S5_Base context, V3 ledgers, and universal 10cm+20cm stk_map."""
    ctx = load_track1_fast_ctx()
    v3 = load_v3_enriched()
    cache = ctx["cache"]
    codes: set[str] = set()
    for df in v3.values():
        codes.update(df["code6"].astype(str).str.zfill(6).tolist())
    for df in (cache["v2_p13"], cache["v3_clean"]):
        codes.update(df["code6"].astype(str).str.zfill(6).tolist())
    stk_map = load_universal_stk_map(codes, min_date="2021-01-01")
    return {"ctx": ctx, "v3": v3, "stk_map": stk_map}
