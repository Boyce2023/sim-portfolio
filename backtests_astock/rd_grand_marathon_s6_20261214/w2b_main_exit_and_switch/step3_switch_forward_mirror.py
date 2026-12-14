#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_switch_forward_mirror.py — Test liquidity & emotion switches in strict S5.0 forward mirror + stripCasc."""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
S5_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214"
JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
WAVE5B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"
LINE23 = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"

for _p in (W3_DIR, S5_DIR / "tier3", S5_DIR / "regime_prio", S5_DIR / "gate5_s5", JW_DIR, WAVE5B, LINE23):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w3_joint_eval as w3j  # noqa: E402
import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_eval as jwe  # noqa: E402
from _atomic_common import calc_120bps_daily_nav  # noqa: E402


def _eval_win(r_res: dict[str, Any], lo: str, hi: str) -> dict[str, Any]:
    m = fe.calc_full_d15_metrics(r_res["dr"], r_res["dr"], r_res["c300"], r_res["tdf"], r_res["cal"], lo, hi)
    nav120, mdd120 = calc_120bps_daily_nav(r_res, lo, hi)
    tdf = r_res["tdf"]
    sub = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else tdf
    if not sub.empty:
        rets = sub["net_ret"].to_numpy(float)
        ex1_dew = float(sub.drop(sub.index[int(np.argmax(rets))]).groupby("buy_date")["net_ret"].mean().mean() * 100.0) if len(rets) > 1 and np.max(rets) > 0 else float(m["dew%"])
        med = float(np.median(rets) * 100.0)
    else:
        ex1_dew, med = 0.0, 0.0
    c3 = float(m["c300_x"])
    return {
        "n": int(m["n"]), "wr%": round(float(m["wr%"]), 1),
        "ex1_dew%": round(ex1_dew, 2), "med%": round(med, 2),
        "nav80x": round(float(m["nav_80x"]), 2), "nav120x": round(float(nav120), 2),
        "mdd80%": round(float(m["mdd%"]), 2), "mdd120%": round(float(mdd120), 2),
        "ex300_80x": round(float(m["geo_ex300_x"]), 2),
        "ex300_120x": round(float(nav120) / max(c3, 1e-9), 2),
    }


def _run_switch_variant(
    tag: str, grp: str, pred: Callable[[pd.DataFrame], pd.Series],
    ctx: dict[str, Any], emo_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    all_dts = sorted(set(cache["cal_h"]) | set(cache["cal_l"]))
    amt_t1_by_dt = {d: float(rp["mkt_amt_t"].get(prev_all.get(d, ""), np.nan)) for d in all_dts}
    rk_base = rpe.make_regime_rank_fn(amt_t1_by_dt, rpc.S45_PRIO_DEFAULT, rpc.S45_SUB_DEFAULT, [], True)

    def _filt(vdf: pd.DataFrame) -> pd.DataFrame:
        d = vdf.copy()
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        ed = pd.DataFrame([emo_map.get(bd, {}) for bd in d["buy_date"]], index=d.index)
        d = d.assign(**{k: ed[k] for k in ed.columns if k not in d.columns})
        if "mkt_amt_t1_T" not in d.columns:
            d["mkt_amt_t1_T"] = ed["mkt_amt_t1_T"]
        drop_mask = pred(d).fillna(False).to_numpy(bool)
        return vdf.loc[~drop_mask].copy().reset_index(drop=True)

    v2 = _filt(cache["v2_p13"])
    v3 = _filt(cache["v3_clean"])

    r2 = fe.run_daybyday_forward_mirror(
        base["assets"], v2, rk_base, cache["cal_h"], prev_all, rp["hs300_map"], "080",
        ice_3d_map=rp["ice_3d_max"],
    )
    r3 = fe.run_daybyday_forward_mirror(
        base["assets"], v3, rk_base, cache["cal_l"], prev_all, rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    lk2 = jwe._strip_luck_joint(
        base["assets"], cache["v2_p13"], cache["r2_p13"]["tdf"], v2, r2["tdf"],
        rk_base, cache["cal_h"], prev_all, rp["hs300_map"], base["zdjk_fn"],
        False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False,
    )
    lk3 = jwe._strip_luck_joint(
        base["assets"], cache["v3_clean"], cache["r3_clean"]["tdf"], v3, r3["tdf"],
        rk_base, cache["cal_l"], prev_all, rp["hs300_map"], base["zdjk_fn"],
        True, False, rp["mkt_amt_t"], rp["ice_3d_max"], True,
    )

    hi_l = cache["cal_l"][-1]
    m2 = _eval_win(r2, "2021-11-16", "2024-12-31")
    p2 = _eval_win(r3, "2025-02-13", "2025-12-31")
    p3 = _eval_win(r3, "2026-01-01", hi_l)
    p4 = _eval_win(r3, "2026-07-01", hi_l)
    m3 = _eval_win(r3, "2025-02-13", hi_l)
    return {
        "group": grp, "tag": tag,
        "M2_n": m2["n"], "M2_wr": m2["wr%"], "M2_80x": m2["nav80x"], "M2_120x": m2["nav120x"], "M2_mdd": m2["mdd80%"], "M2_ex300": m2["ex300_80x"],
        "M2_stC": lk2["stripCasc_80x"], "M2_st1": lk2["stripTop1_80x"], "M2_dr": lk2["drop_n"], "M2_sw": lk2["swap_n"], "M2_ca": lk2["casc_n"],
        "P2_80x": p2["nav80x"], "P3_80x": p3["nav80x"], "P3_wr": p3["wr%"], "P4_80x": p4["nav80x"],
        "M3_n": m3["n"], "M3_wr": m3["wr%"], "M3_ex1": m3["ex1_dew%"], "M3_med": m3["med%"],
        "M3_80x": m3["nav80x"], "M3_120x": m3["nav120x"], "M3_mdd": m3["mdd80%"], "M3_ex300": m3["ex300_80x"],
        "M3_stC": lk3["stripCasc_80x"], "M3_st1": lk3["stripTop1_80x"], "M3_dr": lk3["drop_n"], "M3_sw": lk3["swap_n"], "M3_ca": lk3["casc_n"],
    }


def build_switch_candidates() -> list[tuple[str, str, Callable[[pd.DataFrame], pd.Series]]]:
    return [
        ("BASE", "00_S5_CLEAN_BASE", lambda d: pd.Series(False, index=d.index)),
        # Liquidity switches & plateau
        ("LIQ_L2", "L2_VETO_LT10T", lambda d: (d["sid"] == "s_20cm_l2_inst") & (d["mkt_amt_t1_T"] < 1.0)),
        ("LIQ_L2", "L2_VETO_LT12T", lambda d: (d["sid"] == "s_20cm_l2_inst") & (d["mkt_amt_t1_T"] < 1.2)),
        ("LIQ_L2", "L2_VETO_LT13T", lambda d: (d["sid"] == "s_20cm_l2_inst") & (d["mkt_amt_t1_T"] < 1.3)),
        ("LIQ_L2", "L2_VETO_LT14T", lambda d: (d["sid"] == "s_20cm_l2_inst") & (d["mkt_amt_t1_T"] < 1.4)),
        ("LIQ_L2", "L2_VETO_LT15T", lambda d: (d["sid"] == "s_20cm_l2_inst") & (d["mkt_amt_t1_T"] < 1.5)),
        ("LIQ_CTRL", "L1_VETO_LT13T", lambda d: (d["sid"] == "s_20cm_l1_lowopen") & (d["mkt_amt_t1_T"] < 1.3)),
        ("LIQ_CTRL", "ALL_VETO_LT10T", lambda d: d["mkt_amt_t1_T"] < 1.0),
        # Unified cold emotion switches
        ("EMO_COLD", "ALL_VETO_ICE_ST_GE2", lambda d: d["ice_streak_t1"] >= 2),
        ("EMO_COLD", "ALL_VETO_ICE_ST_GE3", lambda d: d["ice_streak_t1"] >= 3),
        ("EMO_COLD", "ALL_VETO_ICE3D_GE3", lambda d: d["ice_3d_max_t1"] >= 3),
        ("EMO_COLD", "ALL_VETO_DT_GT30", lambda d: d["dt_cnt_t1"] > 30),
        ("EMO_COLD", "ALL_VETO_DT_GE40", lambda d: d["dt_cnt_t1"] >= 40),
        ("EMO_COLD", "ALL_VETO_STK_LE3", lambda d: d["max_streak_10cm_t1"] <= 3),
        ("EMO_COLD", "ALL_VETO_STK_LE3_DT15", lambda d: (d["max_streak_10cm_t1"] <= 3) & (d["dt_cnt_t1"] >= 15)),
        ("EMO_COLD", "ALL_VETO_ADV_LT20", lambda d: d["adv_pct_t1"] < 20.0),
        ("EMO_COLD", "ALL_VETO_PROMO_LT12", lambda d: d["promo_rate_t1"] < 12.0),
        # Unified hot emotion switches
        ("EMO_HOT", "ALL_VETO_ZT_GE100", lambda d: d["zt_cnt_t1"] >= 100),
        ("EMO_HOT", "ALL_VETO_ZT_GE120", lambda d: d["zt_cnt_t1"] >= 120),
        ("EMO_HOT", "ALL_VETO_ZT95_ADV75", lambda d: (d["zt_cnt_t1"] >= 95) & (d["adv_pct_t1"] >= 75.0)),
        ("EMO_HOT", "ALL_VETO_HOT_ZT100_OR_ADV80", lambda d: (d["zt_cnt_t1"] >= 100) | (d["adv_pct_t1"] >= 80.0)),
        # Strategy-specific emotion switches
        ("EMO_SPEC", "L2_VETO_PROMO_GE35", lambda d: (d["sid"] == "s_20cm_l2_inst") & (d["promo_rate_t1"] >= 35.0)),
        ("EMO_SPEC", "L2_VETO_HOT_ZT95_ADV75", lambda d: (d["sid"] == "s_20cm_l2_inst") & (d["zt_cnt_t1"] >= 95) & (d["adv_pct_t1"] >= 75.0)),
        ("EMO_SPEC", "L1_VETO_ICE3D_GE3", lambda d: (d["sid"] == "s_20cm_l1_lowopen") & (d["ice_3d_max_t1"] >= 3)),
        ("EMO_SPEC", "L1_VETO_STK_GE8", lambda d: (d["sid"] == "s_20cm_l1_lowopen") & (d["max_streak_10cm_t1"] >= 8)),
        ("EMO_SPEC", "L4_VETO_STK_GE8", lambda d: (d["sid"] == "s_20cm_l4_v11") & (d["max_streak_10cm_t1"] >= 8)),
        ("EMO_SPEC", "20CM_VETO_STK_GE8", lambda d: d["sid"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"]) & (d["max_streak_10cm_t1"] >= 8)),
        ("EMO_SPEC", "L2_LT13T_PLUS_L1_ICE3", lambda d: ((d["sid"] == "s_20cm_l2_inst") & (d["mkt_amt_t1_T"] < 1.3)) | ((d["sid"] == "s_20cm_l1_lowopen") & (d["ice_3d_max_t1"] >= 3))),
    ]


if __name__ == "__main__":
    t0 = time.time()
    ctx = w3j.load_track1_fast_ctx()
    emo_df = pd.read_parquet(CACHE_DIR / "daily_regime_emotion_pit.parquet")
    emo_map = emo_df.set_index("buy_date").to_dict("index")
    rows = []
    for grp, tag, pred in build_switch_candidates():
        rows.append(_run_switch_variant(tag, grp, pred, ctx, emo_map))
    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "switch_forward_mirror_results.csv", index=False)
    print(f"[STEP3 DONE in {time.time()-t0:.1f}s] variants={len(res_df)}")
    cols = ["group", "tag", "M2_80x", "M2_mdd", "M2_stC", "M2_dr", "M2_ca", "P2_80x", "P3_80x", "P4_80x", "M3_80x", "M3_120x", "M3_mdd", "M3_stC", "M3_st1", "M3_dr", "M3_ca"]
    print(res_df[cols].to_string(index=False))
