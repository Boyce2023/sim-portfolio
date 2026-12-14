#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_tier0_regime_audit.py — Tier-0 Dual Core (s_5ban & s_duli_20cm) regime gates & priority audit."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402

sys.path.insert(0, str(rpc.TRANS))
import _common_26h2 as c26  # noqa: E402


def _build_tier0_full_pool(base: dict[str, Any], cal_l: list[str]) -> pd.DataFrame:
    """Build strict-PIT A1..A4 aligned Tier-0 (s_5ban SZ_act & s_duli_20cm L6bON) over 2025-01-01..2026-12-11."""
    t5 = pd.read_parquet(rpc.TRANS / "5ban_trades.parquet")
    t20 = pd.read_parquet(rpc.TRANS / "duli20cm_trades.parquet")
    t5 = t5[t5["actionable_sz_avoid_sw"]].copy()
    t20 = t20[t20["l6b_switch_on"]].copy()

    codes = sorted(set(t5["code6"].astype(str).str.zfill(6)) | set(t20["code6"].astype(str).str.zfill(6)))
    sfc = pq.read_table(c26.SFC_PQ, columns=["date", "code6", "listed_days", "adj_close", "reg_letter_10d", "zdjk_active"], filters=[("code6", "in", codes)]).to_pandas()
    sfc["date"], sfc["code6"] = sfc["date"].astype(str).str[:10], sfc["code6"].astype(str).str.zfill(6)
    ctx_m = c26.load_market_context()
    sp_map, _ = c26.compute_abn_series_for_codes(sfc, ctx_m["cal"], ctx_m["idx_maps"])
    sfc_lu = {(r.date, r.code6): r for r in sfc.itertuples(index=False)}

    ice_map = base["raw_pit"]["ice_3d_max"]
    mkt_amt_t = base["raw_pit"]["mkt_amt_t"]
    zdjk_fn = base["zdjk_fn"]
    rows: list[dict[str, Any]] = []

    for sid, df, sc_col, tier_nm in [
        ("s_5ban", t5, "sig_streak", "s_5ban"),
        ("s_duli_20cm", t20, "rank_score", "s_duli_20cm"),
    ]:
        for r in df.itertuples(index=False):
            sd, bd, c6 = str(r.signal_date)[:10], str(r.buy_date)[:10], str(r.code6).zfill(6)
            sp10, sp30 = sp_map.get((sd, c6), (100.0, 200.0))
            sr = sfc_lu.get((sd, c6))
            let10 = int(sr.reg_letter_10d or 0) if sr else 0
            zd = bool(sr.zdjk_active) if sr else False
            if sp10 <= 0.0 or sp30 <= 18.0 or let10 > 0 or zd or zdjk_fn(sd, bd, c6):
                continue
            rows.append({
                "buy_date": bd, "sig_date": sd, "buy_hhmm": 925,
                "exit_date": str(r.exit_date)[:10], "exit_hhmm": int(r.exit_hhmm),
                "code6": c6, "name": str(r.name), "sid": sid, "strategy": sid, "tier": tier_nm,
                "score": float(getattr(r, sc_col)), "net_ret": float(r.net_ret_080),
                "is_untrig": False, "mtm_pairs_json": str(r.mtm_pairs_080_json),
                "tie_amt_bps": float(getattr(r, "amt_yi_sig", getattr(r, "amt_yi", 0.0)) or 0.0),
                "is_wide": False, "mkt_ice_3d_max": int(ice_map.get(sd, 0)),
                "space_10d100_t1": float(sp10), "space_30d200_t1": float(sp30),
                "reg_letter_10d": let10, "zdjk_active": False,
                "amt_t1_T": float(mkt_amt_t.get(sd, float(r.t1_mkt_t))),
            })
    return pd.DataFrame(rows)


def _eval_standalone_t0(t0_df: pd.DataFrame, cal_all: list[str], c3_ret: dict[str, float]) -> list[dict[str, Any]]:
    """Standalone stats for s_5ban, s_duli_20cm, and combined 1-slot across periods & volume buckets."""
    out = []
    periods = [
        ("Y2025", "2025-01-01", "2025-12-31"),
        ("2026H1", "2026-01-01", "2026-06-30"),
        ("2026H2", "2026-07-01", "2026-12-10"),
        ("26H2_1015", "2026-10-15", "2026-12-10"),
        ("M3_cal", "2025-02-13", "2026-12-03"),
        ("ALL_25_26", "2025-01-01", "2026-12-10"),
    ]
    configs = [
        ("5ban_ALL", t0_df[t0_df["sid"] == "s_5ban"]),
        ("5ban_lt2.2T", t0_df[(t0_df["sid"] == "s_5ban") & (t0_df["amt_t1_T"] < 2.2)]),
        ("5ban_1.3_2.2T", t0_df[(t0_df["sid"] == "s_5ban") & (t0_df["amt_t1_T"] >= 1.3) & (t0_df["amt_t1_T"] < 2.2)]),
        ("d20_ALL", t0_df[t0_df["sid"] == "s_duli_20cm"]),
        ("d20_ge1.7T", t0_df[(t0_df["sid"] == "s_duli_20cm") & (t0_df["amt_t1_T"] >= 1.7)]),
        ("d20_ge1.6T", t0_df[(t0_df["sid"] == "s_duli_20cm") & (t0_df["amt_t1_T"] >= 1.6)]),
        ("d20_ge1.8T", t0_df[(t0_df["sid"] == "s_duli_20cm") & (t0_df["amt_t1_T"] >= 1.8)]),
    ]
    for nm, sub_all in configs:
        for pnm, lo, hi in periods:
            cal_p = [d for d in cal_all if lo <= d <= hi]
            sub = sub_all[(sub_all["buy_date"] >= lo) & (sub_all["buy_date"] <= hi)].copy()
            sub["net_ret_080"] = sub["net_ret"]
            st = c26.summarize_bucket(sub, cal_p, c3_ret, ret_col="net_ret_080")
            out.append({"cfg": nm, "period": pnm, **st})
    return out


def _eval_joint_t0(
    st: dict[str, Any], v2: pd.DataFrame, v3_main: pd.DataFrame, t0_df: pd.DataFrame,
    ref_r2: dict[str, Any], ref_r3: dict[str, Any], bname: str,
) -> pd.DataFrame:
    base = st["ctx"]["base"]
    rp = base["raw_pit"]
    mkt_amt_t, prev_all = rp["mkt_amt_t"], base["prev_all"]
    all_dts = sorted(set(base["cal_h"]) | set(base["cal_l"]))
    amt_t1_by_dt = {d: float(mkt_amt_t.get(prev_all.get(d, ""), float("nan"))) for d in all_dts}

    v3_not0 = v3_main[~v3_main["sid"].isin(["s_5ban", "s_duli_20cm"])].copy()
    cal_l = list(base["cal_l"])
    t0_in_cal = t0_df[t0_df["buy_date"].isin(set(cal_l))].copy()

    def _run_var(tg: str, lo5: float, hi5: float, lo20: float, pm_ov: dict[str, float], use_5ban: bool = True, use_d20: bool = True):
        parts = [v3_not0]
        if use_5ban:
            s5 = t0_in_cal[(t0_in_cal["sid"] == "s_5ban") & (t0_in_cal["amt_t1_T"] >= lo5) & (t0_in_cal["amt_t1_T"] < hi5)]
            parts.append(s5)
        if use_d20:
            s20 = t0_in_cal[(t0_in_cal["sid"] == "s_duli_20cm") & (t0_in_cal["amt_t1_T"] >= lo20)]
            parts.append(s20)
        v3_v = pd.concat(parts, ignore_index=True)
        pm = {**rpc.S45_PRIO_DEFAULT, **pm_ov}
        rk = rpe.make_regime_rank_fn(amt_t1_by_dt, pm, rpc.S45_SUB_DEFAULT, [], True)
        res = rpe.eval_rank_variant(st, v2, v3_v, ref_r2, ref_r3, tg, rk, rk, u6_5ban=False)
        w = res["w8"]
        t3 = res["r3"]["tdf"]
        t1015 = t3[t3["buy_date"] >= "2026-10-15"] if not t3.empty else t3
        n1015 = float(np.prod(1.0 + t1015["net_ret"].to_numpy(float))) if not t1015.empty else 1.0
        wr1015 = round(float((t1015["net_ret"] > 0).mean() * 100.0), 1) if not t1015.empty else 0.0
        n_5b = int((t3["sid"] == "s_5ban").sum()) if not t3.empty else 0
        n_20 = int((t3["sid"] == "s_duli_20cm").sum()) if not t3.empty else 0
        return {
            "bundle": bname, "tag": tg, "n_5ban": n_5b, "n_d20": n_20,
            "P2_25_n": w["P2_2025"]["n"], "P2_25_wr": w["P2_2025"]["wr%"], "P2_25_80x": w["P2_2025"]["nav_80x"], "P2_25_ex1": w["P2_2025"]["exTop1_dew%"],
            "P3_26_n": w["P3_2026_OOS"]["n"], "P3_26_wr": w["P3_2026_OOS"]["wr%"], "P3_26_80x": w["P3_2026_OOS"]["nav_80x"], "P3_26_ex1": w["P3_2026_OOS"]["exTop1_dew%"],
            "P4_H2_n": w["P4_26H2"]["n"], "P4_H2_wr": w["P4_26H2"]["wr%"], "P4_H2_80x": w["P4_26H2"]["nav_80x"], "P4_H2_ex1": w["P4_26H2"]["exTop1_dew%"],
            "H1_26_80x": round(w["P3_2026_OOS"]["nav_80x"] / max(w["P4_26H2"]["nav_80x"], 1e-9), 2),
            "O1015_n": len(t1015), "O1015_wr": wr1015, "O1015_80x": round(n1015, 2),
            "M3_n": w["M3_Live2Y"]["n"], "M3_wr": w["M3_Live2Y"]["wr%"], "M3_dew": w["M3_Live2Y"]["dew_avg%"], "M3_ex1": w["M3_Live2Y"]["exTop1_dew%"],
            "M3_med": w["M3_Live2Y"]["median%"], "M3_mdd80": w["M3_Live2Y"]["mdd_80%"],
            "M3_80x": w["M3_Live2Y"]["nav_80x"], "M3_120x": w["M3_Live2Y"]["nav_120x"],
            "M3_ex300_80x": w["M3_Live2Y"]["geo_ex300_80x"], "M3_stC": res["stCasc_80x"]["M3_Live2Y"], "M3_st1m": res["stTop1_marg_80x"]["M3"],
            "Y3_80x": w["Y3_24_26"]["nav_80x"], "Y3_stC": res["stCasc_80x"]["Y3_24_26"], "casc_M3": res["casc_n"]["M3"],
        }

    vars_list = [
        ("T0_OFF", -1e9, 1e9, -1e9, {}, False, False),
        ("T0_RAW_NO_AMT", -1e9, 1e9, -1e9, {}, True, True),
        ("T0_S45_LT22T_ONLY", -1e9, 2.2, -1e9, {}, True, True),
        ("T0_5BAN_13_22_ONLY", 1.3, 2.2, -1e9, {}, True, True),
        ("T0_D20_GE17_ONLY", -1e9, 2.2, 1.7, {}, True, True),
        ("T0_DUAL_5BAN_FIRST", 1.3, 2.2, 1.7, {"s_5ban": 0.1, "s_duli_20cm": 0.2}, True, True),
        ("T0_DUAL_D20_FIRST", 1.3, 2.2, 1.7, {"s_5ban": 0.2, "s_duli_20cm": 0.1}, True, True),
        ("T0_5BAN_ONLY_13_22", 1.3, 2.2, -1e9, {}, True, False),
        ("T0_D20_ONLY_GE17", -1e9, 2.2, 1.7, {}, False, True),
        ("T0_DUAL_AFTER_S34", 1.3, 2.2, 1.7, {"s_5ban": 1.2, "s_duli_20cm": 1.3}, True, True),
        # Plateaus
        ("PLAT_5ban_12_22_D20_17", 1.2, 2.2, 1.7, {"s_5ban": 0.1, "s_duli_20cm": 0.2}, True, True),
        ("PLAT_5ban_14_22_D20_17", 1.4, 2.2, 1.7, {"s_5ban": 0.1, "s_duli_20cm": 0.2}, True, True),
        ("PLAT_5ban_13_21_D20_17", 1.3, 2.1, 1.7, {"s_5ban": 0.1, "s_duli_20cm": 0.2}, True, True),
        ("PLAT_5ban_13_23_D20_17", 1.3, 2.3, 1.7, {"s_5ban": 0.1, "s_duli_20cm": 0.2}, True, True),
        ("PLAT_5ban_13_22_D20_16", 1.3, 2.2, 1.6, {"s_5ban": 0.1, "s_duli_20cm": 0.2}, True, True),
        ("PLAT_5ban_13_22_D20_18", 1.3, 2.2, 1.8, {"s_5ban": 0.1, "s_duli_20cm": 0.2}, True, True),
    ]
    return pd.DataFrame([_run_var(*args) for args in vars_list])


def main() -> None:
    t0 = time.time()
    st, cache = rpe.load_fast_state()
    base = st["ctx"]["base"]
    t0_df = _build_tier0_full_pool(base, list(base["cal_l"]))
    t0_df.to_parquet(rpc.OUT_DIR / "tier0_full_25_26_pit.parquet", index=False)

    # Standalone stats
    ctx_m = c26.load_market_context()
    st_alone = _eval_standalone_t0(t0_df, ctx_m["cal"], ctx_m["c3_ret"])
    pd.DataFrame(st_alone).to_csv(rpc.OUT_DIR / "step3_tier0_standalone.csv", index=False)

    # Full-M3 injection into 00_BASE & BND2_TIERED_HYBRID (using T0_OFF as clean stripCasc reference)
    all_joint = []
    for bname in ("00_BASE", "BND2_TIERED_HYBRID"):
        v2, v3 = cache["pools"][bname]["v2"], cache["pools"][bname]["v3"]
        v3_not0 = v3[~v3["sid"].isin(["s_5ban", "s_duli_20cm"])].copy()
        mkt_amt_t, prev_all = base["raw_pit"]["mkt_amt_t"], base["prev_all"]
        all_dts = sorted(set(base["cal_h"]) | set(base["cal_l"]))
        amt_t1_by_dt = {d: float(mkt_amt_t.get(prev_all.get(d, ""), float("nan"))) for d in all_dts}
        rk_def = rpe.make_regime_rank_fn(amt_t1_by_dt, rpc.S45_PRIO_DEFAULT, rpc.S45_SUB_DEFAULT, [], True)
        ref_r2 = rpc.fe.run_daybyday_forward_mirror(base["assets"], v2, rk_def, base["cal_h"], prev_all, base["raw_pit"]["hs300_map"], "080", ice_3d_map=base["raw_pit"]["ice_3d_max"])
        ref_r3_off = rpc.fe.run_daybyday_forward_mirror(base["assets"], v3_not0, rk_def, base["cal_l"], prev_all, base["raw_pit"]["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=mkt_amt_t, ice_3d_map=base["raw_pit"]["ice_3d_max"])
        df_j = _eval_joint_t0(st, v2, v3, t0_df, ref_r2, ref_r3_off, bname)
        all_joint.append(df_j)

    df_all = pd.concat(all_joint, ignore_index=True)
    df_all.to_csv(rpc.OUT_DIR / "step3_tier0_joint_results.csv", index=False)
    print(f"[STEP3 DONE in {time.time()-t0:.1f}s]")
    print(df_all[["bundle", "tag", "n_5ban", "n_d20", "P2_25_80x", "H1_26_80x", "P4_H2_80x", "O1015_80x", "M3_wr", "M3_ex1", "M3_80x", "M3_120x", "M3_stC", "M3_st1m", "casc_M3"]].to_string(index=False))


if __name__ == "__main__":
    main()
