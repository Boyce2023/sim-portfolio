#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_partB_standalone.py — Track 3 Part B: 5Y PIT + 2026H2 Transient Audit of Fresh-Face Sector Rotation."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
LINE23_DIR = ROOT / "sim-portfolio/backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
for _p in (HERE, LINE23_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _pit_tags import build_sfc_pit_master, query_pit_tags_for_pairs  # noqa: E402
from _partb_lib import build_kpl_pit_maps, load_hs300_series, preindex_mtm_rows, query_kpl_prior_15_180, run_single_slot_fast, simulate_10cm_simple2_mtm  # noqa: E402
from _atomic_joint_engine import assemble_with_hooks, init_s45_context  # noqa: E402
from step2_line2_injection import _l4_mod  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_common as jwc  # noqa: E402


def build_partb_master_pool(sfc_df: pd.DataFrame, dates: list[str], maps: dict[str, Any]) -> pd.DataFrame:
    """Extract all strictly-PIT buyable 10cm 1B->2B and 2B->3B candidates (2021-01-04..2026-12-10)."""
    kpl_maps = build_kpl_pit_maps(sfc_df, maps["d2i"])
    # Compute t+1 buyability flags strictly via same-stock next-day alignment
    codes = sfc_df["code6"].to_numpy()
    dis = sfc_df["di"].to_numpy()
    is_yz = sfc_df["is_yizi"].fillna(True).to_numpy(bool)
    op_r = sfc_df["open_ret"].fillna(9.9).to_numpy(float)
    b_buyable = np.zeros(len(sfc_df), dtype=bool)
    b_op_next = np.full(len(sfc_df), np.nan)
    n = len(sfc_df)
    same_next = (np.arange(n - 1) >= 0)
    ok_next = np.zeros(n, dtype=bool)
    ok_next[:-1] = (codes[1:] == codes[:-1]) & (dis[1:] == dis[:-1] + 1) & (~is_yz[1:]) & (op_r[1:] > -0.095) & (op_r[1:] < 0.095)
    b_op_next[:-1] = np.where(ok_next[:-1], op_r[1:], np.nan)

    m_cand = (
        (sfc_df["date"] >= "2021-01-04")
        & (sfc_df["date"] <= "2026-12-09")
        & sfc_df["mkt"].isin(["SH10", "SZ10"])
        & (~sfc_df["is_st"].fillna(True))
        & (sfc_df["listed_days"].fillna(0) > 20)
        & sfc_df["is_zt"].fillna(False)
        & sfc_df["streak"].isin([1, 2])
        & ok_next
    )
    cand_idx = np.flatnonzero(m_cand)
    sim_df = simulate_10cm_simple2_mtm(sfc_df, cand_idx)
    meta_cols = ["name", "streak", "amt_yi", "turn_pct", "ret", "zt_cnt_60d", "margin_elig", "di"]
    meta = sfc_df.iloc[sim_df["orig_idx"].to_numpy()][meta_cols].reset_index(drop=True)
    meta["b_open_ret"] = b_op_next[sim_df["orig_idx"].to_numpy()]
    pool = pd.concat([sim_df.reset_index(drop=True), meta], axis=1)

    tags = query_pit_tags_for_pairs(pool, sfc_df, maps, sig_col="sig_date", code_col="code6")
    pool = pd.concat([pool, tags.reset_index(drop=True)], axis=1)

    # KPL dynamic theme tags strictly on sig_date
    sd_arr = pool["sig_date"].to_numpy()
    c6_arr = pool["code6"].to_numpy()
    di_arr = pool["di"].to_numpy(int)
    pool["kpl_live_3b"] = [(d, c) in kpl_maps["dc_kpl_live3"] for d, c in zip(sd_arr, c6_arr)]
    pool["kpl_live_4b"] = [(d, c) in kpl_maps["dc_kpl_live4"] for d, c in zip(sd_arr, c6_arr)]
    pool["kpl_prior_15_180"] = [query_kpl_prior_15_180(d, c, di_v, kpl_maps) for d, c, di_v in zip(sd_arr, c6_arr, di_arr)]
    pool["kpl_in_plate"] = [(d, c) in kpl_maps["dc_kpl_plates"] for d, c in zip(sd_arr, c6_arr)]
    return pool


def _get_s45_f061_ref() -> dict[str, Any]:
    """Load exact S4.5+F061 daily returns and executed trade keys for correlation/overlap."""
    ctx = init_s45_context()
    base, rp = ctx["base"], ctx["base"]["raw_pit"]
    v2, v3 = assemble_with_hooks(ctx, _l4_mod(None, lambda p: (p["t1_margin_elig"] > 0.5).to_numpy(bool)))
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    s45_dr = {}
    for res in (r2, r3):
        for dt_s, dr_v in zip(res["cal"], res["dr"]):
            s45_dr[str(dt_s)[:10]] = float(dr_v)
    t_all = pd.concat([r2["tdf"], r3["tdf"]], ignore_index=True)
    exec_keys = {(str(r.buy_date)[:10], str(r.code6).zfill(6)) for r in t_all.itertuples(index=False)}
    return {"s45_dr": s45_dr, "exec_keys": exec_keys, "ctx": ctx, "v2": v2, "v3": v3, "r2": r2, "r3": r3}


def _eval_one_partb(
    sub: pd.DataFrame, cal: list[str], cal_d2i: dict[str, int], c300: np.ndarray, s45_ref: dict[str, Any],
    tag: str, trig: str, step: str, flt: str, sec: str,
) -> dict[str, Any]:
    """Compute full 5-year D15 + 2026H2 transient windows + S4.5 overlap/correlation."""
    r_full = run_single_slot_fast(sub, cal, cal_d2i, c300, "2021-01-04", "2026-12-10", need_dr=True)
    r_2124 = run_single_slot_fast(sub, cal, cal_d2i, c300, "2021-01-04", "2024-12-31")
    r_25 = run_single_slot_fast(sub, cal, cal_d2i, c300, "2025-01-01", "2025-12-31")
    r_26 = run_single_slot_fast(sub, cal, cal_d2i, c300, "2026-01-01", "2026-12-10")

    # 2026H2 transient windows
    h2_07 = run_single_slot_fast(sub, cal, cal_d2i, c300, "2026-07-01", "2026-12-10")
    h2_09 = run_single_slot_fast(sub, cal, cal_d2i, c300, "2026-09-01", "2026-12-10")
    h2_10 = run_single_slot_fast(sub, cal, cal_d2i, c300, "2026-10-01", "2026-12-10")
    h2_11 = run_single_slot_fast(sub, cal, cal_d2i, c300, "2026-11-01", "2026-12-10")

    # Pool DEW (80bps) for 21-24 and full
    dew_full = float(sub.groupby("buy_date")["net_ret_80"].mean().mean() * 100.0) if not sub.empty else 0.0
    sub_2124 = sub[sub["buy_date"] <= "2024-12-31"]
    dew_2124 = float(sub_2124.groupby("buy_date")["net_ret_80"].mean().mean() * 100.0) if not sub_2124.empty else 0.0

    # Overlap & daily correlation with S4.5+F061
    t_keys = r_full["keys"]
    ov_pct = round(sum(1 for k in t_keys if k in s45_ref["exec_keys"]) / len(t_keys) * 100.0, 1) if t_keys else 0.0
    s45_dr = s45_ref["s45_dr"]
    full_cal = [d for d in cal if "2021-01-04" <= d <= "2026-12-10"]
    common_idx = [i for i, d in enumerate(full_cal) if d in s45_dr]
    if len(common_idx) > 20 and r_full["dr80"] is not None:
        x = r_full["dr80"][common_idx]
        y = np.array([s45_dr[full_cal[i]] for i in common_idx], dtype=float)
        corr = float(np.corrcoef(x, y)[0, 1]) if (np.std(x) > 1e-12 and np.std(y) > 1e-12) else 0.0
    else:
        corr = 0.0

    return {
        "tag": tag, "trigger": trig, "step": step, "filter": flt, "sector": sec,
        "pool_n": int(len(sub)), "pool_dew%": round(dew_full, 2), "dew_2124%": round(dew_2124, 2),
        "full_n": r_full["n"], "full_wr%": r_full["wr%"], "full_plr": r_full["plr"], "full_mean%": r_full["mean80%"],
        "full_80x": r_full["nav80x"], "full_120x": r_full["nav120x"], "full_ex300x": r_full["ex300x"],
        "full_mdd%": r_full["mdd%"], "full_stTop1": r_full["stTop1_80x"],
        "y2124_n": r_2124["n"], "y2124_wr%": r_2124["wr%"], "y2124_80x": r_2124["nav80x"], "y2124_120x": r_2124["nav120x"], "y2124_ex300x": r_2124["ex300x"],
        "y25_n": r_25["n"], "y25_wr%": r_25["wr%"], "y25_80x": r_25["nav80x"], "y25_120x": r_25["nav120x"], "y25_ex300x": r_25["ex300x"],
        "oos26_n": r_26["n"], "oos26_wr%": r_26["wr%"], "oos26_plr": r_26["plr"],
        "oos26_80x": r_26["nav80x"], "oos26_120x": r_26["nav120x"], "oos26_ex300x": r_26["ex300x"], "oos26_mdd%": r_26["mdd%"],
        "h2_07_n": h2_07["n"], "h2_07_80x": h2_07["nav80x"], "h2_07_120x": h2_07["nav120x"], "h2_07_ex300": h2_07["ex300x"], "h2_07_st1": h2_07["stTop1_80x"], "h2_07_wr%": h2_07["wr%"],
        "h2_09_80x": h2_09["nav80x"], "h2_10_80x": h2_10["nav80x"], "h2_11_80x": h2_11["nav11"] if "nav11" in h2_11 else h2_11["nav80x"],
        "s45_ov%": ov_pct, "s45_corr": round(corr, 4),
    }


def _run_slot_fill_check(sub: pd.DataFrame, s45_ref: dict[str, Any], tag: str) -> dict[str, Any]:
    """Inject Part B standalone signals into S4.5+F061 at lower priority (prio=25, only fills idle S4.5 days)."""
    if sub.empty:
        return {"tag": tag, "m2_80x": np.nan, "m3_80x": np.nan, "oos26_80x": np.nan}
    ctx = s45_ref["ctx"]
    base, rp = ctx["base"], ctx["base"]["raw_pit"]
    # Format sub to match S4.5 candidate DataFrame
    import json as _json
    inj = pd.DataFrame({
        "buy_date": sub["buy_date"].astype(str),
        "buy_hhmm": 925,
        "exit_date": sub["exit_date"].astype(str),
        "exit_hhmm": sub["exit_hhmm"].astype(int),
        "code6": sub["code6"].astype(str).str.zfill(6),
        "name": sub["name"].astype(str),
        "sid": "s_fresh_rot",
        "strategy": "fresh_rot",
        "tier": "fresh_rot",
        "score": sub["amt_yi"].astype(float),
        "net_ret": sub["net_ret_80"].astype(float),
        "is_untrig": False,
        "mtm_pairs_json": [_json.dumps(m) for m in sub["mtm80"]],
        "tie_amt_bps": sub["amt_yi"].astype(float),
        "sig_date": sub["sig_date"].astype(str),
        "is_wide": True, "k_wide": 1, "k_nec": 1, "wide_tags": tag,
    })
    pm_h = {**base["pm_h"], "s_fresh_rot": 25.0}
    pm_l = {**base["pm_l"], "s_fresh_rot": 25.0}
    rk2 = jwc.make_joint_rank_key(pm_h, base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(pm_l, base["sp_l"], "arch_a")
    v2 = pd.concat([s45_ref["v2"], inj[inj["buy_date"] < "2025-01-01"]], ignore_index=True)
    v3 = pd.concat([s45_ref["v3"], inj[inj["buy_date"] >= "2025-01-01"]], ignore_index=True)
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")
    return {
        "tag": tag, "inj_m2_n": int((r2["tdf"]["sid"] == "s_fresh_rot").sum()),
        "m2_80x": m2["nav_80x"], "m2_mdd%": m2["mdd%"],
        "inj_m3_n": int((r3["tdf"]["sid"] == "s_fresh_rot").sum()),
        "m3_80x": m3["nav_80x"], "m3_mdd%": m3["mdd%"],
        "oos26_80x": m26["nav_80x"], "oos26_mdd%": m26["mdd%"],
    }


def main() -> None:
    t0 = time.time()
    sfc_df, dates, maps = build_sfc_pit_master()
    pool = preindex_mtm_rows(build_partb_master_pool(sfc_df, dates, maps), dates)
    cal_d2i = {d: i for i, d in enumerate(dates)}
    c300, _ = load_hs300_series(dates)
    s45_ref = _get_s45_f061_ref()
    print(f"[Part B Init] pool={len(pool):,} (1to2={(pool['streak']==1).sum():,}, 2to3={(pool['streak']==2).sum():,}) in {time.time()-t0:.1f}s", flush=True)

    # Triggers (on sig_date)
    triggers = {
        "SW2_Live3B": (pool["sw2_live_max_s"] >= 3),
        "SW2_Live4B": (pool["sw2_live_max_s"] >= 4),
        "SW2_PriorRes": (pool["gap_sw2_3b_15"].between(15, 180)) & (pool["sw2_zt_cnt"] >= 2),
        "SW2_PriorAny": (pool["gap_sw2_3b_15"].between(15, 180)),
        "SW2_Union": (pool["sw2_live_max_s"] >= 3) | ((pool["gap_sw2_3b_15"].between(15, 180)) & (pool["sw2_zt_cnt"] >= 2)),
        "KPL_Live3B": pool["kpl_live_3b"],
        "KPL_Live4B": pool["kpl_live_4b"],
        "KPL_Union": pool["kpl_live_3b"] | pool["kpl_prior_15_180"],
    }
    steps = {
        "1to2": (pool["streak"] == 1),
        "2to3": (pool["streak"] == 2),
        "1or2": pool["streak"].isin([1, 2]),
    }
    fresh_base = (~pool["old_sw2_top_15_180"]) & (pool["gap_self_3b"] > 180)
    filters = {
        "F0_Fresh": fresh_base,
        "F1_OHFree": fresh_base & (~pool["overhead_trapped_old"]) & (pool["close_to_h120"] >= 0.90),
        "F2_NH60": fresh_base & (pool["close_to_h60"] >= 0.995),
        "F3_Amt3_T8_25_Op1_7": fresh_base & (pool["amt_yi"] >= 3.0) & pool["turn_pct"].between(8.0, 25.0) & pool["b_open_ret"].between(0.01, 0.07),
        "F4_Amt5_T8_25_Op1_7": fresh_base & (pool["amt_yi"] >= 5.0) & pool["turn_pct"].between(8.0, 25.0) & pool["b_open_ret"].between(0.01, 0.07),
        "F5_NH60_Amt3_Op1_7": fresh_base & (pool["close_to_h60"] >= 0.995) & (pool["amt_yi"] >= 3.0) & pool["turn_pct"].between(8.0, 25.0) & pool["b_open_ret"].between(0.01, 0.07),
        "F6_NH60_Amt5_Op2_6": fresh_base & (pool["close_to_h60"] >= 0.995) & (pool["amt_yi"] >= 5.0) & pool["turn_pct"].between(8.0, 25.0) & pool["b_open_ret"].between(0.02, 0.06),
        "F7_OHFree_Amt5_Op1_7": fresh_base & (~pool["overhead_trapped_old"]) & (pool["close_to_h120"] >= 0.90) & (pool["amt_yi"] >= 5.0) & pool["turn_pct"].between(8.0, 25.0) & pool["b_open_ret"].between(0.01, 0.07),
        "F8_Amt10_Op1_7": fresh_base & (pool["amt_yi"] >= 10.0) & pool["b_open_ret"].between(0.01, 0.07),
        "F9_LowOp_Amt3": fresh_base & (pool["amt_yi"] >= 3.0) & pool["turn_pct"].between(8.0, 25.0) & pool["b_open_ret"].between(-0.03, 0.03),
    }
    sectors = {
        "ALL": pd.Series(True, index=pool.index),
        "泛消费": (pool["bucket"] == "泛消费"),
        "科技制造": pool["bucket"].isin(["科技TMT", "高端制造"]),
        "CMC": pool["bucket"].isin(["泛消费", "医药生物", "周期公用"]),
    }

    rows = []
    sub_cache: dict[str, pd.DataFrame] = {}
    # Evaluate focused structured grid:
    # A) All triggers x All steps x F0_Fresh x ALL (plus old_leader control on SW2_Live3B & SW2_Union)
    # B) Main triggers (SW2_Live3B, SW2_Live4B, SW2_Union, KPL_Live3B, KPL_Union) x (1to2, 2to3, 1or2) x all filters x ALL
    # C) Sector splits (泛消费 / 科技制造 / CMC) on key trigger x filter combos
    for tr_nm, tr_m in triggers.items():
        for st_nm, st_m in steps.items():
            for fl_nm, fl_m in filters.items():
                if tr_nm in ("SW2_PriorAny", "KPL_Live4B") and fl_nm not in ("F0_Fresh", "F3_Amt3_T8_25_Op1_7", "F5_NH60_Amt3_Op1_7"):
                    continue
                for sec_nm, sec_m in sectors.items():
                    if sec_nm != "ALL" and (tr_nm not in ("SW2_Live3B", "SW2_Union", "KPL_Live3B", "KPL_Union") or fl_nm not in ("F0_Fresh", "F2_NH60", "F3_Amt3_T8_25_Op1_7", "F5_NH60_Amt3_Op1_7", "F7_OHFree_Amt5_Op1_7")):
                        continue
                    tag = f"{tr_nm}__{st_nm}__{fl_nm}__{sec_nm}"
                    sub = pool[tr_m & st_m & fl_m & sec_m].copy()
                    row = _eval_one_partb(sub, dates, cal_d2i, c300, s45_ref, tag, tr_nm, st_nm, fl_nm, sec_nm)
                    rows.append(row)
                    sub_cache[tag] = sub

    # Control: Old leaders under SW2_Live3B & SW2_Union (1or2, ALL)
    for tr_nm in ("SW2_Live3B", "SW2_Union"):
        for st_nm, st_m in steps.items():
            tag = f"CTRL_OLD_{tr_nm}__{st_nm}"
            sub = pool[triggers[tr_nm] & st_m & pool["old_sw2_top_15_180"]].copy()
            rows.append(_eval_one_partb(sub, dates, cal_d2i, c300, s45_ref, tag, f"OLD_{tr_nm}", st_nm, "Old15_180", "ALL"))

    df_res = pd.DataFrame(rows)
    df_res.to_csv(HERE / "partB_standalone_fresh_rotation.csv", index=False)
    print(f"[Part B Grid DONE] total variants={len(df_res)} in {time.time()-t0:.1f}s", flush=True)

    # Print top 15 by 5-year full_80x and top 15 by 2026H2 h2_07_80x
    print("\n=== TOP 15 PART B BY 5Y FULL_80X ===", flush=True)
    cols_p = ["tag", "pool_n", "pool_dew%", "full_n", "full_wr%", "full_80x", "full_120x", "full_ex300x", "full_mdd%", "full_stTop1", "y2124_80x", "y25_80x", "oos26_80x", "h2_07_80x", "s45_ov%", "s45_corr"]
    print(df_res.sort_values("full_80x", ascending=False).head(15)[cols_p].to_string(index=False), flush=True)
    print("\n=== TOP 15 PART B BY 2026H2 (07-01..12-10) 80X ===", flush=True)
    cols_h2 = ["tag", "h2_07_n", "h2_07_wr%", "h2_07_80x", "h2_07_120x", "h2_07_ex300", "h2_07_st1", "h2_09_80x", "h2_10_80x", "h2_11_80x", "full_80x", "y2124_80x", "y25_80x", "oos26_80x", "s45_corr"]
    print(df_res[df_res["h2_07_n"] >= 5].sort_values("h2_07_80x", ascending=False).head(15)[cols_h2].to_string(index=False), flush=True)

    # Slot-fill check for top 5 full_80x and top 3 h2_07_80x
    cand_tags = list(dict.fromkeys(
        df_res.sort_values("full_80x", ascending=False).head(5)["tag"].tolist()
        + df_res[df_res["h2_07_n"] >= 5].sort_values("h2_07_80x", ascending=False).head(3)["tag"].tolist()
    ))
    sf_rows = [_run_slot_fill_check(sub_cache[tg], s45_ref, tg) for tg in cand_tags if tg in sub_cache]
    sf_df = pd.DataFrame(sf_rows)
    sf_df.to_csv(HERE / "partB_slotfill_s45.csv", index=False)
    print("\n=== PART B SLOT-FILL INTO S4.5+F061 (BASE M2=39447.71, M3=142154.45, 26=501.05) ===", flush=True)
    print(sf_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
