#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_s43_merged_backtest.py — Exact S4.3 & S4.3+W1 dual-baseline showdown + trade-diff & chain-luck audit."""
from __future__ import annotations

import json
import pickle
import time
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

import _w2a_common as wc  # noqa: E402
import _w2a_s43_helper as sh  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL, REBUILD_PKL, load_daily_ashare  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import _ice_lib as il  # noqa: E402
import _wave1c_lib as wlib  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4_l3  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402


def _eval_s43(r30: dict, r80: dict, baseline: str, scheme: str, extra: dict) -> dict[str, Any]:
    wins = [("25", "2025-01-02", "2025-12-31"), ("26a", "2026-01-01", "2026-09-30"),
            ("26b", "2026-10-15", "2026-12-03"), ("26", "2026-01-01", "2026-12-03"),
            ("2Y", "2025-01-02", "2026-12-03")]
    row: dict[str, Any] = {"baseline": baseline, "scheme": scheme, **extra}
    for wn, lo, hi in wins:
        m80 = wlib.calc_nav_metrics(r80["dr"], r80["c300"], r80["tdf"], r80["cal"], lo, hi)
        row[f"{wn}_n"] = m80["n"]
        row[f"{wn}_80x"] = m80["nav_x"]
        row[f"{wn}_ex300x"] = m80["ex300_x"]
        row[f"{wn}_ex3x"] = m80["ex3_x"]
        row[f"{wn}_mdd"] = m80["mdd%"]
        row[f"{wn}_cal"] = m80["calmar"]
        row[f"{wn}_wr"] = m80["wr%"]
    row["2Y_30x"] = wlib.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], "2025-01-02", "2026-12-03")["nav_x"]
    return row


def _sim_2124_is(cal_all: list[str], d80: pd.DataFrame) -> tuple[float, int, float, float]:
    """Quick 2021-11-16..2024-12-31 legacy merged check on the 6 pre-2025 strategies."""
    cal = [d for d in cal_all if "2021-11-16" <= d <= "2024-12-31"]
    T, d2i = len(cal), {d: i for i, d in enumerate(cal)}
    rank_fn = s2b.make_custom_rank_key(s4_l3.S42_PRIO, "s4_default", None)
    sub = d80[(d80["buy_date"] >= "2021-11-16") & (d80["buy_date"] <= "2024-12-31")].copy()
    by_dt: dict[str, list[dict]] = defaultdict(list)
    for r in sub.to_dict("records"):
        by_dt[str(r["buy_date"])[:10]].append(r)
    taken, cur_ed, cur_eh = [], "", 0
    for dt in cal:
        elig = [r for r in by_dt.get(dt, []) if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
        if not elig:
            continue
        elig.sort(key=lambda r: rank_fn(r, dt, None))
        ch = elig[0]
        if bool(ch.get("is_untrig", False)):
            cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
            continue
        segs = json.loads(ch["mtm_pairs_json"]) if isinstance(ch["mtm_pairs_json"], str) else ch["mtm_pairs_json"]
        rec = dict(ch)
        rec["mtm_segs"] = [(d2i[str(ds)[:10]], float(m)) for ds, m in segs if str(ds)[:10] in d2i]
        taken.append(rec)
        cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
    dm = np.ones(T, dtype=np.float64)
    for rec in taken:
        for ti, mv in rec["mtm_segs"]:
            dm[ti] *= float(mv)
    dr = dm - 1.0
    cv = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0) if len(cv) else 0.0
    rets = np.array([float(r["net_ret"]) for r in taken], dtype=float)
    wr = float(np.mean(rets > 0) * 100.0) if len(rets) else 0.0
    return round(float(np.prod(1.0 + dr)), 2), len(taken), round(wr, 2), round(mdd, 2)


def _strip_chain_luck(tdf_base: pd.DataFrame, tdf_var: pd.DataFrame) -> tuple[float, float, int, int, list[dict]]:
    """
    Separate direct-signal swaps (same buy_date or same sid+date) vs downstream cascade swaps.
    Compute de-lucked 2Y multiple by stripping cascade-unlocked positive outliers (> +15%)
    when those trades came from slot timing rather than direct factor changes.
    """
    bk = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in tdf_base.itertuples(index=False)}
    vk = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in tdf_var.itertuples(index=False)}
    dr_keys = sorted(set(bk) - set(vk))
    ad_keys = sorted(set(vk) - set(bk))
    dr_dts = {k[0] for k in dr_keys}
    ad_dts = {k[0] for k in ad_keys}

    diffs = []
    b_mult = float(np.prod(1.0 + tdf_base["net_ret"].to_numpy(float)))
    v_mult = float(np.prod(1.0 + tdf_var["net_ret"].to_numpy(float)))
    cascade_factor = 1.0
    for k in dr_keys:
        is_direct = k[0] in ad_dts or True  # note a drop on date d starts a chain; classify by whether same-date alt existed
        diffs.append({"act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": bk[k][0],
                      "ret80%": round(bk[k][1] * 100, 2), "same_dt_pair": k[0] in ad_dts})
    for k in ad_keys:
        ret_v = vk[k][1]
        is_same_dt = k[0] in dr_dts
        diffs.append({"act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": vk[k][0],
                      "ret80%": round(ret_v * 100, 2), "same_dt_pair": is_same_dt})
        # Pure cascade outlier: added on a date with no drop AND unrelated strategy slot opening (ret > 0)
        if not is_same_dt and ret_v > 0.10:
            cascade_factor *= (1.0 + ret_v)
    delucked_mult = v_mult / cascade_factor
    return round(v_mult, 2), round(delucked_mult, 2), len(dr_keys), len(ad_keys), diffs


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    enr = pickle.load(open(wlib.CACHE_DIR / "s41_enriched_with_abn.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    def _prep_base(df_in: pd.DataFrame) -> pd.DataFrame:
        d = s5.apply_live_c2(s5.attach_live_helper_daybyday(df_in, prev_m), 8.0)
        mcols = ["sid", "buy_date", "code6"] + sh.ABN_COLS
        src = df_in[mcols].drop_duplicates(["sid", "buy_date", "code6"])
        d = d.drop(columns=[c for c in sh.ABN_COLS if c in d.columns]).merge(src, on=["sid", "buy_date", "code6"], how="left")
        im = d[["sig_date"]].merge(dm[["date", "mkt_ice_3d_max"]], left_on="sig_date", right_on="date", how="left")
        d["mkt_ice_3d_max"] = im["mkt_ice_3d_max"].fillna(0).to_numpy(int)
        return d

    d30_0, d80_0 = _prep_base(enr["df30_9"]), _prep_base(enr["df80_9"])
    ref30, ref80 = sh.build_ref_lookups(d30_0), sh.build_ref_lookups(d80_0)
    bps_lu = assets["bps_lu"]
    rk_live = s2b.make_custom_rank_key(s4_l3.S42_PRIO, "s4_default", None)
    prio_3to5 = {**s4_l3.S42_PRIO, "s_4to5": 1.0}
    rk_3to5 = s2b.make_custom_rank_key(prio_3to5, "s4_default", None)

    # Load W2A caches & builders
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf80_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf30_all.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf80_all.get("1to2", [])}
    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")

    d12 = pickle.load(open(wc.CACHE_DIR / "w2a_1to2_data.pkl", "rb"))
    d23 = pickle.load(open(wc.CACHE_DIR / "w2a_2to3_data.pkl", "rb"))
    d34 = pickle.load(open(wc.CACHE_DIR / "w2a_3to4_data.pkl", "rb"))
    d45 = pickle.load(open(wc.CACHE_DIR / "w2a_4to5_data.pkl", "rb"))
    abn_cache: dict = {}

    # Precompute each strategy override rows once per variant
    o12 = {v: sh.get_1to2_s43_rows(d12, s42, p_trib, tf30_12, tf80_12, v, ref30, ref80, bps_lu, prev_m, dm, abn_cache)
           for v in ("BASE", "CLEAN_NO_STRUCT_NO_FBDOM", "BOOM_RZQ8", "CLEAN_PLUS_BOOM8")}
    o23 = {v: sh.get_2to3_s43_rows(d23, s42, ra_full, p_trib, df_d18, v, ref30, ref80, bps_lu, prev_m, dm, abn_cache)
           for v in ("BASE", "DROP_P43", "DROP_P43_U5")}
    o34 = {v: sh.get_3to4_s43_rows(d34, s42, v, ref30, ref80, bps_lu, prev_m, dm, abn_cache)
           for v in ("BASE", "DROP_T17", "DROP_T17_BOOM_RZQ4", "CLEAN6")}
    o45 = {v: sh.get_4to5_s43_rows(d45, v, ref30, ref80, bps_lu, prev_m, dm, abn_cache)
           for v in ("BASE", "CLEAN_DROP_LH_OBC", "CLEAN_HALF_QUANT", "CLEAN_DROP_QUANT")}

    def _build_df(ov: dict[str, tuple[list[dict], list[dict]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
        drop_sids = list(ov.keys())
        k30 = d30_0[~d30_0["sid"].isin(drop_sids)].copy()
        k80 = d80_0[~d80_0["sid"].isin(drop_sids)].copy()
        a30 = [r for v30, _ in ov.values() for r in v30]
        a80 = [r for _, v80 in ov.values() for r in v80]
        out30 = pd.concat([k30, pd.DataFrame(a30)], ignore_index=True) if a30 else k30
        out80 = pd.concat([k80, pd.DataFrame(a80)], ignore_index=True) if a80 else k80
        # Apply C2 on s_2to3 (sv_org_60d >= 20)
        out30 = out30[~((out30["sid"] == "s_2to3") & (out30["sv_org_60d"].fillna(0) >= 20))].reset_index(drop=True)
        out80 = out80[~((out80["sid"] == "s_2to3") & (out80["sv_org_60d"].fillna(0) >= 20))].reset_index(drop=True)
        return out30, out80

    schemes = [
        ("00_ENR_RAW", {}, rk_live),
        ("01_W2A_BASE_1to2", {"s_1to2": o12["BASE"]}, rk_live),
        ("02_W2A_BASE_2to3", {"s_2to3": o23["BASE"]}, rk_live),
        ("03_W2A_BASE_3to4", {"s_3to4": o34["BASE"]}, rk_live),
        ("04_W2A_BASE_4to5", {"s_4to5": o45["BASE"]}, rk_live),
        ("05_W2A_BASE_ALL4", {"s_1to2": o12["BASE"], "s_2to3": o23["BASE"], "s_3to4": o34["BASE"], "s_4to5": o45["BASE"]}, rk_live),
        ("06_1to2_Clean_NoStructNoFb", {"s_1to2": o12["CLEAN_NO_STRUCT_NO_FBDOM"]}, rk_live),
        ("07_1to2_BoomRZQ8", {"s_1to2": o12["BOOM_RZQ8"]}, rk_live),
        ("08_1to2_Clean_BoomRZQ8", {"s_1to2": o12["CLEAN_PLUS_BOOM8"]}, rk_live),
        ("09_2to3_DropP43", {"s_2to3": o23["DROP_P43"]}, rk_live),
        ("10_2to3_DropP43_U5", {"s_2to3": o23["DROP_P43_U5"]}, rk_live),
        ("11_3to4_DropT17", {"s_3to4": o34["DROP_T17"]}, rk_live),
        ("12_3to4_DropT17_BoomRZQ4", {"s_3to4": o34["DROP_T17_BOOM_RZQ4"]}, rk_live),
        ("13_3to4_Clean6Dropped", {"s_3to4": o34["CLEAN6"]}, rk_live),
        ("14_4to5_DropLhObc", {"s_4to5": o45["CLEAN_DROP_LH_OBC"]}, rk_live),
        ("15_4to5_HalfQuant", {"s_4to5": o45["CLEAN_HALF_QUANT"]}, rk_live),
        ("16_4to5_DropQuant", {"s_4to5": o45["CLEAN_DROP_QUANT"]}, rk_live),
        ("17_LADDER_34_45_Clean", {"s_3to4": o34["DROP_T17_BOOM_RZQ4"], "s_4to5": o45["CLEAN_HALF_QUANT"]}, rk_live),
        ("18_ALL4_Clean_Strict", {"s_1to2": o12["CLEAN_NO_STRUCT_NO_FBDOM"], "s_2to3": o23["DROP_P43_U5"], "s_3to4": o34["DROP_T17"], "s_4to5": o45["CLEAN_HALF_QUANT"]}, rk_live),
        ("19_ALL4_Clean_PlusBoom", {"s_1to2": o12["CLEAN_PLUS_BOOM8"], "s_2to3": o23["DROP_P43_U5"], "s_3to4": o34["DROP_T17_BOOM_RZQ4"], "s_4to5": o45["CLEAN_HALF_QUANT"]}, rk_live),
        ("20_ALL4_PlusBoom_3to5Prio1", {"s_1to2": o12["CLEAN_PLUS_BOOM8"], "s_2to3": o23["DROP_P43_U5"], "s_3to4": o34["DROP_T17_BOOM_RZQ4"], "s_4to5": o45["CLEAN_HALF_QUANT"]}, rk_3to5),
    ]

    res_rows, diff_rows = [], []
    for b_name, use_w1 in [("BASE_S43_LIVE", False), ("BASE_S43_W1", True)]:
        tdf_by_sch: dict[str, pd.DataFrame] = {}
        for sch, ov, rk_fn in schemes:
            d30, d80 = _build_df(ov) if ov else (d30_0.copy(), d80_0.copy())
            if use_w1:
                m30 = h7.build_filter_mask(d30, ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], True)
                m80 = h7.build_filter_mask(d80, ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], True)
                d30, d80 = d30[~m30].reset_index(drop=True), d80[~m80].reset_index(drop=True)
            r30, r80 = s2b.run_9strat_slot_sim(assets, d30, d80, rk_fn, lo_dt="2025-01-02", hi_dt="2026-12-03")
            tdf_by_sch[sch] = r80["tdf"]
            if sch.startswith(("01_", "02_", "03_", "04_", "05_")):
                ref_cmp = tdf_by_sch["00_ENR_RAW"]
            elif sch.startswith(("06_", "07_", "08_")):
                ref_cmp = tdf_by_sch["01_W2A_BASE_1to2"]
            elif sch.startswith(("09_", "10_")):
                ref_cmp = tdf_by_sch["02_W2A_BASE_2to3"]
            elif sch.startswith(("11_", "12_", "13_")):
                ref_cmp = tdf_by_sch["03_W2A_BASE_3to4"]
            elif sch.startswith(("14_", "15_", "16_")):
                ref_cmp = tdf_by_sch["04_W2A_BASE_4to5"]
            elif sch.startswith(("17_", "18_", "19_", "20_")):
                ref_cmp = tdf_by_sch["05_W2A_BASE_ALL4"]
            else:
                ref_cmp = None
            _, deluck_x, dn, an, diffs = _strip_chain_luck(ref_cmp, r80["tdf"]) if ref_cmp is not None else (0.0, 0.0, 0, 0, [])
            is_x, is_n, is_wr, is_mdd = _sim_2124_is(s42["cal"], d80) if sch in ("00_ENR_RAW", "05_W2A_BASE_ALL4", "17_LADDER_34_45_Clean", "18_ALL4_Clean_Strict", "19_ALL4_Clean_PlusBoom") else (np.nan, np.nan, np.nan, np.nan)
            res_rows.append(_eval_s43(r30, r80, b_name, sch, {
                "drop_n": dn, "add_n": an, "2Y_deluck80x": deluck_x,
                "21_24_80x": is_x, "21_24_n": is_n, "21_24_wr": is_wr, "21_24_mdd": is_mdd,
            }))
            for df_r in diffs:
                diff_rows.append({"baseline": b_name, "scheme": sch, **df_r})

    res_df = pd.DataFrame(res_rows)
    res_df.to_csv(wc.OUT_DIR / "s43_merged_results.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(wc.OUT_DIR / "s43_trade_diffs.csv", index=False)
    pcols = ["baseline", "scheme", "drop_n", "add_n", "25_80x", "26_80x", "26_ex3x", "2Y_80x", "2Y_deluck80x", "2Y_ex3x", "2Y_mdd", "2Y_cal", "2Y_30x", "21_24_80x"]
    print(res_df[pcols].to_string(index=False))
    print(f"[step3 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
