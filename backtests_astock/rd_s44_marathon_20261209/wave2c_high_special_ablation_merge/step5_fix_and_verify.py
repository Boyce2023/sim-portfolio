#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_fix_and_verify.py — Fix W1 A3/A4 swap parity & 5Y double-CB, plus test s_5ban 26Full, duli_4b Oct15+ & fangong in S4.3."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w2c_lib as w2c  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step1_shigh_ablation as s1  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step3_fangong_ablation_and_relax as s3  # noqa: E402
import step4_family_merge_and_dual_s43 as s4_m  # noqa: E402


def run_part_a_5y_clean(hv_sim: pd.DataFrame, df_abn: pd.DataFrame, px_b: dict[str, Any], lu_5m: dict[tuple[str, str], np.ndarray], hs_map: dict[str, float]) -> None:
    """Clean 5Y single-slot High-Dragon family merge WITHOUT double-applying CB."""
    cal_5y = sorted([d for d in hs_map.keys() if "2022-01-04" <= d <= "2026-12-03"])
    m_s4 = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & df_abn["t1_days_since_last_zt"].between(1, 2) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    m_s3 = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)

    _, _, s4_5y = s4_m.build_abn12_records_both_fees(df_abn[m_s4], px_b, cal_5y)
    _, _, s3_5y = s4_m.build_abn12_records_both_fees(df_abn[m_s3], px_b, cal_5y)
    sh_raw = s1.make_shigh_records(hv_sim)
    sh_raw_zt = s4_m.convert_shigh_to_ztride93(sh_raw, px_b, lu_5m, cal_5y)
    sh_raw_nous = s1.make_shigh_records(hv_sim, use_us_veto=False)
    sh_raw_opt = s1.make_shigh_records(hv_sim, use_us_veto=False, drop_factors=["f_kpl_theme"])
    sh_raw_opt_zt = s4_m.convert_shigh_to_ztride93(sh_raw_opt, px_b, lu_5m, cal_5y)

    p_sh_first = lambda r: (0 if r["sid"] == "s_high" else 1, -float(r["score"]), int(r["buy_hhmm"]), -float(r.get("tie_amt_bps", 0.0)), str(r["code6"]))
    p_abn_first = lambda r: (0 if r["sid"] == "s_abn12" else 1, -float(r["score"]), int(r["buy_hhmm"]), -float(r.get("tie_amt_bps", 0.0)), str(r["code6"]))

    configs = [
        ("01_sHigh_Native_CB0", sh_raw, False, p_sh_first),
        ("02_sHigh_Native_CB1", sh_raw, True, p_sh_first),
        ("03_sHigh_ZTR93_CB0", sh_raw_zt, False, p_sh_first),
        ("04_sHigh_ZTR93_CB1", sh_raw_zt, True, p_sh_first),
        ("05_sHigh_DropUs_CB1", sh_raw_nous, True, p_sh_first),
        ("06_sHigh_DropUsNoTheme_CB1", sh_raw_opt, True, p_sh_first),
        ("07_sAbn12_S4Pure_CB0", s4_5y, False, p_sh_first),
        ("08_sAbn12_S4Pure_CB1", s4_5y, True, p_sh_first),
        ("09_sAbn12_S3Pure_CB0", s3_5y, False, p_sh_first),
        ("10_sAbn12_S3Pure_CB1", s3_5y, True, p_sh_first),
        ("11_Merge_sHighNative_S4Pure_CB0", pd.concat([sh_raw, s4_5y], ignore_index=True), False, p_sh_first),
        ("12_Merge_sHighNative_S4Pure_CB1", pd.concat([sh_raw, s4_5y], ignore_index=True), True, p_sh_first),
        ("13_Merge_sHighZTR93_S4Pure_CB0", pd.concat([sh_raw_zt, s4_5y], ignore_index=True), False, p_sh_first),
        ("14_Merge_sHighZTR93_S4Pure_CB1", pd.concat([sh_raw_zt, s4_5y], ignore_index=True), True, p_sh_first),
        ("15_Merge_sHighOpt_S4Pure_CB1", pd.concat([sh_raw_opt, s4_5y], ignore_index=True), True, p_sh_first),
        ("16_Merge_sHighOptZTR93_S4Pure_CB1", pd.concat([sh_raw_opt_zt, s4_5y], ignore_index=True), True, p_sh_first),
        ("17_Merge_sHighZTR93_S4Pure_AbnFirst_CB1", pd.concat([sh_raw_zt, s4_5y], ignore_index=True), True, p_abn_first),
        ("18_Merge_sHighNative_S3Pure_CB1", pd.concat([sh_raw, s3_5y], ignore_index=True), True, p_sh_first),
    ]
    rows = []
    for nm, cdf, cb_f, pfn in configs:
        r30, r80 = w2c.run_single_slot_5y(cdf, cal_5y, hs_map, prio_fn=pfn, use_cb=cb_f)
        rows.extend(w2c.eval_5y_periods(r30, r80, nm))
    pd.DataFrame(rows).to_csv(w2c.OUT_DIR / "step5_family_merge_5y_clean.csv", index=False)


def build_fangong_0409_drop_t0yz_patch(bundle: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact 2026-04-09 s_fangong basket record when dropping M4_t0_yizi_cnt penalty (replacing *ST航图 with 迅捷兴)."""
    fm = pd.read_parquet(w2c.SIM / "backtests_astock/v22_fangong_scorecard_20261201/data/fangong_master_pit.parquet")
    sub = fm[(fm["t0_date"] == "2026-04-08") & fm["code6"].isin(["301232", "300475", "688655"])].copy()
    cal = bundle["cal_full"]
    d2i = {d: i for i, d in enumerate(cal)}
    b30, b80, _ = bundle["live_9"]
    orig_0409_80 = b80[(b80["sid"] == "s_fangong") & (b80["buy_date"] == "2026-04-09")].iloc[0].to_dict()
    orig_0409_30 = b30[(b30["sid"] == "s_fangong") & (b30["buy_date"] == "2026-04-09")].iloc[0].to_dict()

    # Reconstruct daily MTM of [301232, 300475, 688655] from buy_date (2026-04-09) to exit_date_h5 (2026-04-16)
    sfc = pd.read_parquet(w2c.SFC_PQ, columns=["date", "code6", "open", "adj_close", "qfq_factor"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["code6"].isin(["301232", "300475", "688655"]) & sfc["date"].between("2026-04-09", "2026-04-16")].sort_values(["code6", "date"])

    dts = [d for d in cal if "2026-04-09" <= d <= "2026-04-16"]
    def _build_rec(templ: dict[str, Any], fee_rt: float) -> dict[str, Any]:
        # Equal-weight basket daily NAV across 3 names
        nav_legs = []
        for c6 in ["301232", "300475", "688655"]:
            g = sfc[sfc["code6"] == c6].set_index("date")
            b_ao = float(g.loc["2026-04-09", "open"] / g.loc["2026-04-09", "qfq_factor"])
            curve = []
            for k, dt in enumerate(dts):
                ac = float(g.loc[dt, "adj_close"])
                if k == len(dts) - 1:
                    curve.append(ac * (1.0 - fee_rt) / b_ao)
                else:
                    curve.append(ac / b_ao)
            nav_legs.append(curve)
        b_nav = np.mean(nav_legs, axis=0)
        segs = [[dts[0], float(b_nav[0])]] + [[dts[k], float(b_nav[k] / b_nav[k - 1])] for k in range(1, len(dts))]
        rec = dict(templ)
        rec["code6"] = "301232|300475|688655"
        rec["name"] = "飞沃科技|香农芯创|迅捷兴"
        rec["net_ret"] = float(b_nav[-1] - 1.0)
        rec["mtm_pairs_json"] = json.dumps(segs)
        return rec

    return _build_rec(orig_0409_30, 0.0030), _build_rec(orig_0409_80, 0.0080)


def run_part_b_dual_s43_clean(
    bundle: dict[str, Any], hv_sim: pd.DataFrame, df_abn: pd.DataFrame, d4: pd.DataFrame, df5: pd.DataFrame, px_b: dict[str, Any], lu_5m: dict[tuple[str, str], np.ndarray],
) -> None:
    cal_full = bundle["cal_full"]
    m_s4 = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & df_abn["t1_days_since_last_zt"].between(1, 2) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    m_s3 = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    s4_no0625 = m_s4 & ~((df_abn["buy_d"] == "2026-06-25") & (df_abn["code6"] == "600397"))

    abn_s4_30, abn_s4_80, _ = s4_m.build_abn12_records_both_fees(df_abn[m_s4], px_b, cal_full)
    abn_s4n_30, abn_s4n_80, _ = s4_m.build_abn12_records_both_fees(df_abn[s4_no0625], px_b, cal_full)
    abn_s3_30, abn_s3_80, _ = s4_m.build_abn12_records_both_fees(df_abn[m_s3], px_b, cal_full)

    # duli_4b ONLY in its 2026.10.15+ applicable window
    d4_oct_ztr_30 = s4_m.build_duli4b_s43_records(d4, cal_full, "zt_ride", 0.0030, oct15_only=True)
    d4_oct_ztr_80 = s4_m.build_duli4b_s43_records(d4, cal_full, "zt_ride", 0.0080, oct15_only=True)
    d4_oct_t1_30 = s4_m.build_duli4b_s43_records(d4, cal_full, "t1_close", 0.0030, oct15_only=True)
    d4_oct_t1_80 = s4_m.build_duli4b_s43_records(d4, cal_full, "t1_close", 0.0080, oct15_only=True)

    # s_high variants (CB=True matched & NoCB raw)
    sh_cb_base = s4_m.build_shigh_cb_matched(hv_sim, pd.DataFrame())
    sh_cb_nous = s4_m.build_shigh_cb_matched(hv_sim, pd.DataFrame(), use_us_veto=False)
    sh_cb_nkm = s4_m.build_shigh_cb_matched(hv_sim, pd.DataFrame(), drop_factors=["f_kpl_theme"])
    sh_cb_nous_nkm = s4_m.build_shigh_cb_matched(hv_sim, pd.DataFrame(), use_us_veto=False, drop_factors=["f_kpl_theme"])
    sh_cb_reg6 = s4_m.build_shigh_cb_matched(hv_sim, pd.DataFrame(), reg_risk_bonus=6)
    sh_nocb_base = s1.make_shigh_records(hv_sim)
    sh_nocb_nous = s1.make_shigh_records(hv_sim, use_us_veto=False)
    sh_nocb_reg6 = s1.make_shigh_records(hv_sim, reg_risk_bonus=6)
    sh_cb_ztr = s4_m.convert_shigh_to_ztride93(sh_cb_base, px_b, lu_5m, sorted(px_b["sh_map"].keys()))

    fg30_patch, fg80_patch = build_fangong_0409_drop_t0yz_patch(bundle)

    mkt_t_map = dict(zip(df5["buy_date"].astype(str) + "|" + df5["code6"].astype(str), df5["mkt_t"]))
    yizi_map = dict(zip(df5["buy_date"].astype(str) + "|" + df5["code6"].astype(str), df5["yizi_max_run_5b"]))
    rt_map = dict(zip(df5["buy_date"].astype(str) + "|" + df5["code6"].astype(str), df5["real_turn_sig"]))

    rows, diff_rows = [], []
    for scope in ("live_9", "live_t0", "w1_9", "w1_t0"):
        b30, b80, base_prio = bundle[scope]
        rk_b = s2b.make_custom_rank_key(base_prio, "s4_default", None)
        r0_30, r0_80 = s2b.run_9strat_slot_sim(bundle["assets"], b30, b80, rk_b, "2025-01-02", "2026-12-03")
        rows.append(w2c.eval_s43_curve(r0_30, r0_80, scope, "00_BASE"))
        base_keys = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r0_80["tdf"].itertuples(index=False)}
        b30_noh, b80_noh = b30[b30["sid"] != "s_high"].copy(), b80[b80["sid"] != "s_high"].copy()

        def _eval(tag: str, d30: pd.DataFrame, d80: pd.DataFrame, pmap: dict[str, float]) -> None:
            if scope.startswith("w1_"):
                m30 = h7.build_filter_mask(d30, w2c.W1_RULES, True)
                m80 = h7.build_filter_mask(d80, w2c.W1_RULES, True)
                d30, d80 = d30[~m30].copy(), d80[~m80].copy()
            rk = s2b.make_custom_rank_key(pmap, "s4_default", None)
            r30, r80 = s2b.run_9strat_slot_sim(bundle["assets"], d30, d80, rk, "2025-01-02", "2026-12-03")
            ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80["tdf"].itertuples(index=False)}
            dr, ad = sorted(set(base_keys) - set(ck)), sorted(set(ck) - set(base_keys))
            rows.append(w2c.eval_s43_curve(r30, r80, scope, tag, {"drop_n": len(dr), "add_n": len(ad)}))
            for k in dr:
                diff_rows.append({"scope": scope, "scheme": tag, "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": base_keys[k][0], "ret80%": base_keys[k][1]})
            for k in ad:
                diff_rows.append({"scope": scope, "scheme": tag, "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ck[k][0], "ret80%": ck[k][1]})

        for tag, sh_df in [
            ("01_sHigh_CB_PITBase", sh_cb_base),
            ("01b_sHigh_NoCB_PITBase", sh_nocb_base),
            ("02_sHigh_CB_DropUsVeto", sh_cb_nous),
            ("02b_sHigh_NoCB_DropUsVeto", sh_nocb_nous),
            ("03_sHigh_CB_RegRisk6", sh_cb_reg6),
            ("03b_sHigh_NoCB_RegRisk6", sh_nocb_reg6),
            ("04_sHigh_CB_DropKplTheme", sh_cb_nkm),
            ("05_sHigh_CB_DropUs_NoTheme", sh_cb_nous_nkm),
            ("06_sHigh_CB_ZTRide93", sh_cb_ztr),
        ]:
            _eval(tag, pd.concat([b30_noh, s1.to_s43_records(sh_df, "030")], ignore_index=True),
                  pd.concat([b80_noh, s1.to_s43_records(sh_df, "080")], ignore_index=True), base_prio)

        for tag, a30, a80, pv in [
            ("10_Abn12_S4Pure_P14", abn_s4_30, abn_s4_80, 14.0),
            ("10d_Abn12_S4Pure_P14_No0625", abn_s4n_30, abn_s4n_80, 14.0),
            ("11_Abn12_S4Pure_P55_No0625", abn_s4n_30, abn_s4n_80, 5.5),
            ("12_Abn12_S4Pure_P20_No0625", abn_s4n_30, abn_s4n_80, 2.0),
            ("13_Abn12_S3Pure_P14", abn_s3_30, abn_s3_80, 14.0),
        ]:
            _eval(tag, pd.concat([b30, a30], ignore_index=True), pd.concat([b80, a80], ignore_index=True), {**base_prio, "s_abn12": pv})

        _eval("10b_Abn12_S4Pure_P14_p_sHighDropUs",
              pd.concat([b30_noh, s1.to_s43_records(sh_cb_nous, "030"), abn_s4_30], ignore_index=True),
              pd.concat([b80_noh, s1.to_s43_records(sh_cb_nous, "080"), abn_s4_80], ignore_index=True),
              {**base_prio, "s_abn12": 14.0})
        _eval("10c_Abn12_S4Pure_P14_p_sHighNoTheme",
              pd.concat([b30_noh, s1.to_s43_records(sh_cb_nkm, "030"), abn_s4_30], ignore_index=True),
              pd.concat([b80_noh, s1.to_s43_records(sh_cb_nkm, "080"), abn_s4_80], ignore_index=True),
              {**base_prio, "s_abn12": 14.0})

        for tag, d3, d8, pv in [
            ("30_Duli4B_Oct15_ZTR_P14", d4_oct_ztr_30, d4_oct_ztr_80, 14.0),
            ("31_Duli4B_Oct15_T1_P14", d4_oct_t1_30, d4_oct_t1_80, 14.0),
            ("32_Duli4B_Oct15_ZTR_P025", d4_oct_ztr_30, d4_oct_ztr_80, 0.25),
            ("33_Duli4B_Oct15_T1_P025", d4_oct_t1_30, d4_oct_t1_80, 0.25),
        ]:
            _eval(tag, pd.concat([b30, d3], ignore_index=True), pd.concat([b80, d8], ignore_index=True), {**base_prio, "s_duli_4b": pv})

        # s_fangong Drop M4_t0_yizi_cnt (updates 2026-04-09 basket)
        b30_fg = b30[~((b30["sid"] == "s_fangong") & (b30["buy_date"] == "2026-04-09"))].copy()
        b80_fg = b80[~((b80["sid"] == "s_fangong") & (b80["buy_date"] == "2026-04-09"))].copy()
        _eval("40_Fangong_DropM4T0Yz",
              pd.concat([b30_fg, pd.DataFrame([fg30_patch])], ignore_index=True),
              pd.concat([b80_fg, pd.DataFrame([fg80_patch])], ignore_index=True), base_prio)

        if scope.endswith("t0"):
            k30 = b30["buy_date"].astype(str) + "|" + b30["code6"].astype(str)
            k80 = b80["buy_date"].astype(str) + "|" + b80["code6"].astype(str)
            for tnm, cond_fn in [
                ("20_s5ban_Lt22T", lambda s: s.map(mkt_t_map).fillna(0) >= 2.2),
                ("21_s5ban_YiziLE2", lambda s: s.map(yizi_map).fillna(0) >= 3),
                ("22_s5ban_RT40", lambda s: s.map(rt_map).fillna(999) < 40.0),
            ]:
                m3 = ~((b30["sid"] == "s_5ban") & cond_fn(k30))
                m8 = ~((b80["sid"] == "s_5ban") & cond_fn(k80))
                _eval(tnm, b30[m3].copy(), b80[m8].copy(), base_prio)

    # Counterfactual Full-2026 s_5ban on w1_9 & live_9 (test 2026-01-01..2026-12-03 Tier0 full-year!)
    enr = bundle["enr"]
    d5_sz = enr["df_5b"][enr["df_5b"]["actionable_sz_avoid_sw"]].copy()
    t5_30 = h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", bundle["dm"], "2026-01-01", "2026-12-03", False)
    t5_80 = h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", bundle["dm"], "2026-01-01", "2026-12-03", True)
    for sc in ("live_9", "w1_9"):
        b30, b80, bp = bundle[sc]
        pm = {**bp, "s_5ban": 0.1}
        for cnm, filt_fn in [
            ("50_CF26Full_s5ban_Raw", lambda d: pd.Series(True, index=d.index)),
            ("51_CF26Full_s5ban_Lt22T", lambda d: (d["buy_date"].astype(str) + "|" + d["code6"].astype(str)).map(mkt_t_map).fillna(0) < 2.2),
            ("52_CF26Full_s5ban_Lt22T_Yz2", lambda d: ((d["buy_date"].astype(str) + "|" + d["code6"].astype(str)).map(mkt_t_map).fillna(0) < 2.2) & ((d["buy_date"].astype(str) + "|" + d["code6"].astype(str)).map(yizi_map).fillna(0) <= 2)),
        ]:
            d30 = pd.concat([b30, t5_30[filt_fn(t5_30)]], ignore_index=True)
            d80 = pd.concat([b80, t5_80[filt_fn(t5_80)]], ignore_index=True)
            if sc.startswith("w1_"):
                d30 = d30[~h7.build_filter_mask(d30, w2c.W1_RULES, True)].copy()
                d80 = d80[~h7.build_filter_mask(d80, w2c.W1_RULES, True)].copy()
            rk = s2b.make_custom_rank_key(pm, "s4_default", None)
            r30, r80 = s2b.run_9strat_slot_sim(bundle["assets"], d30, d80, rk, "2025-01-02", "2026-12-03")
            rows.append(w2c.eval_s43_curve(r30, r80, sc, cnm))

    pd.DataFrame(rows).to_csv(w2c.OUT_DIR / "step5_final_s43_dual.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(w2c.OUT_DIR / "step5_final_diffs.csv", index=False)


def main() -> None:
    t0 = time.time()
    bundle = w2c.load_s43_base_bundle()
    px_b = pickle.load(open(w2c.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    lu_5m = w2c.load_5m_lookup()
    hs_map, _, _ = w2c.hdc.load_hs300_nav()
    hv_sim = pd.read_pickle(w2c.CACHE_DIR / "shigh_119_sim.pkl")
    df_abn = pd.read_parquet(w2c.HD_DIR / "_cache/p1_abn12_trades_full.parquet")
    d4 = pd.read_parquet(w2c.CACHE_DIR / "duli4b_with_abn.parquet")
    df5 = pd.read_parquet(w2c.CACHE_DIR / "s5ban_5y_enriched.parquet")

    run_part_a_5y_clean(hv_sim, df_abn, px_b, lu_5m, hs_map)
    print(f"[step5 Part A clean 5Y saved] {time.time()-t0:.1f}s")
    run_part_b_dual_s43_clean(bundle, hv_sim, df_abn, d4, df5, px_b, lu_5m)
    print(f"[step5 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
