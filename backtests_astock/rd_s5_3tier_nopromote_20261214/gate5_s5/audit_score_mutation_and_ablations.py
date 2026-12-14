#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_score_mutation_and_ablations.py — Verify score-mutation invariance & clean ablations."""
from __future__ import annotations

import sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _g5_helper as gh  # noqa: E402
import _s5_portfolio as s5p  # noqa: E402


def main() -> None:
    env = gh.load_track1_env()
    sp = env["specs_map"]

    def _cl(cid: str, trk: str | None = None) -> dict:
        d = dict(sp[cid])
        if trk is not None:
            d["track"] = trk
        return d

    # 1. Clean ablations around BND4 (with/without S1c, with reopen0, with REF3, without E10)
    abls = [
        ("BND4_NO_S1c_P051015", [_cl("G1_ANC_2to3_auth_nf_p10"), _cl("G1_E02_L4_mainop_r8")], "T3_PROG_05_10_15"),
        ("BND4_Lean3_P051015", [_cl("G1_ANC_2to3_auth_nf_p10"), _cl("G1_E02_L4_mainop_r8"), _cl("G2_1to2_S1c_exit0935")], "T3_PROG_05_10_15"),
        ("BND4_HYB_S1cALL", [_cl("G2_1to2_S1c_exit0935", "ALL_TIME"), _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"), _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15")], "TIERED_CUSTOM"),
        ("BND4_HYB_S1c_RO0_ALL", [_cl("G2_1to2_S1c_exit0935", "ALL_TIME"), _cl("G2_2to3_reopen0_p10", "ALL_TIME"), _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"), _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15")], "TIERED_CUSTOM"),
        ("BND4_PLUS_REF3_HYB", [_cl("G2_1to2_S1c_exit0935", "ALL_TIME"), _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"), _cl("G1_REF3_2to3_kpl_c20_p10", "T3_PROG_05_10_10"), _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15")], "TIERED_CUSTOM"),
        ("BND4_PLUS_E10_P051015", [_cl("G2_1to2_S1c_exit0935", "T3_PROG_05_10_15"), _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"), _cl("G1_E10_L4_quant_p3", "T3_PROG_05_10_10"), _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15")], "TIERED_CUSTOM"),
    ]
    for tag, specs, trk in abls:
        res, diffs = gh.run_and_diff_nopromote(env, tag, specs, trk)
        w = res["w8"]
        p1a, y3, m3 = w["P1a_21_24Q3"], w["Y3_24_26"], w["M3_Live2Y"]
        print(f"[{tag:22s}] P1a={p1a['nav_80x']:8.2f} Y3={y3['nav_80x']/1e6:5.2f}M(stC={res['lk3']['stripCasc_80x']:9.1f}) P2={w['P2_2025']['nav_80x']:6.2f} P3={w['P3_2026_OOS']['nav_80x']:6.2f} P4={w['P4_26H2']['nav_80x']:5.2f} M3={m3['nav_80x']:9.2f}(120={m3['nav_120x']:9.2f},stC={res['lk3']['stripCasc_80x']:9.2f},WR={m3['wr%']},ex1={m3['exTop1_dew%']:+.3f}%,c={res['lk3']['casc_n']})")

    # 2. Test whether score/tier mutation inside _filter_nopromote_pool affects ANY rank order
    st = env["st"]
    base = st["ctx"]["base"]
    rp = base["raw_pit"]
    for tag, specs, trk in abls[:2] + [("BND2_TIERED_HYBRID", [_cl("G2_1to2_S1c_exit0935", "ALL_TIME"), _cl("G2_2to3_reopen0_p10", "ALL_TIME"), _cl("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"), _cl("G1_E01_2to3_kpl_foc_p10", "T3_PROG_05_10_10"), _cl("G1_REF3_2to3_kpl_c20_p10", "T3_PROG_05_10_10"), _cl("G1_E10_L4_quant_p3", "T3_PROG_05_10_10"), _cl("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15")], "TIERED_CUSTOM")]:
        v2_m = s5p._filter_nopromote_pool(st["b2_rk1"], specs, env["hub"], rp["mkt_amt_t"], base["prev_all"], st["thr_1to2"], trk, env["tox_lu"], env["ov_maps"], env["sfc_map"])
        v3_m = s5p._filter_nopromote_pool(st["b3_rk1"], specs, env["hub"], rp["mkt_amt_t"], base["prev_all"], st["thr_1to2"], trk, env["tox_lu"], env["ov_maps"], env["sfc_map"])
        # Restore baseline score/tier on surviving rows to verify cross-sid invariance
        k2_sc = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)): (r.score, r.tier) for r in st["b2_rk1"].itertuples(index=False)}
        k3_sc = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)): (r.score, r.tier) for r in st["b3_rk1"].itertuples(index=False)}
        v2_c, v3_c = v2_m.copy(), v3_m.copy()
        for df_c, ksc in ((v2_c, k2_sc), (v3_c, k3_sc)):
            for i in range(len(df_c)):
                sc0, tr0 = ksc[(str(df_c.at[i, "buy_date"])[:10], str(df_c.at[i, "sid"]), str(df_c.at[i, "code6"]).zfill(6))]
                df_c.at[i, "score"], df_c.at[i, "tier"] = sc0, tr0
        r2_c = s5p.fe.run_daybyday_forward_mirror(base["assets"], v2_c, st["rk2"], base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
        r3_c = s5p.fe.run_daybyday_forward_mirror(base["assets"], v3_c, st["rk3"], base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
        res_m, _ = gh.run_and_diff_nopromote(env, tag, specs, trk)
        eq2 = (r2_c["tdf"][["buy_date", "sid", "code6"]].reset_index(drop=True).equals(res_m["r2"]["tdf"][["buy_date", "sid", "code6"]].reset_index(drop=True)))
        eq3 = (r3_c["tdf"][["buy_date", "sid", "code6"]].reset_index(drop=True).equals(res_m["r3"]["tdf"][["buy_date", "sid", "code6"]].reset_index(drop=True)))
        print(f"[SCORE_INVARIANCE] {tag:22s}: M2_identical={eq2} M3_identical={eq3}")


if __name__ == "__main__":
    main()
