#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_3tier_scan_and_bundles.py — Buwen 3-tier turnover switch (1.3/1.7/2.0T & plateaus) + No-Promote bundles."""
from __future__ import annotations

import json, pickle, sys, time
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
ERA_INJ = SIM / "backtests_astock/rd_era_divergence_2025_2026_20261214/injector"
for _p in (ERA_INJ, CUR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd
from _era_engines import ALL_STRATS, load_all_engines  # noqa: E402
from _s5_common import OUT_DIR, RELAY_G5, build_full_hub, eg5  # noqa: E402
from _s5_specs import build_all_candidate_specs  # noqa: E402
from _s5_single import _summarize_single_df, eval_single_candidate  # noqa: E402
from _s5_portfolio import eval_portfolio_variant, prepare_portfolio_state  # noqa: E402

if str(RELAY_G5) not in sys.path:
    sys.path.insert(0, str(RELAY_G5))
if str(RELAY_G5.parent) not in sys.path:
    sys.path.insert(0, str(RELAY_G5.parent))
import _relay_exit_builder as reb  # noqa: E402
import _relay_mtm_lib as rmtm  # noqa: E402

SCAN_CIDS = [
    "G1_ANC_2to3_auth_nf_p10",
    "G1_E01_2to3_kpl_foc_p10",
    "G1_REF3_2to3_kpl_c20_p10",
    "G1_E02_L4_mainop_r8",
    "G1_E03_L4_sw_match_r5",
    "G1_E03_L4_sw_match_veto",
    "G1_E10_L4_quant_p3",
    "G2_1to2_S1c_exit0935",
    "G2_1to2_S2c_exitM1off",
    "G2_2to3_reopen0_p10",
    "G2_2to3_shrunk_ro0_p10",
    "G2_2to3_turn_lt8_p10",
    "G2_3to4_mrsurge_lt10_veto",
    "G2_4to5_youzi_neg_p8",
]

SCAN_TRACKS = [
    "ALL_TIME", "ERA_2025P",
    "AMT_12T", "AMT_13T", "AMT_14T",
    "AMT_16T", "AMT_17T", "AMT_18T",
    "AMT_19T", "AMT_20T", "AMT_21T",
    "T3_PROG_05_10_15", "T3_PROG_05_10_10", "T3_PROG_00_10_15", "T3_PROG_05_10_VETO",
]

BUNDLE_TRACKS = [
    "ALL_TIME", "AMT_12T", "AMT_13T", "AMT_14T",
    "AMT_17T", "AMT_20T", "T3_PROG_05_10_15", "T3_PROG_05_10_10", "T3_PROG_00_10_15",
]


def _flatten_row(
    tag: str, kind: str, strat: str, track: str, mode: str,
    pres: dict[str, Any], sres: dict[str, Any] | None,
) -> dict[str, Any]:
    w = pres["w8"]
    m3, y3, p1a, p1b, p2, p3, p4 = (
        w["M3_Live2Y"], w["Y3_24_26"], w["P1a_21_24Q3"], w["P1b_24Q4_924"],
        w["P2_2025"], w["P3_2026_OOS"], w["P4_26H2"],
    )
    row: dict[str, Any] = {
        "tag": tag, "kind": kind, "strategy": strat, "track": track, "mode": mode,
        "P1a_n": p1a["n"], "P1a_wr": p1a["wr%"], "P1a_dew": p1a["dew_avg%"], "P1a_ex1dew": p1a["exTop1_dew%"],
        "P1a_med": p1a["median%"], "P1a_plr": p1a["plr"], "P1a_mdd": p1a["mdd_80%"],
        "P1a_80x": p1a["nav_80x"], "P1a_120x": p1a["nav_120x"], "P1a_stC": pres["stCasc_80x"]["P1a_21_24Q3"],
        "P1b_80x": p1b["nav_80x"], "P1b_ex1dew": p1b["exTop1_dew%"], "P1b_med": p1b["median%"],
        "Y3_n": y3["n"], "Y3_wr": y3["wr%"], "Y3_dew": y3["dew_avg%"], "Y3_ex1dew": y3["exTop1_dew%"],
        "Y3_med": y3["median%"], "Y3_plr": y3["plr"], "Y3_mdd": y3["mdd_80%"],
        "Y3_80x": y3["nav_80x"], "Y3_120x": y3["nav_120x"],
        "Y3_stC": pres["stCasc_80x"]["Y3_24_26"], "Y3_st1": pres["stTop1_marg_80x"]["Y3"],
        "Y3_dn": pres["marg"]["Y3"]["drop_n"], "Y3_dmean": pres["marg"]["Y3"]["drop_mean%"],
        "Y3_dwr": pres["marg"]["Y3"]["drop_wr%"], "Y3_dlr": pres["marg"]["Y3"]["drop_loss_ratio"],
        "P2_n": p2["n"], "P2_wr": p2["wr%"], "P2_dew": p2["dew_avg%"], "P2_ex1dew": p2["exTop1_dew%"],
        "P2_med": p2["median%"], "P2_plr": p2["plr"], "P2_mdd": p2["mdd_80%"],
        "P2_80x": p2["nav_80x"], "P2_120x": p2["nav_120x"],
        "P2_stC": pres["stCasc_80x"]["P2_2025"], "P2_st1": pres["stTop1_marg_80x"]["P2"],
        "P2_dn": pres["marg"]["P2"]["drop_n"], "P2_dmean": pres["marg"]["P2"]["drop_mean%"], "P2_dlr": pres["marg"]["P2"]["drop_loss_ratio"],
        "P3_n": p3["n"], "P3_wr": p3["wr%"], "P3_dew": p3["dew_avg%"], "P3_ex1dew": p3["exTop1_dew%"],
        "P3_med": p3["median%"], "P3_plr": p3["plr"], "P3_mdd": p3["mdd_80%"],
        "P3_80x": p3["nav_80x"], "P3_120x": p3["nav_120x"],
        "P3_stC": pres["stCasc_80x"]["P3_2026_OOS"], "P3_st1": pres["stTop1_marg_80x"]["P3"],
        "P3_dn": pres["marg"]["P3"]["drop_n"], "P3_dmean": pres["marg"]["P3"]["drop_mean%"], "P3_dlr": pres["marg"]["P3"]["drop_loss_ratio"],
        "P4_n": p4["n"], "P4_wr": p4["wr%"], "P4_dew": p4["dew_avg%"], "P4_ex1dew": p4["exTop1_dew%"],
        "P4_med": p4["median%"], "P4_plr": p4["plr"], "P4_mdd": p4["mdd_80%"],
        "P4_80x": p4["nav_80x"], "P4_120x": p4["nav_120x"],
        "P4_stC": pres["stCasc_80x"]["P4_26H2"], "P4_st1": pres["stTop1_marg_80x"]["P4"],
        "P4_dn": pres["marg"]["P4"]["drop_n"], "P4_dmean": pres["marg"]["P4"]["drop_mean%"], "P4_dlr": pres["marg"]["P4"]["drop_loss_ratio"],
        "M3_n": m3["n"], "M3_wr": m3["wr%"], "M3_dew": m3["dew_avg%"], "M3_ex1dew": m3["exTop1_dew%"],
        "M3_med": m3["median%"], "M3_plr": m3["plr"], "M3_mdd": m3["mdd_80%"],
        "M3_80x": m3["nav_80x"], "M3_120x": m3["nav_120x"],
        "M3_stC": pres["stCasc_80x"]["M3_Live2Y"], "M3_st1": pres["stTop1_marg_80x"]["M3"],
        "M3_dn": pres["marg"]["M3"]["drop_n"], "M3_an": pres["marg"]["M3"]["add_n"],
        "M3_casc": pres["casc_n"]["M3"], "M3_swap": pres["luck_n"]["M3"]["swap"],
        "M3_dmean": pres["marg"]["M3"]["drop_mean%"], "M3_dwr": pres["marg"]["M3"]["drop_wr%"],
        "M3_dlr": pres["marg"]["M3"]["drop_loss_ratio"],
        "M3_dsubm": pres["marg"]["M3"]["drop_submed_ratio"],
        "f_251219": pres["forensic_251219"],
    }
    if sres is not None:
        sy3, sp2, sp3, sp4, sm3 = sres["Y3"], sres["P2"], sres["P3"], sres["P4"], sres["M3"]
        row.update({
            "s_Y3_n": sy3["n"], "s_Y3_wr": sy3["wr%"], "s_Y3_ex1dew": sy3["exTop1_dew%"], "s_Y3_med": sy3["median%"],
            "s_Y3_80x": sy3["nav_80x"], "s_Y3_120x": sy3["nav_120x"], "s_Y3_st1": sy3["stTop1_80x"], "s_Y3_mdd": sy3["mdd_80%"],
            "s_P2_80x": sp2["nav_80x"], "s_P3_80x": sp3["nav_80x"], "s_P4_80x": sp4["nav_80x"],
            "s_M3_n": sm3["n"], "s_M3_wr": sm3["wr%"], "s_M3_dew": sm3["dew_avg%"], "s_M3_ex1dew": sm3["exTop1_dew%"],
            "s_M3_med": sm3["median%"], "s_M3_plr": sm3["plr"], "s_M3_mdd": sm3["mdd_80%"],
            "s_M3_80x": sm3["nav_80x"], "s_M3_120x": sm3["nav_120x"], "s_M3_stC": sm3["stCasc_80x"], "s_M3_st1": sm3["stTop1_80x"],
            "s_M3_dn": sm3["drop_n"], "s_M3_dmean": sm3["drop_mean%"], "s_M3_dlr": sm3["drop_loss_ratio"],
        })
    return row


def main() -> None:
    t0 = time.time()
    st = prepare_portfolio_state(eg5.init_era_gate5())
    hub, _ = build_full_hub(st)
    engines, _ = load_all_engines(ALL_STRATS)
    for eng in engines.values():
        hub._buy_keys.update(zip(eng.dts_buy.tolist(), eng.c6s.tolist()))
        hub._sig_keys.update(zip(eng.dts_sig.tolist(), eng.c6s.tolist()))
    hub._sfc_df = None
    hub._auth_df = None
    hub._cache.clear()

    pkg = pickle.load(open(SIM / "backtests_astock/rd_cross_ladder_relay_20261214/_cache/relay_master.pkl", "rb"))
    tox_lu = reb.load_strict_tox_lookup()
    strict_df = reb.make_strict_truedef_fn(tox_lu)
    ov_maps = {
        "ov_s1c": reb.build_exit_override_map(pkg, "1to2", {"mode": "cut_0935_weak", "cond_fn": strict_df}),
        "ov_s2c": reb.build_exit_override_map(pkg, "1to2", {"mode": "tight_1030_vwap", "cond_fn": strict_df}),
    }
    all_codes = set(st["b2"]["code6"].astype(str).str.zfill(6)) | set(st["b3"]["code6"].astype(str).str.zfill(6))
    for eng in engines.values():
        all_codes.update(eng.c6s.tolist())
    sfc_map = rmtm.load_sfc_daily_map(all_codes)

    specs_map = {sp["cid"]: sp for sp in build_all_candidate_specs(hub, st)}
    base_port = eval_portfolio_variant(st, hub, "00_BASE", [], "ALL_TIME", "NO_PROMOTE", tox_lu, ov_maps, sfc_map)
    single_base = {
        sn: _summarize_single_df(eng.base_pk, eng.base_dr80, eng.base_pk, eng.dt_col, eng.c6_col, eng.ret_col, eng.cal_arr, eng=eng)
        for sn, eng in engines.items()
    }
    print(f"[STEP3 INIT in {time.time()-t0:.1f}s] specs={len(SCAN_CIDS)} tracks={len(SCAN_TRACKS)}", flush=True)

    indiv_records: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = [_flatten_row("00_BASE", "BASE", "ALL", "ALL_TIME", "BASE", base_port, None)]

    # Part A: Systematic 3-tier + plateau scan on 14 independent candidates (strict NO_PROMOTE)
    for i, cid in enumerate(SCAN_CIDS, 1):
        sp = specs_map[cid]
        eng = engines[sp["strategy"]]
        tr_out: dict[str, Any] = {}
        for trk in SCAN_TRACKS:
            sres = eval_single_candidate(sp, eng, hub, trk, "NO_PROMOTE", st["ctx"]["base"], tox_lu, ov_maps=ov_maps, sfc_map=sfc_map)
            pres = eval_portfolio_variant(st, hub, f"{cid}__{trk}", [sp], trk, "NO_PROMOTE", tox_lu, ov_maps, sfc_map)
            tr_out[trk] = {"single": sres, "portfolio": pres}
            csv_rows.append(_flatten_row(f"{cid}__{trk}", "INDIV", sp["strategy"], trk, "NO_PROMOTE", pres, sres))
        indiv_records[cid] = {"spec": sp, "tracks": tr_out}
        # Show 1.2/1.3/1.4/1.7/2.0/Prog05_10_15 key snapshot
        p13 = tr_out["AMT_13T"]["portfolio"]
        ppg = tr_out["T3_PROG_05_10_15"]["portfolio"]
        print(
            f"[INDIV {i:02d}/{len(SCAN_CIDS)}] {cid:26s} | "
            f"13T: M3={p13['w8']['M3_Live2Y']['nav_80x']:8.1f}x(stC:{p13['stCasc_80x']['M3_Live2Y']:8.1f}|WR:{p13['w8']['M3_Live2Y']['wr%']:4.1f}%|ex1D:{p13['w8']['M3_Live2Y']['exTop1_dew%']:+.3f}%|dlr:{p13['marg']['M3']['drop_loss_ratio']}) | "
            f"PROG: M3={ppg['w8']['M3_Live2Y']['nav_80x']:8.1f}x(ex1D:{ppg['w8']['M3_Live2Y']['exTop1_dew%']:+.3f}%|dlr:{ppg['marg']['M3']['drop_loss_ratio']})",
            flush=True,
        )

    # Part B: 4 No-Promote 3-tier Bundles (+ Heterogeneous Tiered Assignments + REORDER comparison)
    def _clone(cid: str, track_override: str | None = None) -> dict[str, Any]:
        d = dict(specs_map[cid])
        if track_override is not None:
            d["track"] = track_override
        return d

    bundle_defs: list[tuple[str, str, list[dict[str, Any]], list[tuple[str, str]]]] = [
        (
            "BND1_ZeroCasc_Universal5",
            "零级联普遍性纯净5件套(ANC+E01+E02+S1c+reopen0)",
            [_clone(c) for c in ("G1_ANC_2to3_auth_nf_p10", "G1_E01_2to3_kpl_foc_p10", "G1_E02_L4_mainop_r8", "G2_1to2_S1c_exit0935", "G2_2to3_reopen0_p10")],
            [(trk, "NO_PROMOTE") for trk in BUNDLE_TRACKS] + [("AMT_13T", "REORDER"), ("T3_PROG_05_10_15", "REORDER")],
        ),
        (
            "BND1_TIERED_HYBRID",
            "BND1分档启用(S1c+reopen0全天候 + ANC/E01[1.3+)0.5/1.0/1.0 + E02三档0.5/1.0/1.5)",
            [
                _clone("G2_1to2_S1c_exit0935", "ALL_TIME"),
                _clone("G2_2to3_reopen0_p10", "ALL_TIME"),
                _clone("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"),
                _clone("G1_E01_2to3_kpl_foc_p10", "T3_PROG_05_10_10"),
                _clone("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15"),
            ],
            [("TIERED_CUSTOM", "NO_PROMOTE"), ("TIERED_CUSTOM", "REORDER")],
        ),
        (
            "BND2_Revived7_NoProm",
            "复活全核7件套(ANC+E01+REF3+E02+E10+S1c+reopen0)",
            [_clone(c) for c in ("G1_ANC_2to3_auth_nf_p10", "G1_E01_2to3_kpl_foc_p10", "G1_REF3_2to3_kpl_c20_p10", "G1_E02_L4_mainop_r8", "G1_E10_L4_quant_p3", "G2_1to2_S1c_exit0935", "G2_2to3_reopen0_p10")],
            [(trk, "NO_PROMOTE") for trk in BUNDLE_TRACKS] + [("AMT_13T", "REORDER"), ("T3_PROG_05_10_10", "REORDER")],
        ),
        (
            "BND2_TIERED_HYBRID",
            "BND2分档启用(S1c+reopen0全天候 + ANC/E01/REF3/E10渐进0.5/1.0/1.0 + E02渐进0.5/1.0/1.5)",
            [
                _clone("G2_1to2_S1c_exit0935", "ALL_TIME"),
                _clone("G2_2to3_reopen0_p10", "ALL_TIME"),
                _clone("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"),
                _clone("G1_E01_2to3_kpl_foc_p10", "T3_PROG_05_10_10"),
                _clone("G1_REF3_2to3_kpl_c20_p10", "T3_PROG_05_10_10"),
                _clone("G1_E10_L4_quant_p3", "T3_PROG_05_10_10"),
                _clone("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15"),
            ],
            [("TIERED_CUSTOM", "NO_PROMOTE"), ("TIERED_CUSTOM", "REORDER")],
        ),
        (
            "BND3_HighElastic_E03_8",
            "高弹性8件套(含E03_r5严查stCasc)",
            [_clone(c) for c in ("G1_ANC_2to3_auth_nf_p10", "G1_E01_2to3_kpl_foc_p10", "G1_REF3_2to3_kpl_c20_p10", "G1_E02_L4_mainop_r8", "G1_E03_L4_sw_match_r5", "G1_E10_L4_quant_p3", "G2_1to2_S1c_exit0935", "G2_2to3_reopen0_p10")],
            [(trk, "NO_PROMOTE") for trk in ("ALL_TIME", "AMT_12T", "AMT_13T", "AMT_14T", "AMT_17T", "T3_PROG_05_10_10", "T3_PROG_05_10_15")] + [("AMT_13T", "REORDER")],
        ),
        (
            "BND3_TIERED_HYBRID",
            "BND3分档启用(S1c+reopen0全天候 + ANC/E01/REF3/E10[0.5/1.0/1.0] + E02[0.5/1.0/1.5] + E03_r5[>=1.7T])",
            [
                _clone("G2_1to2_S1c_exit0935", "ALL_TIME"),
                _clone("G2_2to3_reopen0_p10", "ALL_TIME"),
                _clone("G1_ANC_2to3_auth_nf_p10", "T3_PROG_05_10_10"),
                _clone("G1_E01_2to3_kpl_foc_p10", "T3_PROG_05_10_10"),
                _clone("G1_REF3_2to3_kpl_c20_p10", "T3_PROG_05_10_10"),
                _clone("G1_E10_L4_quant_p3", "T3_PROG_05_10_10"),
                _clone("G1_E02_L4_mainop_r8", "T3_PROG_05_10_15"),
                _clone("G1_E03_L4_sw_match_r5", "AMT_17T"),
            ],
            [("TIERED_CUSTOM", "NO_PROMOTE"), ("TIERED_CUSTOM", "REORDER")],
        ),
        (
            "BND4_Lean3_Ortho",
            "极简正交3件套(ANC + E02 + S1c)",
            [_clone(c) for c in ("G1_ANC_2to3_auth_nf_p10", "G1_E02_L4_mainop_r8", "G2_1to2_S1c_exit0935")],
            [(trk, "NO_PROMOTE") for trk in ("ALL_TIME", "AMT_12T", "AMT_13T", "AMT_14T", "AMT_17T", "AMT_20T", "T3_PROG_05_10_15", "T3_PROG_05_10_10")],
        ),
    ]

    bundle_records: dict[str, Any] = {}
    for bid, desc, bspecs, runs in bundle_defs:
        legs = sorted({sp["strategy"] for sp in bspecs})
        b_out: dict[str, Any] = {}
        for trk, md in runs:
            pres = eval_portfolio_variant(st, hub, f"{bid}__{trk}__{md}", bspecs, trk, md, tox_lu, ov_maps, sfc_map)
            leg_single = {}
            for lg in legs:
                lg_sp = [sp for sp in bspecs if sp["strategy"] == lg]
                leg_single[lg] = eval_single_candidate(lg_sp, engines[lg], hub, trk, md, st["ctx"]["base"], tox_lu, ov_maps=ov_maps, sfc_map=sfc_map)
            b_out[f"{trk}__{md}"] = {"portfolio": pres, "single_by_leg": leg_single}
            csv_rows.append(_flatten_row(f"{bid}__{trk}", "BUNDLE", "+".join(legs), trk, md, pres, None))
            m3, y3 = pres["w8"]["M3_Live2Y"], pres["w8"]["Y3_24_26"]
            print(
                f"[BUNDLE] {bid:24s} [{trk:16s} {md:10s}] | "
                f"M3={m3['nav_80x']:9.1f}x(120x:{m3['nav_120x']:8.1f}|stC:{pres['stCasc_80x']['M3_Live2Y']:9.1f}|st1:{pres['stTop1_marg_80x']['M3']:8.1f}|"
                f"WR:{m3['wr%']:4.1f}%|ex1D:{m3['exTop1_dew%']:+.3f}%|med:{m3['median%']:+.2f}%|dlr:{pres['marg']['M3']['drop_loss_ratio']}|c:{pres['casc_n']['M3']}|1219:{pres['forensic_251219']}) | "
                f"Y3={y3['nav_80x']/1e6:5.2f}Mx(ex1D:{y3['exTop1_dew%']:+.3f}%)",
                flush=True,
            )
        bundle_records[bid] = {"desc": desc, "specs": bspecs, "runs": b_out}

    (OUT_DIR / "s5_3tier_nopromote_results.json").write_text(
        json.dumps(
            {"base_port": base_port, "single_base": single_base, "indiv_scan": indiv_records, "bundles": bundle_records},
            ensure_ascii=False, indent=2,
            default=lambda o: int(o) if hasattr(o, "item") and isinstance(o.item(), int) else (float(o) if hasattr(o, "item") else str(o)),
        ),
        encoding="utf-8",
    )
    pd.DataFrame(csv_rows).to_csv(OUT_DIR / "s5_top_universal_candidates.csv", index=False)
    print(f"[STEP3 DONE in {time.time()-t0:.1f}s] csv_rows={len(csv_rows)}", flush=True)


if __name__ == "__main__":
    main()