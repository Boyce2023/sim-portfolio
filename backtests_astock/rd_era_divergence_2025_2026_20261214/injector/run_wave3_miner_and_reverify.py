#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_wave3_miner_and_reverify.py — Wave 3 true S4.5+F061 injection for ALL Miner #33 gems + universal-T9 reverify."""
from __future__ import annotations

import json
import sys
import time

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

from _era_common import INJ_DIR
from _era_engines import ALL_STRATS, load_all_engines
from _era_feature_hub import EraFeatureHub
from _era_runner_lib import evaluate_candidate

WAVE3_SPECS = [
    # Miner Rank #1 & #32 & F013 on 3to4_S45
    {"cid": "M01_3to4_lhb_5d_inst", "strategy": "3to4_S45", "mechanism": "D3_Margin_Inst", "origin": "miner", "source": "sfc", "col": "t1_lhb_5d_inst_yi"},
    {"cid": "M01b_3to4_lhb_1d_inst", "strategy": "3to4_S45", "mechanism": "D3_Margin_Inst", "origin": "both", "source": "sfc", "col": "lhb_inst_net_yi"},
    {"cid": "M32_3to4_mkt_amt_r20", "strategy": "3to4_S45", "mechanism": "D2_Capacity_Liq", "origin": "miner", "source": "sfc", "col": "t1_mkt_amt_ratio_20d"},
    {"cid": "M_3to4_F013_abn_eco", "strategy": "3to4_S45", "mechanism": "D4_Mainline_Ref", "origin": "miner", "source": "plugin", "col": "abn_neg_eco", "is_bin": True},
    {"cid": "M_3to4_fund_pit", "strategy": "3to4_S45", "mechanism": "D3_Margin_Inst", "origin": "miner", "source": "sfc", "col": "fund_cnt_strict_pit"},
    # Miner Rank #2..#24 on 2to3
    {"cid": "ANCHOR_2to3_auth_nf", "strategy": "2to3", "mechanism": "D5_Auth_Vol", "origin": "anchor", "source": "auth", "col": "auth_tape_nonfin_score"},
    {"cid": "M03_2to3_rev_kpl_c20", "strategy": "2to3", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "rev_top1_kpl_corr_20d"},
    {"cid": "M05_2to3_F023_seal_exp", "strategy": "2to3", "mechanism": "D1_Quant_Chip", "origin": "miner", "source": "plugin", "col": "t1_seal_expand", "is_bin": True},
    {"cid": "M05b_2to3_F023_collapse", "strategy": "2to3", "mechanism": "D1_Quant_Chip", "origin": "miner", "source": "plugin", "col": "t1_seal_collapse", "is_bin": True},
    {"cid": "M10_2to3_kpl_cnt_365d", "strategy": "2to3", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "kpl_theme_cnt_365d"},
    {"cid": "M15_2to3_kpl_foc_180d", "strategy": "2to3", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "kpl_theme_focus_180d"},
    {"cid": "M13_2to3_fund_cnt_pit", "strategy": "2to3", "mechanism": "D3_Margin_Inst", "origin": "miner", "source": "auth", "col": "fund_cnt_pit"},
    {"cid": "M14_2to3_auth_inst", "strategy": "2to3", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "auth_inst_trad_score"},
    {"cid": "M17_2to3_kpl_core_tier", "strategy": "2to3", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "kpl_market_core_tier", "is_rank": True},
    {"cid": "M24_2to3_kpl20_rk", "strategy": "2to3", "mechanism": "D5_Auth_Vol", "origin": "both", "source": "auth", "col": "target_kpl_corr_rank_20d", "is_rank": True},
    # Miner Rank #35 on 1to2
    {"cid": "M35_1to2_margin_elig", "strategy": "1to2", "mechanism": "D3_Margin_Inst", "origin": "miner", "source": "sfc", "col": "margin_elig", "is_bin": True},
    {"cid": "M_1to2_amt_vs_20d", "strategy": "1to2", "mechanism": "D2_Capacity_Liq", "origin": "miner", "source": "sfc", "col": "amt_vs_20d"},
    {"cid": "M_1to2_dd20_high", "strategy": "1to2", "mechanism": "D6_Pos_Memory", "origin": "miner", "source": "sfc", "col": "dd_from_20d_high"},
    {"cid": "M_1to2_F023_seal_exp", "strategy": "1to2", "mechanism": "D1_Quant_Chip", "origin": "miner", "source": "plugin", "col": "t1_seal_expand", "is_bin": True},
    # Miner Rank #6..#27 on L4_F061_S45
    {"cid": "M06_L4_mainbiz_kpl", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "mainbiz_match_kpl", "is_bin": True},
    {"cid": "M07_L4_sw_match_kpl", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "sw_match_kpl", "is_bin": True},
    {"cid": "M08_L4_mainbiz_tier", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "mainbiz_tier"},
    {"cid": "M12_L4_mainop_rev_pct", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "mainop_match_rev_pct"},
    {"cid": "M19_L4_sw2_purity", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "sw2_purity_in_theme"},
    {"cid": "M20_L4_mainop_kpl", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "mainop_match_kpl", "is_bin": True},
    {"cid": "M21_L4_kpl_first_lbl", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "kpl_is_first_label", "is_bin": True},
    {"cid": "M22_L4_orthodox_u", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "is_orthodox_union", "is_bin": True},
    {"cid": "M23_L4_F008_vol2d", "strategy": "L4_F061_S45", "mechanism": "D2_Capacity_Liq", "origin": "miner", "source": "plugin", "col": "vol_2d_net_sig"},
    {"cid": "M26_L4_mainop_top1", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "mainop_top1_rev_pct"},
    {"cid": "M27_L4_F035_ma20str", "strategy": "L4_F061_S45", "mechanism": "D6_Pos_Memory", "origin": "miner", "source": "plugin", "col": "t1_ma20_stretch"},
    {"cid": "M_L4_lhb_5d_inst", "strategy": "L4_F061_S45", "mechanism": "D3_Margin_Inst", "origin": "miner", "source": "sfc", "col": "t1_lhb_5d_inst_yi"},
    # Miner Rank #4..#29 on L1
    {"cid": "M04_L1_kpl_dist_180d", "strategy": "L1", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "kpl_distinct_plates_180d"},
    {"cid": "M09_L1_broker_org180", "strategy": "L1", "mechanism": "D3_Margin_Inst", "origin": "miner", "source": "auth", "col": "broker_org_cnt_180d"},
    {"cid": "M18_L1_broker_rpt180", "strategy": "L1", "mechanism": "D3_Margin_Inst", "origin": "miner", "source": "auth", "col": "broker_rpt_cnt_180d"},
    {"cid": "M25_L1_sw2_t15_zt", "strategy": "L1", "mechanism": "D5_Auth_Vol", "origin": "miner", "source": "auth", "col": "sw2_top15_zt_rate_120d"},
    {"cid": "M28_L1_F013_abn_eco", "strategy": "L1", "mechanism": "D4_Mainline_Ref", "origin": "miner", "source": "plugin", "col": "abn_neg_eco", "is_bin": True},
    {"cid": "M29_L1_fund_hold_pit", "strategy": "L1", "mechanism": "D3_Margin_Inst", "origin": "miner", "source": "auth", "col": "fund_hold_pct_pit"},
    # Reverify Wave1 & Wave2 top hits under strict universal T9 guard
    {"cid": "RV_L4_rz_share", "strategy": "L4_F061_S45", "mechanism": "D3_Margin_Inst", "origin": "scanner", "source": "sfc", "col": "rz_amt_share"},
    {"cid": "RV_L4_mr_reflex", "strategy": "L4_F061_S45", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "score_track4_reflex"},
    {"cid": "RV_L4_quant_share", "strategy": "L4_F061_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "lhb_quant_net_ratio"},
    {"cid": "RV_L4_auth_nf", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "auth_tape_nonfin_score"},
    {"cid": "RV_L4_micro_shrunk", "strategy": "L4_F061_S45", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "micro_shrunk_flag", "is_bin": True},
    {"cid": "RV_L4_ir_cold90", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "ir_neg_coldwater_90d", "is_bin": True},
    {"cid": "RV_L1_amt_20d", "strategy": "L1", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_20d_mean"},
    {"cid": "RV_L1_amt_yi", "strategy": "L1", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_yi"},
    {"cid": "RV_4to5_north_net", "strategy": "4to5_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "lhb_north_net_yi"},
    {"cid": "RV_4to5_real_mcap", "strategy": "4to5_S45", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "real_free_mcap_yi"},
]


def main() -> None:
    t0 = time.time()
    engines, _ = load_all_engines(ALL_STRATS)
    buy_k, sig_k = set(), set()
    for eng in engines.values():
        buy_k.update(zip(eng.dts_buy.tolist(), eng.c6s.tolist()))
        sig_k.update(zip(eng.dts_sig.tolist(), eng.c6s.tolist()))
    hub = EraFeatureHub(buy_k, sig_k)
    print(f"[Wave3] Loaded 8 engines & hub in {time.time()-t0:.1f}s; running {len(WAVE3_SPECS)} candidates...", flush=True)

    results = []
    for idx, sp in enumerate(WAVE3_SPECS, 1):
        res = evaluate_candidate(sp, engines[sp["strategy"]], hub)
        results.append(res)
        t13 = res["tracks"]["AMT_13T"]
        b, bm = t13["best"], res["base"]
        pflag = "PASS" if t13["judge"]["pass"] else "----"
        print(
            f"  [{idx:02d}/{len(WAVE3_SPECS)}] {pflag} {sp['cid']:24s} ({sp['strategy']:10s}) | {b['variant']:12s}"
            f" | 21Q3:{b['21_24Q3_nav80']/max(bm['21_24Q3_nav80'],1e-9):.2f}x"
            f" 24Q4:{b['24Q4_nav80']/max(bm['24Q4_nav80'],1e-9):.2f}x"
            f" 25:{b['2025_nav80']/max(bm['2025_nav80'],1e-9):.2f}x(st1m={b['2025_st1_marg_ratio']:.2f})"
            f" 26:{b['2026_nav80']/max(bm['2026_nav80'],1e-9):.2f}x(st1m={b['2026_st1_marg_ratio']:.2f})"
            f" chg={b['5Y_drop_n']+b['5Y_add_n']:2d} |r|={res['ortho']['max_abs_r']:.2f}",
            flush=True,
        )

    (INJ_DIR / "wave3_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    n_pass = sum(1 for r in results if r["tracks"]["AMT_13T"]["judge"]["pass"])
    print(f"[Wave3 DONE in {time.time()-t0:.1f}s] total={len(results)}, AMT_13T_pass={n_pass}", flush=True)


if __name__ == "__main__":
    main()
