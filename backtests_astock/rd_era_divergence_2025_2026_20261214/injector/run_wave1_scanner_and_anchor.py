#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_wave1_scanner_and_anchor.py — Wave 1 true S4.5+F061 injection for Anchor + Scanner Top candidates across all 8 strategies."""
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

WAVE1_SPECS = [
    # D5: Authenticity x Volume (including Anchor G14_2to3_auth_nf_pen10)
    {"cid": "ANCHOR_2to3_auth_nf", "strategy": "2to3", "mechanism": "D5_Auth_Vol", "origin": "anchor", "source": "auth", "col": "auth_tape_nonfin_score"},
    {"cid": "W1_3to4_auth_nf", "strategy": "3to4_S45", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "auth_tape_nonfin_score"},
    {"cid": "W1_4to5_auth_nf", "strategy": "4to5_S45", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "auth_tape_nonfin_score"},
    {"cid": "W1_4to5_hard_falsify", "strategy": "4to5_S45", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "hard_falsify_flag", "is_bin": True, "is_neg": True},
    {"cid": "W1_L2_tape_corr_60d", "strategy": "L2_C2", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "tape_corr_60d"},
    {"cid": "W1_L2_sw2_ex_corr_60d", "strategy": "L2_C2", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "sw2_ex_corr_60d"},
    {"cid": "W1_L2_kpl_ex_corr_60d", "strategy": "L2_C2", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "kpl_ex_corr_60d"},
    {"cid": "W1_L2_auth_nf", "strategy": "L2_C2", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "auth_tape_nonfin_score"},
    {"cid": "W1_1to2_auth_nf", "strategy": "1to2", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "auth_tape_nonfin_score"},
    {"cid": "W1_L4_auth_nf", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "auth_tape_nonfin_score"},
    # D1: Quant & Chip Microstructure
    {"cid": "W1_3to4_seal_ratio", "strategy": "3to4_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "seal_ratio"},
    {"cid": "W1_3to4_seal_tiny", "strategy": "3to4_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "seal_tiny_015", "is_bin": True},
    {"cid": "W1_4to5_quant_share", "strategy": "4to5_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "lhb_quant_net_ratio"},
    {"cid": "W1_4to5_seal_ratio", "strategy": "4to5_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "seal_ratio"},
    {"cid": "W1_4to5_open_mod", "strategy": "4to5_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "open_mod_2_5", "is_bin": True},
    {"cid": "W1_1to2_quant_share", "strategy": "1to2", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "lhb_quant_net_ratio"},
    {"cid": "W1_1to2_lasa_pct", "strategy": "1to2", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "lhb_lasa_buy_pct", "is_neg": True},
    {"cid": "W1_2to3_lasa_pct", "strategy": "2to3", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "lhb_lasa_buy_pct", "is_neg": True},
    {"cid": "W1_shigh_lasa_pct", "strategy": "s_high_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "lhb_lasa_buy_pct", "is_neg": True},
    {"cid": "W1_L4_quant_share", "strategy": "L4_F061_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "lhb_quant_net_ratio"},
    {"cid": "W1_L2_seal_ratio", "strategy": "L2_C2", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "seal_ratio"},
    # D2: Capacity & Liquidity Shift
    {"cid": "W1_L2_turn_pct", "strategy": "L2_C2", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "turn_pct"},
    {"cid": "W1_L2_micro_shrunk", "strategy": "L2_C2", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "micro_shrunk_flag", "is_bin": True, "is_neg": True},
    {"cid": "W1_L2_amt_yi", "strategy": "L2_C2", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_yi"},
    {"cid": "W1_L4_amt_20d", "strategy": "L4_F061_S45", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_20d_mean"},
    {"cid": "W1_L1_amt_20d", "strategy": "L1", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_20d_mean"},
    {"cid": "W1_2to3_real_mcap", "strategy": "2to3", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "real_free_mcap_yi"},
    {"cid": "W1_4to5_amt_yi", "strategy": "4to5_S45", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_yi"},
    {"cid": "W1_4to5_real_mcap", "strategy": "4to5_S45", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "real_free_mcap_yi"},
    {"cid": "W1_1to2_amt_yi", "strategy": "1to2", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_yi"},
    {"cid": "W1_shigh_amt_yi", "strategy": "s_high_S45", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_yi"},
    # D3: Margin & Inst Flow
    {"cid": "W1_3to4_margin_inst", "strategy": "3to4_S45", "mechanism": "D3_Margin_Inst", "origin": "scanner", "source": "sfc", "col": "margin_x_inst_pos", "is_bin": True},
    {"cid": "W1_3to4_lhb_inst", "strategy": "3to4_S45", "mechanism": "D3_Margin_Inst", "origin": "scanner", "source": "sfc", "col": "lhb_inst_net_yi"},
    {"cid": "W1_4to5_margin_rz", "strategy": "4to5_S45", "mechanism": "D3_Margin_Inst", "origin": "scanner", "source": "sfc", "col": "margin_x_rz_high10", "is_bin": True},
    {"cid": "W1_4to5_rz_share", "strategy": "4to5_S45", "mechanism": "D3_Margin_Inst", "origin": "scanner", "source": "sfc", "col": "rz_amt_share"},
    {"cid": "W1_2to3_lhb_inst", "strategy": "2to3", "mechanism": "D3_Margin_Inst", "origin": "scanner", "source": "sfc", "col": "lhb_inst_net_yi"},
    {"cid": "W1_1to2_rz_share", "strategy": "1to2", "mechanism": "D3_Margin_Inst", "origin": "scanner", "source": "sfc", "col": "rz_amt_share"},
    {"cid": "W1_L2_rz_share", "strategy": "L2_C2", "mechanism": "D3_Margin_Inst", "origin": "scanner", "source": "sfc", "col": "rz_amt_share"},
    # D4: Mainline Reflexivity
    {"cid": "W1_3to4_mr_info", "strategy": "3to4_S45", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "score_track1_info"},
    {"cid": "W1_3to4_mr_money", "strategy": "3to4_S45", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "score_track2_money"},
    {"cid": "W1_4to5_mr_money", "strategy": "4to5_S45", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "score_track2_money"},
    {"cid": "W1_L4_mr_info", "strategy": "L4_F061_S45", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "score_track1_info"},
    {"cid": "W1_L1_mr_info", "strategy": "L1", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "score_track1_info"},
    # D6: Position & Return Memory
    {"cid": "W1_1to2_ret_20d", "strategy": "1to2", "mechanism": "D6_Pos_Memory", "origin": "scanner", "source": "sfc", "col": "ret_20d"},
    {"cid": "W1_2to3_dist_ma20", "strategy": "2to3", "mechanism": "D6_Pos_Memory", "origin": "scanner", "source": "sfc", "col": "dist_ma20"},
    {"cid": "W1_3to4_dd20", "strategy": "3to4_S45", "mechanism": "D6_Pos_Memory", "origin": "scanner", "source": "sfc", "col": "dd_from_20d_high"},
    {"cid": "W1_L4_ret_20d", "strategy": "L4_F061_S45", "mechanism": "D6_Pos_Memory", "origin": "scanner", "source": "sfc", "col": "ret_20d"},
    {"cid": "W1_L2_dist_ma20", "strategy": "L2_C2", "mechanism": "D6_Pos_Memory", "origin": "scanner", "source": "sfc", "col": "dist_ma20"},
]


def main() -> None:
    t0 = time.time()
    engines, _ = load_all_engines(ALL_STRATS)
    buy_k, sig_k = set(), set()
    for eng in engines.values():
        buy_k.update(zip(eng.dts_buy.tolist(), eng.c6s.tolist()))
        sig_k.update(zip(eng.dts_sig.tolist(), eng.c6s.tolist()))
    hub = EraFeatureHub(buy_k, sig_k)
    print(f"[Wave1] Loaded 8 engines & hub in {time.time()-t0:.1f}s; running {len(WAVE1_SPECS)} candidates...", flush=True)

    results = []
    for idx, sp in enumerate(WAVE1_SPECS, 1):
        res = evaluate_candidate(sp, engines[sp["strategy"]], hub)
        results.append(res)
        t13 = res["tracks"]["AMT_13T"]
        b, bm = t13["best"], res["base"]
        pflag = "PASS" if t13["judge"]["pass"] else "----"
        print(
            f"  [{idx:02d}/{len(WAVE1_SPECS)}] {pflag} {sp['cid']:24s} ({sp['strategy']:10s}) | {b['variant']:12s}"
            f" | 21Q3:{b['21_24Q3_nav80']/max(bm['21_24Q3_nav80'],1e-9):.2f}x"
            f" 24Q4:{b['24Q4_nav80']/max(bm['24Q4_nav80'],1e-9):.2f}x"
            f" 25:{b['2025_nav80']/max(bm['2025_nav80'],1e-9):.2f}x(st1m={b['2025_st1_marg_ratio']:.2f})"
            f" 26:{b['2026_nav80']/max(bm['2026_nav80'],1e-9):.2f}x(st1m={b['2026_st1_marg_ratio']:.2f})"
            f" chg={b['5Y_drop_n']+b['5Y_add_n']:2d} |r|={res['ortho']['max_abs_r']:.2f}",
            flush=True,
        )

    (INJ_DIR / "wave1_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    n_pass = sum(1 for r in results if r["tracks"]["AMT_13T"]["judge"]["pass"])
    print(f"[Wave1 DONE in {time.time()-t0:.1f}s] total={len(results)}, AMT_13T_pass={n_pass}", flush=True)


if __name__ == "__main__":
    main()
