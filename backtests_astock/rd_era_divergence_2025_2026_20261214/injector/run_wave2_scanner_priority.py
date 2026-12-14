#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_wave2_scanner_priority.py — Wave 2 true S4.5+F061 injection for remaining Scanner #32 priority signals."""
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

WAVE2_SPECS = [
    # 1to2 priority from #32
    {"cid": "W2_1to2_lhb_inst1d", "strategy": "1to2", "mechanism": "D3_Margin_Inst", "origin": "scanner", "source": "sfc", "col": "lhb_inst_net_1d_yi", "is_neg": True},
    {"cid": "W2_1to2_mr_ext_zt", "strategy": "1to2", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "ext_zt_amt_share", "is_neg": True},
    {"cid": "W2_1to2_reopen_cnt", "strategy": "1to2", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "reopen_cnt"},
    {"cid": "W2_1to2_youzi_m_quant", "strategy": "1to2", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "youzi_minus_quant"},
    {"cid": "W2_1to2_mr_spread", "strategy": "1to2", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "F_up_dn_spread_yi"},
    # 2to3 priority from #32
    {"cid": "W2_2to3_amt_20d", "strategy": "2to3", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_20d_mean"},
    {"cid": "W2_2to3_youzi_m_quant", "strategy": "2to3", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "youzi_minus_quant", "is_neg": True},
    {"cid": "W2_2to3_rz_share", "strategy": "2to3", "mechanism": "D3_Margin_Inst", "origin": "scanner", "source": "sfc", "col": "rz_amt_share"},
    {"cid": "W2_2to3_reopen_cnt", "strategy": "2to3", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "reopen_cnt"},
    {"cid": "W2_2to3_kpl20_rk", "strategy": "2to3", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "target_kpl_corr_rank_20d", "is_rank": True},
    {"cid": "W2_2to3_mr_ext_zt", "strategy": "2to3", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "ext_zt_amt_share", "is_neg": True},
    # 3to4 priority from #32
    {"cid": "W2_3to4_amt_yi", "strategy": "3to4_S45", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_yi"},
    {"cid": "W2_3to4_rz_share", "strategy": "3to4_S45", "mechanism": "D3_Margin_Inst", "origin": "scanner", "source": "sfc", "col": "rz_amt_share"},
    {"cid": "W2_3to4_kpl20_rk", "strategy": "3to4_S45", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "target_kpl_corr_rank_20d", "is_rank": True},
    {"cid": "W2_3to4_kpl_on_t1", "strategy": "3to4_S45", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "kpl_on_t1", "is_bin": True},
    # 4to5 priority from #32
    {"cid": "W2_4to5_north_net", "strategy": "4to5_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "lhb_north_net_yi", "is_neg": True},
    {"cid": "W2_4to5_is_yizi", "strategy": "4to5_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "is_yizi", "is_bin": True, "is_neg": True},
    {"cid": "W2_4to5_mr_amt_share", "strategy": "4to5_S45", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "amt_share"},
    {"cid": "W2_4to5_kpl20_rk", "strategy": "4to5_S45", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "target_kpl_corr_rank_20d", "is_rank": True},
    # 20cm L4 / L2 / L1 priority from #32
    {"cid": "W2_L4_mr_spread", "strategy": "L4_F061_S45", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "F_up_dn_spread_yi"},
    {"cid": "W2_L4_mr_reflex", "strategy": "L4_F061_S45", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "score_track4_reflex"},
    {"cid": "W2_L4_ir_cold90", "strategy": "L4_F061_S45", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "ir_neg_coldwater_90d", "is_bin": True, "is_neg": True},
    {"cid": "W2_L4_micro_shrunk", "strategy": "L4_F061_S45", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "micro_shrunk_flag", "is_bin": True, "is_neg": True},
    {"cid": "W2_L4_amt_yi", "strategy": "L4_F061_S45", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_yi"},
    {"cid": "W2_L4_rz_share", "strategy": "L4_F061_S45", "mechanism": "D3_Margin_Inst", "origin": "scanner", "source": "sfc", "col": "rz_amt_share"},
    {"cid": "W2_L4_lhb_lasa", "strategy": "L4_F061_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "lhb_lasa_buy_pct", "is_neg": True},
    {"cid": "W2_L2_mr_spread", "strategy": "L2_C2", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "F_up_dn_spread_yi"},
    {"cid": "W2_L2_mr_reflex", "strategy": "L2_C2", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "score_track4_reflex"},
    {"cid": "W2_L2_ir_cold90", "strategy": "L2_C2", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "ir_neg_coldwater_90d", "is_bin": True, "is_neg": True},
    {"cid": "W2_L2_amt_20d", "strategy": "L2_C2", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_20d_mean"},
    {"cid": "W2_L2_ret_20d", "strategy": "L2_C2", "mechanism": "D6_Pos_Memory", "origin": "scanner", "source": "sfc", "col": "ret_20d"},
    {"cid": "W2_L1_mr_spread", "strategy": "L1", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "F_up_dn_spread_yi"},
    {"cid": "W2_L1_mr_reflex", "strategy": "L1", "mechanism": "D4_Mainline_Ref", "origin": "scanner", "source": "mlr", "col": "score_track4_reflex"},
    {"cid": "W2_L1_ir_cold90", "strategy": "L1", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "ir_neg_coldwater_90d", "is_bin": True, "is_neg": True},
    {"cid": "W2_L1_amt_yi", "strategy": "L1", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_yi"},
    {"cid": "W2_L1_quant_share", "strategy": "L1", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "lhb_quant_net_ratio"},
    {"cid": "W2_L1_auth_nf", "strategy": "L1", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "auth_tape_nonfin_score"},
    # s_high priority from #32
    {"cid": "W2_shigh_amt_mega", "strategy": "s_high_S45", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "amt_mega_30yi", "is_bin": True, "is_neg": True},
    {"cid": "W2_shigh_micro", "strategy": "s_high_S45", "mechanism": "D2_Capacity_Liq", "origin": "scanner", "source": "sfc", "col": "micro_shrunk_flag", "is_bin": True, "is_neg": True},
    {"cid": "W2_shigh_inst1d", "strategy": "s_high_S45", "mechanism": "D3_Margin_Inst", "origin": "scanner", "source": "sfc", "col": "lhb_inst_net_1d_yi", "is_neg": True},
    {"cid": "W2_shigh_reopen", "strategy": "s_high_S45", "mechanism": "D1_Quant_Chip", "origin": "scanner", "source": "sfc", "col": "reopen_cnt"},
    {"cid": "W2_shigh_auth_nf", "strategy": "s_high_S45", "mechanism": "D5_Auth_Vol", "origin": "scanner", "source": "auth", "col": "auth_tape_nonfin_score"},
]


def main() -> None:
    t0 = time.time()
    engines, _ = load_all_engines(ALL_STRATS)
    buy_k, sig_k = set(), set()
    for eng in engines.values():
        buy_k.update(zip(eng.dts_buy.tolist(), eng.c6s.tolist()))
        sig_k.update(zip(eng.dts_sig.tolist(), eng.c6s.tolist()))
    hub = EraFeatureHub(buy_k, sig_k)
    print(f"[Wave2] Loaded 8 engines & hub in {time.time()-t0:.1f}s; running {len(WAVE2_SPECS)} candidates...", flush=True)

    results = []
    for idx, sp in enumerate(WAVE2_SPECS, 1):
        res = evaluate_candidate(sp, engines[sp["strategy"]], hub)
        results.append(res)
        t13 = res["tracks"]["AMT_13T"]
        b, bm = t13["best"], res["base"]
        pflag = "PASS" if t13["judge"]["pass"] else "----"
        print(
            f"  [{idx:02d}/{len(WAVE2_SPECS)}] {pflag} {sp['cid']:24s} ({sp['strategy']:10s}) | {b['variant']:12s}"
            f" | 21Q3:{b['21_24Q3_nav80']/max(bm['21_24Q3_nav80'],1e-9):.2f}x"
            f" 24Q4:{b['24Q4_nav80']/max(bm['24Q4_nav80'],1e-9):.2f}x"
            f" 25:{b['2025_nav80']/max(bm['2025_nav80'],1e-9):.2f}x(st1m={b['2025_st1_marg_ratio']:.2f})"
            f" 26:{b['2026_nav80']/max(bm['2026_nav80'],1e-9):.2f}x(st1m={b['2026_st1_marg_ratio']:.2f})"
            f" chg={b['5Y_drop_n']+b['5Y_add_n']:2d} |r|={res['ortho']['max_abs_r']:.2f}",
            flush=True,
        )

    (INJ_DIR / "wave2_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    n_pass = sum(1 for r in results if r["tracks"]["AMT_13T"]["judge"]["pass"])
    print(f"[Wave2 DONE in {time.time()-t0:.1f}s] total={len(results)}, AMT_13T_pass={n_pass}", flush=True)


if __name__ == "__main__":
    main()
