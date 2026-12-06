#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""sm_specs.py — Pre-registered Buwen divergence wave state-machine exit variants."""
from __future__ import annotations

from typing import Any


def build_sm_specs() -> dict[str, dict[str, Any]]:
    div_params = {
        "c2d_mkt_amt": 1.05, "c2d_mkt_adv": 0.32, "c2d_mkt_nuke": 0.10, "c2d_mkt_brk": 0.35,
        "c2d_sec_p5": 0.03, "c2d_sec_amt": 1.25, "c2d_sec_wash": 0.25, "c2d_sec_med": -0.005,
    }
    clx_params = {
        "clx_ret_th": 0.08, "clx_sec_ret": 0.06, "clx_avm_th": 1.50, "clx_min_cr": 0.05,
    }
    e0_base = {
        "zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09,
        **div_params, **clx_params,
    }

    def _s(label: str, group: str, **kw: Any) -> dict[str, Any]:
        return {"label": label, "group": group, "cfg": {**e0_base, **kw}}

    return {
        "E0_BASE": _s("Frozen L4.6 E0 (ThickTrail 20%/9% + ZT-Ride 3d + H_base)", "BASE"),
        "E0_NoTrail": _s("E0_NoTrail (Pure Clock + ZT-Ride 3d, NO ThickTrail)", "CONTROL", ma5_harv=False),
        "XD2_Naive_MktDiv": _s(
            "Naive XD2: 1st Mkt ConsToDiv -> t+1 open", "NAIVE",
            div_src="mkt", skip_first_n=0, exit_on_div_mode="naive_open", naive_rsn="XD2_MKT_C2D",
        ),
        "XC1_Naive_3B_YinCrash": _s(
            "Naive XC1: 1st SW2 >=3B Leader YinCrash -> t+1 open", "NAIVE",
            div_src="xc1", skip_first_n=0, exit_on_div_mode="naive_open", naive_rsn="XC1_3B_YINCRASH",
        ),
        "XD3_Naive_CombDiv": _s(
            "Naive XD3: 1st CombDiv (Mkt|Sec|XC1) -> t+1 open", "NAIVE",
            div_src="comb", skip_first_n=0, exit_on_div_mode="naive_open", naive_rsn="XD3_COMB_DIV",
        ),
        "SM1_RepairCheck_Close": _s(
            "SM1: CombDiv -> check t+1 repair; exit t+1 close if fail", "SM1",
            div_src="comb", skip_first_n=0, exit_on_div_mode="repair_check", repair_exit_open=False,
        ),
        "SM1_RepairCheck_T2Open": _s(
            "SM1 (t+2o sens): CombDiv -> fail t+1 repair -> t+2 open", "SM1_SENS",
            div_src="comb", skip_first_n=0, exit_on_div_mode="repair_check", repair_exit_open=True,
        ),
        "SM1_XD2_RepairClose": _s(
            "SM1_XD2: Mkt ConsToDiv -> fail t+1 repair -> t+1 close", "SM1_SUB",
            div_src="mkt", skip_first_n=0, exit_on_div_mode="repair_check", repair_exit_open=False,
        ),
        "SM1_XC1_RepairClose": _s(
            "SM1_XC1: 3B YinCrash -> fail t+1 repair -> t+1 close", "SM1_SUB",
            div_src="xc1", skip_first_n=0, exit_on_div_mode="repair_check", repair_exit_open=False,
        ),
        "SM2a_Skip1st_2ndOpen": _s(
            "SM2: Ignore 1st CombDiv -> exit t+1 open on 2nd div", "SM2",
            div_src="comb", skip_first_n=1, exit_on_div_mode="naive_open", naive_rsn="SM2_2ND_DIV_OPEN",
        ),
        "SM3_2ndDiv_FailRepair_Close": _s(
            "SM3: Ignore 1st CombDiv -> 2nd+ fail t+1 repair -> t+1 close", "SM3",
            div_src="comb", skip_first_n=1, exit_on_div_mode="repair_check", repair_exit_open=False,
        ),
        "SM3_2ndDiv_FailRepair_T2Open": _s(
            "SM3 (t+2o sens): Ignore 1st CombDiv -> 2nd+ fail -> t+2 open", "SM3_SENS",
            div_src="comb", skip_first_n=1, exit_on_div_mode="repair_check", repair_exit_open=True,
        ),
        "SM4a_ClimaxHarvest_BaseHold": _s(
            "SM4a: Post-1st-Div Climax Harvest (+8%/sec, 1.5x vol) close, H_base", "SM4",
            div_src="comb", use_climax=True, exit_on_div_mode="none", clx_exit_open=False,
        ),
        "SM4a_Climax_T1Open": _s(
            "SM4a (t+1o sens): Post-1st-Div Climax Harvest -> t+1 open, H_base", "SM4_SENS",
            div_src="comb", use_climax=True, exit_on_div_mode="none", clx_exit_open=True,
        ),
        "SM4a_Climax6pct_BaseHold": _s(
            "SM4a (+6% sens): Post-1st-Div Climax (+6%, 1.5x vol) close, H_base", "SM4_SENS",
            div_src="comb", use_climax=True, exit_on_div_mode="none", clx_ret_th=0.06,
        ),
        "SM4b_ClimaxHarvest_Cap20d": _s(
            "SM4b: Post-1st-Div Climax Harvest close + dynamic 20d cap", "SM4",
            div_src="comb", use_climax=True, exit_on_div_mode="none", dyn_cap=20,
        ),
        "SM5a_FullWave_BaseHold": _s(
            "SM5a: SM4 Climax + SM3 2ndDivFailRepair (NoTrail, H_base)", "SM5",
            ma5_harv=False, div_src="comb", skip_first_n=1, use_climax=True,
            exit_on_div_mode="repair_check", repair_exit_open=False, clx_exit_open=False,
        ),
        "SM5a_FullWave_NextOpen": _s(
            "SM5a (open sens): SM4 t+1o + SM3 t+2o (NoTrail, H_base)", "SM5_SENS",
            ma5_harv=False, div_src="comb", skip_first_n=1, use_climax=True,
            exit_on_div_mode="repair_check", repair_exit_open=True, clx_exit_open=True,
        ),
        "SM5b_FullWave_Cap20d": _s(
            "SM5b: SM4 Climax + SM3 2ndDivFailRepair (NoTrail, Cap 20d)", "SM5",
            ma5_harv=False, div_src="comb", skip_first_n=1, use_climax=True,
            exit_on_div_mode="repair_check", dyn_cap=20,
        ),
        "SM5b_FullWave_Cap25d": _s(
            "SM5b (25d): SM4 Climax + SM3 2ndDivFailRepair (NoTrail, Cap 25d)", "SM5_SENS",
            ma5_harv=False, div_src="comb", skip_first_n=1, use_climax=True,
            exit_on_div_mode="repair_check", dyn_cap=25,
        ),
        "SM5c_RegimeAware_BaseHold": _s(
            "SM5c: Regime-aware (POL 1st-div, ROT 2nd, Bull SG/US/PB 3rd) + Climax (NoTrail, H_base)", "SM5_REGIME",
            ma5_harv=False, div_src="comb", use_climax=True, exit_on_div_mode="repair_check",
            regime_aware=True, pol_skip=0, rot_skip=1, bull_skip=2,
        ),
        "SM5d_RegimeAware_BullCap20d": _s(
            "SM5d: SM5c + Bull SG/US/PB dynamic 20d cap when reg_dual (NoTrail)", "SM5_REGIME",
            ma5_harv=False, div_src="comb", use_climax=True, exit_on_div_mode="repair_check",
            regime_aware=True, pol_skip=0, rot_skip=1, bull_skip=2, regime_cap20=True,
        ),
        "SM6a_NoTrail_ClimaxOnly": _s(
            "SM6a: E0_NoTrail + SM4 Climax Harvest ONLY (H_base)", "SM6",
            ma5_harv=False, div_src="comb", use_climax=True, exit_on_div_mode="none",
        ),
        "SM6b_NoTrail_2ndDivOnly": _s(
            "SM6b: E0_NoTrail + SM3 2ndDivFailRepair ONLY (H_base)", "SM6",
            ma5_harv=False, div_src="comb", skip_first_n=1, use_climax=False, exit_on_div_mode="repair_check",
        ),
    }
