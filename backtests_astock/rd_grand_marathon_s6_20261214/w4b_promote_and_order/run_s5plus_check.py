#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_s5plus_check.py — Cross-verify top Wave 4B finalists on S5_Plus (T9b_SAFE_TRIM_14F + L2_WEAK_OPEN_M30)."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W2A = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2a_main_factor_trim"
W2B = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w2b_main_exit_and_switch"
for _p in (CUR, W2A, W2B):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _trim_common as wc  # noqa: E402
import _step3_hooks as s3h  # noqa: E402
import step3_s5_trim_portfolio_verify as s3v  # noqa: E402
import _w4b_data as wd  # noqa: E402
import _w4b_eval as we  # noqa: E402


def _apply_l2_m30_stk(df: pd.DataFrame, stk_map: dict[str, dict[str, Any]], cal_set: set[str]) -> pd.DataFrame:
    import json
    from _t2_yield_data import dt_px_half_up
    recs = []
    for r in df.to_dict("records"):
        if r["sid"] == "s_20cm_l2_inst" and not bool(r.get("is_untrig", False)):
            c6 = str(r["code6"]).zfill(6)
            bd, ed_nat = str(r["buy_date"])[:10], str(r["exit_date"])[:10]
            stk = stk_map.get(c6)
            segs = json.loads(r["mtm_pairs_json"]) if isinstance(r["mtm_pairs_json"], str) else list(r["mtm_pairs_json"])
            if stk and bd in stk["d2i"] and ed_nat in stk["d2i"] and segs:
                b0, e_nat = stk["d2i"][bd], stk["d2i"][ed_nat]
                if (not bool(stk["is_zt"][b0])) and (b0 + 1 <= e_nat):
                    k1 = b0 + 1
                    pc1, o1 = float(stk["pre_close"][k1]), float(stk["open"][k1])
                    dt1 = dt_px_half_up(pc1, str(stk["mkt"][k1]), bool(stk["is_st"][k1]))
                    if pc1 > 0 and (o1 / pc1 - 1.0) < -0.030 and o1 > dt1 + 1e-6:
                        buy_adj = float(stk["ao"][b0]) if int(r["buy_hhmm"]) <= 925 else float(stk["ac"][b0]) / float(segs[0][1])
                        ao1 = float(stk["ao"][k1])
                        nr = (ao1 / buy_adj) * 0.992 - 1.0
                        p0 = float(stk["ac"][b0]) / buy_adj
                        p1 = (ao1 * 0.992) / float(stk["ac"][b0])
                        r = {**r, "exit_date": stk["dates"][k1], "exit_hhmm": 925, "net_ret": float(nr), "mtm_pairs_json": json.dumps([[bd, p0], [stk["dates"][k1], p1]])}
        recs.append(r)
    return pd.DataFrame(recs)


def build_s5_plus_pools(stk_map: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    env_trim = wc.load_s5_env()
    st, cache = env_trim["st"], env_trim["cache"]
    hub, _ = wc.gh.build_full_hub(st)
    pkg = pickle.load(open(wc.gh.RELAY_G5.parent / "_cache/relay_master.pkl", "rb"))
    import _relay_exit_builder as reb, _relay_mtm_lib as rmtm
    tox_lu = reb.load_strict_tox_lookup()
    strict_df = reb.make_strict_truedef_fn(tox_lu)
    ov_maps = {
        "ov_s1c": reb.build_exit_override_map(pkg, "1to2", {"mode": "cut_0935_weak", "cond_fn": strict_df}),
        "ov_s2c": reb.build_exit_override_map(pkg, "1to2", {"mode": "tight_1030_vwap", "cond_fn": strict_df}),
    }
    all_codes = set(st["b2"]["code6"].astype(str).str.zfill(6)) | set(st["b3"]["code6"].astype(str).str.zfill(6))
    sfc_map = rmtm.load_sfc_daily_map(all_codes)
    from _s5_specs import build_all_candidate_specs
    specs_map = {sp["cid"]: sp for sp in build_all_candidate_specs(hub, st)}
    env_trim.update({"hub": hub, "tox_lu": tox_lu, "ov_maps": ov_maps, "sfc_map": sfc_map, "specs_map": specs_map})
    t5_clean = cache["v3_clean"][cache["v3_clean"]["sid"] == "s_5ban"].copy()
    lu = s3h.load_trim_lookups()
    hk_t9b = s3h.build_hooks(lu, wc.s5p._l4_f061_hook(), sh_drops=("f_n_zt", "f_kpl_theme", "f_top_locked"), l1_drop_spb=True)
    v2_t9b, v3_t9b = s3v._build_s5_pools(env_trim, hk_t9b, t5_clean)
    cal_set = set(cache["cal_h"]) | set(cache["cal_l"])
    return _apply_l2_m30_stk(v2_t9b, stk_map, cal_set), _apply_l2_m30_stk(v3_t9b, stk_map, cal_set)


def main() -> None:
    t0 = time.time()
    env = wd.load_w4b_env()
    v2_plus, v3_plus = build_s5_plus_pools(env["stk_map"])
    env["ctx"]["cache"]["v2_p13"] = v2_plus
    env["ctx"]["cache"]["v3_clean"] = v3_plus
    base = env["ctx"]["base"]
    prev_all, ice_3d = base["prev_all"], base["raw_pit"]["ice_3d_max"]
    base_res = we.build_base_res(env)
    v3 = env["v3"]
    s4, c3 = v3["Abn_S4Pure"], v3["Abn_C3"]
    y5_13 = v3["Y5_V3"][v3["Y5_V3"]["t1_mkt_t"] >= 1.3].copy()
    c1_15 = v3["C1_V3"][v3["C1_V3"]["t1_dt_cnt"] >= 15].copy()

    def _inj(specs, is_t2=True, prio=14.0):
        return pd.concat([wd.make_cand_rows(d, nm, prev_all, ice_3d, is_tier2=is_t2, sub_prio=sp, promo_prio=prio) for d, nm, sp in specs], ignore_index=True)

    tests = [
        ("00_S5_PLUS_BASE", None, "plan_A"),
        ("S5P_T2_S4Pure_plan_A", _inj([(s4, "S4", 0.1)]), "plan_A"),
        ("S5P_T2_Abn_plan_A", _inj([(s4, "S4", 0.1), (c3, "C3", 0.2)]), "plan_A"),
        ("S5P_T2_Abn_plan_B", _inj([(s4, "S4", 0.1), (c3, "C3", 0.2)]), "plan_B"),
        ("S5P_T2_Abn_gt_Y5_plan_A", _inj([(s4, "S4", 0.1), (c3, "C3", 0.2), (y5_13, "Y5", 0.3)]), "plan_A"),
        ("S5P_T2_Abn_gt_Y5_plan_B", _inj([(s4, "S4", 0.1), (c3, "C3", 0.2), (y5_13, "Y5", 0.3)]), "plan_B"),
        ("S5P_T2_Abn_gt_Y5_gt_C1DT15_plan_A", _inj([(s4, "S4", 0.1), (c3, "C3", 0.2), (y5_13, "Y5", 0.3), (c1_15, "C1_15", 0.4)]), "plan_A"),
        ("S5P_T0_S4Pure_P0.15", _inj([(s4, "S4", 0.1)], is_t2=False, prio=0.15), "plan_A"),
    ]
    rows = [we.eval_w4b_row(env, base_res, tg, ij, yield_mode=ym) for tg, ij, ym in tests]
    df = pd.DataFrame(rows)
    b_m2, b_m3 = df.loc[0, "M2_120x"], df.loc[0, "M3_120x"]
    df["M2_lift120%"] = ((df["M2_120x"] / b_m2 - 1.0) * 100.0).round(2)
    df["M3_lift120%"] = ((df["M3_120x"] / b_m3 - 1.0) * 100.0).round(2)
    df.to_csv(CUR / "w4b_s5plus_verify.csv", index=False)
    print(f"[S5_PLUS CHECK DONE in {time.time()-t0:.1f}s]")
    cols = ["tag", "M2_120x", "M2_lift120%", "P1a_120x", "M3_inj_n", "M3_drop", "M3_casc", "M3_120x", "M3_lift120%", "M3_stCasc_120x", "M3_inj_ex1", "M3_inj_ex3", "M3_mdd120", "P3_120x", "P4_120x"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
