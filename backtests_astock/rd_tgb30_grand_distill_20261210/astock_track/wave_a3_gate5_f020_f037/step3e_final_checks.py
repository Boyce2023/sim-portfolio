#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3e_final_checks.py — Quick check: F037 4to5 on S4.4 CLEAN_HALF_QUANT & 2026 OOS hit counts."""
from __future__ import annotations

import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _a3_common as ac, _w4a_builder as wb, _fm_daybyday_engine as fe, _fm_pit_audit as pa  # noqa: E402
import _w2a_s43_helper as sh2a, run_wave5b_audit as w5  # noqa: E402
import step1_h7_s43_abn_filters as h7, step1_lo_factor_ablation as s1, step2b_9strat_swap_sim as s2b  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL  # noqa: E402


def main() -> None:
    d45 = pickle.load(open(ac.W2A_DIR / "_cache/w2a_4to5_data.pkl", "rb"))
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    raw_pit = pa.recompute_causal_sfc_tables()
    zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
    comp = wb.load_w4a_bundle()
    assets, cal_all = comp["assets"], raw_pit["cal_all"]
    prev_all = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    enr = pa.enrich_missing_pit_features([
        comp["pack"]["d30_9"], comp["pack"]["d80_9"], pd.DataFrame(comp["o34_d"][0]),
        pd.DataFrame(comp["o34_d"][1]), pd.DataFrame(comp["o45_h"][0]), pd.DataFrame(comp["o45_h"][1]),
    ], prev_all, raw_pit["ice_3d_max"])
    comp["pack"]["d30_9"], comp["pack"]["d80_9"] = enr[0], enr[1]
    comp["o34_d"] = (enr[2].to_dict("records"), enr[3].to_dict("records"))
    comp["o45_h"] = (enr[4].to_dict("records"), enr[5].to_dict("records"))

    tp45 = set(zip(d45["df_all"]["dt"].astype(str).str[:10], d45["df_all"]["c6"].astype(str).str.zfill(6)))
    _, lu37 = ac.build_lu_all(["F037"], target_pairs=tp45)
    df45 = d45["df_all"].copy()
    h37 = np.array([lu37["F037"].get((str(d)[:10], str(c).zfill(6)), {}).get("t1_no_inst_hi_px", 0.0) >= 1.0 for d, c in zip(df45["dt"], df45["c6"])])
    sc_hq = df45["base_sc"].to_numpy(float) - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"]).to_numpy(float)
    print("=== F037 4to5 STANDALONE ON CLEAN_HALF_QUANT (S4.4 4to5) ===")
    for w in (0.0, 4.0, 8.0, 12.0):
        ev = s1.eval_4to5_variant(d45, s42, sc_hq + np.where(h37, w, 0.0), 114.0)
        fd = s1._flatten_ev("4to5", f"POS_+{int(w)}", ev)
        print(f"  w=+{int(w):2d}: 21_24=({fd['21_24_n']},{fd['21_24_nav80']:.2f}x) 25=({fd['25_n']},{fd['25_nav80']:.2f}x) 26=({fd['26_n']},{fd['26_nav80']:.2f}x) 5Y={fd['5Y_nav80']:.2f}x mdd={fd['5Y_mdd80']:.2f}%")
    # Check F037 4to5 POS_+8 / +12 in full Gate 5
    cal_h = [d for d in cal_all if "2021-11-16" <= d <= "2024-12-31"]
    cal_l = [d for d in assets["cal_full"] if "2025-02-13" <= d <= "2026-12-03"]
    b_h80, pm_h, sp_h = w5._build_2124_df(comp, wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False), "080", "2021-11-16")
    b_l80, pm_l, sp_l = wb.build_step_dfs(comp, wb.cfg_full(s6_u5_abn12_p14=False), "TrackB_Tier0_SZ", "080")
    ref30, ref80 = sh2a.build_ref_lookups(comp["pack"]["d30_9"]), sh2a.build_ref_lookups(comp["pack"]["d80_9"])
    bps_lu = assets["bps_lu"]
    for w in (8.0, 12.0):
        sc_w = sc_hq + np.where(h37, w, 0.0)
        m = df45["can_buy"].to_numpy(bool) & (sc_w >= 114.0)
        rows80 = []
        for idx in np.flatnonzero(m):
            r = df45.iloc[idx]; bd, c6, scv = str(r["dt"])[:10], str(r["c6"]).zfill(6), float(sc_w[idx])
            k = ("s_4to5", bd, c6, False)
            if k in ref80:
                rows80.append({**ref80[k], "score": scv, "_has_abn": True})
            else:
                p30, r30, r80 = r["mtm_pairs_030"], float(r["net_ret_030"]), float(r["net_ret_080"])
                rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
                p80 = [[p[0], p[1] * rat if i == len(p30) - 1 else p[1]] for i, p in enumerate(p30)]
                rows80.append({"buy_date": bd, "buy_hhmm": int(r["buy_hhmm"]), "exit_date": str(r["exit_dt"])[:10], "exit_hhmm": int(r["exit_hhmm"]), "code6": c6, "name": str(r["name"]), "strategy": "4to5", "sid": "s_4to5", "tier": "4to5_SJ114_7f_DtDefer", "score": scv, "is_untrig": False, "tie_amt_bps": float(bps_lu.get((bd, c6), 0.0)), "open_pct": float(r["open_pct"]), "sv_org_60d": 0, "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0, "_needs_abn": True, "net_ret": r80, "mtm_pairs_json": json.dumps(p80)})
        o80 = pa.enrich_missing_pit_features([pd.DataFrame(sh2a._enrich_new_rows(rows80, prev_all, comp["dm"], {}))], prev_all, raw_pit["ice_3d_max"])[0]
        o80 = o80[~h7.build_filter_mask(o80, wb.W1_RULES, True)].copy()
        vh80 = pd.concat([b_h80[b_h80["sid"] != "s_4to5"], o80[o80["buy_date"] < "2025-01-01"]], ignore_index=True)
        vl80 = pd.concat([b_l80[b_l80["sid"] != "s_4to5"], o80], ignore_index=True)
        rh = fe.run_daybyday_forward_mirror(assets, vh80, s2b.make_custom_rank_key(pm_h, "s4_default", sp_h), cal_h, prev_all, raw_pit["hs300_map"], "080", ice_3d_map=raw_pit["ice_3d_max"])
        rl = fe.run_daybyday_forward_mirror(assets, vl80, s2b.make_custom_rank_key(pm_l, "s4_default", sp_l), cal_l, prev_all, raw_pit["hs300_map"], "080", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"])
        mh = fe.calc_full_d15_metrics(rh["dr"], rh["dr"], rh["c300"], rh["tdf"], rh["cal"], "2021-11-16", "2024-12-31")
        ml = fe.calc_full_d15_metrics(rl["dr"], rl["dr"], rl["c300"], rl["tdf"], rl["cal"], "2025-02-13", "2026-12-03")
        m26 = fe.calc_full_d15_metrics(rl["dr"], rl["dr"], rl["c300"], rl["tdf"], rl["cal"], "2026-01-01", "2026-12-03")
        print(f"  FullGate5 4to5 POS_+{int(w)}: M2={mh['nav_80x']}x(mdd={mh['mdd%']}%) | M3={ml['nav_80x']}x(mdd={ml['mdd%']}%, 26={m26['nav_80x']}x)")


if __name__ == "__main__":
    main()
