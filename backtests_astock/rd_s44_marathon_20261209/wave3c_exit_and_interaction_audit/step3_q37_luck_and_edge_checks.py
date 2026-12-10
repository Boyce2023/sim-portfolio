#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_q37_luck_and_edge_checks.py — Q3.7 ALPHA/strip checks + Q3.8 W2A alignment, U2 21-24 trades & clean shortlist."""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w3c_lib as w3c  # noqa: E402
import _w3c_exit_sim as wes  # noqa: E402
import _w3c_q38_builder as q38b  # noqa: E402
import _ice_lib as il  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _w2a_common as wc2a  # noqa: E402
import _w2a_s43_helper as sh2a  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL  # noqa: E402

P421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}
ALPHA_CFG = {
    "u1_abn": True, "u2_vetol4": True, "u3a_34": True, "u3b_45": True,
    "u4_b1_250": True, "u4_b2_c1k": True, "u4_prio421": True, "u4_sw2": True,
    "u4_w2dt": True, "u4_688": True, "u4_firstord": False, "u5_abn12": True, "u6_5ban_lt22": True,
}
CLEAN_CFG = {**ALPHA_CFG, "u4_w2dt": False, "u4_688": False}


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    comp = q38b.load_all_components(assets, dm)
    px_b = pickle.load(open(w3c.SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/hd_px_dict.pkl", "rb"))
    px_map = w3c.build_unified_px_map(assets, px_b)
    sh_map, sz_map = px_b["sh_map"], px_b["sz_map"]
    resets_map = w3c.load_severe_resets_map()
    cal_set = set(px_b["sh_map"].keys()) | set(assets["cal_full"])

    # 1) Q3.7 explicit cascade-luck strip for s_3to4__ZTRide93 on W1_9 / W1_T0_SZ, plus test exits inside CANDIDATE_S44_ALPHA
    s43_diffs = pd.read_csv(w3c.OUT_DIR / "q37_s43_merged_diffs.csv")
    d30_w1, pmap_9 = q38b.apply_cfg_to_dfs(comp, {**{k: False for k in ALPHA_CFG}, "u1_abn": True, "u2_vetol4": True}, "S44_9Strat", "030")
    d80_w1, _ = q38b.apply_cfg_to_dfs(comp, {**{k: False for k in ALPHA_CFG}, "u1_abn": True, "u2_vetol4": True}, "S44_9Strat", "080")
    need_c = set(d80_w1.loc[d80_w1["sid"].isin(["s_1to2", "s_2to3", "s_3to4", "s_4to5"]), "code6"].astype(str).str.zfill(6))
    need_c |= set(pd.DataFrame(comp["o34_dt17"][1])["code6"].astype(str).str.zfill(6))
    lu_5m = w3c.load_unified_5m_bars(assets, need_c)

    def _swap_sid_exit(d30: pd.DataFrame, d80: pd.DataFrame, sid: str, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        s3 = d30[d30["sid"] == sid].copy().reset_index(drop=True)
        s8 = d80[d80["sid"] == sid].copy().reset_index(drop=True)
        n3 = pd.DataFrame([wes.apply_exit_variant_to_trade(r, px_map.get(str(r["code6"]).zfill(6)), lu_5m, sh_map, sz_map, resets_map, cal_set, mode, 0.0030) for r in s3.to_dict("records")])
        n8 = pd.DataFrame([wes.apply_exit_variant_to_trade(r, px_map.get(str(r["code6"]).zfill(6)), lu_5m, sh_map, sz_map, resets_map, cal_set, mode, 0.0080) for r in s8.to_dict("records")])
        for x in (n3, n8):
            for c in ("is_changed", "used_5m", "has_5m_d2", "exit_tag"):
                if c in x.columns:
                    x.drop(columns=[c], inplace=True)
        return pd.concat([d30[d30["sid"] != sid], n3], ignore_index=True), pd.concat([d80[d80["sid"] != sid], n8], ignore_index=True)

    edge_rows = []
    # Strip s_3to4__ZTRide93 bridge trades on W1_9 and W1_T0_SZ
    for scope in ("S44_9Strat", "S44_WithTier0_SZ"):
        w1_cfg = {**{k: False for k in ALPHA_CFG}, "u1_abn": True, "u2_vetol4": True}
        b30, pm = q38b.apply_cfg_to_dfs(comp, w1_cfg, scope, "030")
        b80, _ = q38b.apply_cfg_to_dfs(comp, w1_cfg, scope, "080")
        rk = s2b.make_custom_rank_key(pm, "s4_default", None)
        x30, x80 = _swap_sid_exit(b30, b80, "s_3to4", "ZTRide93")
        r30_f, r80_f = s2b.run_9strat_slot_sim(assets, x30, x80, rk, "2025-01-02", "2026-12-03")
        edge_rows.append(w3c.eval_d15_s43(r30_f, r80_f, scope, "Q37_W1_s3to4_ZTRide93_Full"))
        for ltag, blks in [("StripTop1(孚日股份)", [("2025-11-07", "002083")]),
                           ("StripAll6Adds", [("2025-11-07", "002083"), ("2025-02-25", "300918"), ("2025-07-31", "688189"), ("2025-06-24", "301213"), ("2025-06-26", "300368"), ("2025-02-21", "300246")])]:
            bset = set(blks)
            m3 = pd.Series(list(zip(x30["buy_date"].astype(str), x30["code6"].astype(str)))).isin(bset).to_numpy(bool)
            m8 = pd.Series(list(zip(x80["buy_date"].astype(str), x80["code6"].astype(str)))).isin(bset).to_numpy(bool)
            r30s, r80s = s2b.run_9strat_slot_sim(assets, x30[~m3], x80[~m8], rk, "2025-01-02", "2026-12-03")
            edge_rows.append(w3c.eval_d15_s43(r30s, r80s, scope, f"Q37_W1_s3to4_ZTRide93_{ltag}"))

        # Test ZTRide93 / 1345 inside CLEAN_S44_ALPHA
        a30, apm = q38b.apply_cfg_to_dfs(comp, CLEAN_CFG, scope, "030")
        a80, _ = q38b.apply_cfg_to_dfs(comp, CLEAN_CFG, scope, "080")
        ark = s2b.make_custom_rank_key(apm, "s4_default", P421)
        ar30, ar80 = s2b.run_9strat_slot_sim(assets, a30, a80, ark, "2025-01-02", "2026-12-03")
        edge_rows.append(w3c.eval_d15_s43(ar30, ar80, scope, "CLEAN_ALPHA_BASE"))
        for sid, md in [("s_3to4", "ZTRide93"), ("s_1to2", "1345_NotZT_RedDay"), ("s_1to2", "1345_NotZT_Loss"), ("s_2to3", "1345_NotZT_RedDay")]:
            sx30, sx80 = _swap_sid_exit(a30, a80, sid, md)
            sr30, sr80 = s2b.run_9strat_slot_sim(assets, sx30, sx80, ark, "2025-01-02", "2026-12-03")
            edge_rows.append(w3c.eval_d15_s43(sr30, sr80, scope, f"CLEAN_ALPHA_{sid}__{md}"))

    # 2) Q3.8 U3a pure-T17 (on W2A_BASE vs on PKL_s34 untrig baseline) & 2021-2024 U2 dropped L4 trades
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    d34 = pickle.load(open(wc2a.CACHE_DIR / "w2a_3to4_data.pkl", "rb"))
    d45 = pickle.load(open(wc2a.CACHE_DIR / "w2a_4to5_data.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}
    ref30 = sh2a.build_ref_lookups(comp["pack"]["d30_9"]); ref80 = sh2a.build_ref_lookups(comp["pack"]["d80_9"]); abnc = {}
    o34_base = sh2a.get_3to4_s43_rows(d34, s42, "BASE", ref30, ref80, assets["bps_lu"], prev_m, dm, abnc)
    o45_base = sh2a.get_4to5_s43_rows(d45, "BASE", ref30, ref80, assets["bps_lu"], prev_m, dm, abnc)
    comp_w2a_base = {**comp, "o34_dt17": o34_base, "o45_hq": o45_base}

    for scope in ("S44_9Strat", "S44_WithTier0_SZ"):
        for tag, cp, c_ov in [
            ("CLEAN_ALPHA_W2A_BASE_NoU3(BASE34+BASE45)", comp_w2a_base, CLEAN_CFG),
            ("CLEAN_ALPHA_W2A_OnlyHQ(BASE34+HQ45)", {**comp, "o34_dt17": o34_base}, CLEAN_CFG),
            ("CLEAN_ALPHA_W2A_OnlyDT17(DT17_34+BASE45)", {**comp, "o45_hq": o45_base}, CLEAN_CFG),
            ("CLEAN_ALPHA_PKL_NoU3(PKL34+PKL45)", comp, {**CLEAN_CFG, "u3a_34": False, "u3b_45": False}),
            ("CLEAN_ALPHA_PKL_OnlyHQ(PKL34+HQ45)", comp, {**CLEAN_CFG, "u3a_34": False}),
            ("CLEAN_ALPHA_NoW2A_OnlyTriggeredDT17(KeepPKLUntrig+HQ)", comp, CLEAN_CFG),
        ]:
            if "KeepPKLUntrig" in tag:
                # Keep exact PKL untrig rows for s_3to4 & swap ONLY the triggered/non-untrig rows from DT17
                d30, apm = q38b.apply_cfg_to_dfs(comp, {**CLEAN_CFG, "u3a_34": False}, scope, "030")
                d80, _ = q38b.apply_cfg_to_dfs(comp, {**CLEAN_CFG, "u3a_34": False}, scope, "080")
                dt30 = pd.DataFrame([r for r in comp["o34_dt17"][0] if not r["is_untrig"]])
                dt80 = pd.DataFrame([r for r in comp["o34_dt17"][1] if not r["is_untrig"]])
                d30 = pd.concat([d30[~((d30["sid"] == "s_3to4") & (~d30["is_untrig"]))], dt30], ignore_index=True)
                d80 = pd.concat([d80[~((d80["sid"] == "s_3to4") & (~d80["is_untrig"]))], dt80], ignore_index=True)
                d30 = d30[~h7.build_filter_mask(d30, ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], True)].copy()
                d80 = d80[~h7.build_filter_mask(d80, ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], True)].copy()
            else:
                d30, apm = q38b.apply_cfg_to_dfs(cp, c_ov, scope, "030")
                d80, _ = q38b.apply_cfg_to_dfs(cp, c_ov, scope, "080")
            ark = s2b.make_custom_rank_key(apm, "s4_default", P421)
            r30, r80 = s2b.run_9strat_slot_sim(assets, d30, d80, ark, "2025-01-02", "2026-12-03")
            edge_rows.append(w3c.eval_d15_s43(r30, r80, scope, tag))

    pd.DataFrame(edge_rows).to_csv(w3c.OUT_DIR / "q37_q38_edge_checks.csv", index=False)

    # 3) Inspect U2 (VetoL4_Ice>=3) 2021-2024 Full9 diffs + check 2026-12-02 Tier0_SZ vs 9Strat
    cal_2124 = [d for d in assets["ra_full"]["cal_5y"] if "2021-11-16" <= d <= "2024-12-31"]
    a21 = {**assets, "cal_full": cal_2124}
    d30_a, pm_a = q38b.apply_cfg_to_dfs(comp, CLEAN_CFG, "IS21_24_FULL9", "030")
    d80_a, _ = q38b.apply_cfg_to_dfs(comp, CLEAN_CFG, "IS21_24_FULL9", "080")
    d30_u2, pm_u2 = q38b.apply_cfg_to_dfs(comp, {**CLEAN_CFG, "u2_vetol4": False}, "IS21_24_FULL9", "030")
    d80_u2, _ = q38b.apply_cfg_to_dfs(comp, {**CLEAN_CFG, "u2_vetol4": False}, "IS21_24_FULL9", "080")
    _, r80_a21 = s2b.run_9strat_slot_sim(a21, d30_a, d80_a, s2b.make_custom_rank_key(pm_a, "s4_default", P421), "2021-11-16", "2024-12-31")
    _, r80_u221 = s2b.run_9strat_slot_sim(a21, d30_u2, d80_u2, s2b.make_custom_rank_key(pm_u2, "s4_default", P421), "2021-11-16", "2024-12-31")
    ak21 = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80_a21["tdf"].itertuples()}
    uk21 = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80_u221["tdf"].itertuples()}
    print("=== 21-24 U2(VetoL4_Ice>=3) DROPPED TRADES (in NoU2, dropped by U2) ===")
    for k in sorted(set(uk21) - set(ak21)):
        print("  DROP:", k, uk21[k])
    print("=== 21-24 U2 ADDED TRADES ===")
    for k in sorted(set(ak21) - set(uk21)):
        print("  ADD:", k, ak21[k])

    # Also check what L1_688_-4 & L1_W2DT_-6 actually touch in pack["l1"] & S4.3
    d80_t0, pm_t0 = q38b.apply_cfg_to_dfs(comp, CLEAN_CFG, "S44_WithTier0_SZ", "080")
    d30_t0, _ = q38b.apply_cfg_to_dfs(comp, CLEAN_CFG, "S44_WithTier0_SZ", "030")
    _, r80_t0 = s2b.run_9strat_slot_sim(assets, d30_t0, d80_t0, s2b.make_custom_rank_key(pm_t0, "s4_default", P421), "2025-01-02", "2026-12-03")
    t1202 = r80_t0["tdf"][r80_t0["tdf"]["buy_date"] >= "2026-11-28"]
    print("=== Tier0_SZ trades >= 2026-11-28 ===")
    print(t1202[["buy_date", "exit_date", "sid", "code6", "name", "net_ret"]].to_string(index=False))
    print(f"[DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
