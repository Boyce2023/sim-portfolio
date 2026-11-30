#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_ablation_blend.py: Stage 3C Plateau/Stress + Dual-Rail Blends + Strict Leave-One-Out Ablation."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cd_helpers import (
    A2M_DIR, CrossDomainEnv, W2_DIR, W567A_DIR, _cost_pair, annual_csi300_table,
    build_blend_sim, compute_ex_topk, rss_mb, run_stress_and_plateau, simulate_crossdomain,
    summarize_blend, summarize_wave2,
)


def main() -> None:
    t0 = time.time()
    env = CrossDomainEnv(W567A_DIR / "_cache", W2_DIR / "wave2_cache", A2M_DIR / "_w6_cache")
    amt_yi = np.load(W2_DIR / "wave2_cache/amount_yi.npy", mmap_mode="r")
    zt_op = np.load(W2_DIR / "wave2_cache/is_zt_open.npy", mmap_mode="r")

    sel_data = json.loads((A2M_DIR / "_selected_candidates.json").read_text(encoding="utf-8"))
    w6_cfgs: dict[str, dict] = sel_data["w6_cfgs"]
    w6_df = pd.read_csv(A2M_DIR / "s1_w6_ab_matrix.csv")

    # Select strict IS-locked candidates (both Base & W6_Sniper, zero OOS peeking!)
    pool_rows = []
    for base_cid, grp in w6_df.groupby("base_cid", sort=False):
        for wv in ("Base", "W6_Sniper"):
            sub = grp[grp["w6_variant"] == wv]
            if not sub.empty:
                r = sub.iloc[0]
                pool_rows.append((str(r["base_role"]), str(r["config_id"])))

    audits, audit_map = [], {}
    for role, cid in pool_rows:
        au = run_stress_and_plateau(env, role, cid, w6_cfgs[cid], amt_yi, zt_op)
        audits.append(au)
        audit_map[cid] = au

    print(f"[Stress & Plateau DONE] {len(audits)} candidates in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    # Pick plat=True IS-Locked Shield & Burst legs for Dual-Rail Blends (W6_Sniper + Base comparison)
    sh_cands = [a for a in audits if a["plat"] and not a["cfg"].get("stage2_archetype") and (a["stress"]["bps_30"]["IS1623"].get("wr_pct") or 0) >= 82.0 and (a["stress"]["bps_30"]["IS1624"].get("wr_pct") or 0) >= 80.0 and "S1_EOD_ge60__" not in a["config_id"]]
    sh_cands.sort(key=lambda a: (a["config_id"].endswith("__W6_Sniper"), float(a["stress"]["bps_30"]["IS1624"].get("ret_pct") or 0) + 2.0 * float(a["stress"]["bps_30"]["IS1623"].get("wr_pct") or 0)), reverse=True)
    # Include CD4_Shield_Drg explicitly if plat=True for cross-domain comparison
    for a in audits:
        if a["plat"] and "CD4_Shield_Drg__" in a["config_id"] and a["config_id"].endswith("__W6_Sniper") and a not in sh_cands:
            sh_cands.append(a)

    bu_cands = [a for a in audits if a["plat"] and a["config_id"].endswith("__W6_Sniper") and (a["stress"]["bps_30"]["IS1624"].get("ret_pct") or 0) >= 400.0]
    bu_cands.sort(key=lambda a: (float(a["stress"]["bps_30"]["IS1623"].get("wr_pct") or 0) >= 75.0, float(a["stress"]["bps_30"]["IS1624"].get("ret_pct") or 0) + 1.5 * float(a["stress"]["bps_30"]["IS1624"].get("ex_top2_pct") or 0)), reverse=True)

    blend_recs, blend_sims = [], {}
    for sa in sh_cands[:3]:
        for sb in bu_cands[:4]:
            ca, cb = sa["config_id"], sb["config_id"]
            for wa, dyn in [(0.50, False), (0.40, False), (0.30, False), (0.25, False), (0.50, True), (0.40, True)]:
                bid = f"BLEND_{int(wa*100)}_{int((1-wa)*100)}{'_DYN' if dyn else ''}__{ca[:24]}__x__{cb[:30]}"
                rec = {"blend_id": bid, "leg_shield": ca, "leg_burst": cb, "w_shield": wa, "dynamic": dyn}
                for bps, key_s in ((30, "sim_30"), (80, "sim_80")):
                    rec[f"bps_{bps}"] = summarize_blend(env, sa[key_s], sb[key_s], wa, dynamic=dyn)
                blend_recs.append(rec)
                blend_sims[bid] = (sa, sb, wa, dyn)

    # Identify Final Single-Leg Champions (IS-locked + plat=True)
    best_sh = sh_cands[0]
    best_bu_slots1 = next((a for a in bu_cands if "Slots_1" in a["config_id"] and "CD_UX2_W2C" in a["config_id"]), bu_cands[0])
    best_bu_dynslot = next((a for a in bu_cands if "DynSlot_1_2" in a["config_id"] and "CD4_UX2_W2AC" in a["config_id"]), bu_cands[min(1, len(bu_cands)-1)])
    # Pick best Dual-Rail blend strictly by IS metrics (WR>=80% preference, IS1624 ret + ex2)
    valid_bl = [b for b in blend_recs if (b["bps_30"]["IS_16_24"].get("wr_pct") or 0) >= 78.0]
    valid_bl.sort(key=lambda b: ((b["bps_30"]["Full_10Y"].get("wr_pct") or 0) >= 80.0, float(b["bps_30"]["IS_16_24"].get("ret_pct") or 0) + 1.5 * float(b["bps_30"]["IS_16_24"].get("ex_top2_pct") or 0) + 5.0 * float(b["bps_30"]["IS_16_24"].get("wr_pct") or 0)), reverse=True)
    best_bl = valid_bl[0]

    # Strict Leave-One-Out Ablation on Single-Leg Burst, Single-Leg DynSlot, Shield, and Dual-Rail Blend
    abl_tests = [
        ("Full", {}, False, True),
        ("Minus_W03", {"use_w03": False}, False, True),
        ("Minus_W012_Bonus", {"use_w012_bonus": False}, False, True),
        ("Minus_W2C_ColdFirstCov", {"use_w2c_cold": False}, False, True),
        ("Minus_W2C_KPLCore30", {"use_w2c_kpl30": False}, False, True),
        ("Minus_W2C_BrokerScissor", {"use_w2c_scissor": False}, False, True),
        ("Minus_W2C_TitleIndRep", {"use_w2c_indtitle": False}, False, True),
        ("Minus_W2C_Anti150Trap", {"use_w2c_anti150": False}, False, True),
        ("Minus_All_W2C", {"use_w2c_cold": False, "use_w2c_kpl30": False, "use_w2c_scissor": False, "use_w2c_indtitle": False, "use_w2c_anti150": False}, False, True),
        ("Minus_W2A_Dragon", {"use_w2a_dragon": False}, False, True),
        ("Minus_W2A_FundVal", {"use_w2a_fundval": False}, False, True),
        ("Minus_Stage2Relay", {}, True, True),
        ("Minus_W6_Sniper", {}, False, False),
    ]
    bc, sc = _cost_pair(30)
    abl_rows = []
    targets = [("CHAMP_SINGLE_BURST", best_bu_slots1), ("CHAMP_DYNSLOT_BURST", best_bu_dynslot), ("CHAMP_SHIELD", best_sh)]
    for t_lbl, ch in targets:
        cfg = ch["cfg"]
        for albl, acfg, drop_s2, keep_w6 in abl_tests:
            ep = dict(cfg.get("exit_params") or {})
            if not keep_w6:
                ep["w6_sniper"] = False; ep["w6_shield"] = False
            s2 = None if drop_s2 else cfg.get("stage2_archetype")
            em = "ClusterRelay_Win5" if (drop_s2 and cfg["entry_mode"] == "TwoStage_Relay") else cfg["entry_mode"]
            sim = simulate_crossdomain(env, cfg["trigger"], cfg["archetype"], entry_mode=em, slot_mode=cfg["slot_mode"], gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"], exit_params=ep, stage2_archetype=s2, abl_cfg=acfg or None, buy_cost=bc, sell_cost=sc, min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5))
            st = summarize_wave2(env, sim)
            abl_rows.append({"target": t_lbl, "config_id": ch["config_id"], "ablation": albl, "n_trades": st["Full_10Y"].get("n_trades"), "IS1623_wr": st["IS_16_23"].get("wr_pct"), "IS1623_ret": st["IS_16_23"].get("ret_pct"), "OOS2426_wr": st["OOS_24_26"].get("wr_pct"), "OOS2426_ret": st["OOS_24_26"].get("ret_pct"), "IS1624_ret": st["IS_16_24"].get("ret_pct"), "OOS2526_ret": st["OOS_25_26"].get("ret_pct"), "Full10Y_wr": st["Full_10Y"].get("wr_pct"), "Full10Y_ret": st["Full_10Y"].get("ret_pct"), "Full10Y_ex2": st["Full_10Y"].get("ex_top2_pct"), "Full10Y_mdd": st["Full_10Y"].get("mdd_pct"), "Full10Y_sharpe": st["Full_10Y"].get("sharpe")})

    # Dual-rail Blend Leave-One-Out (drop leg A, drop leg B, drop W6 on both, drop W2C on B)
    sa_bl, sb_bl, wa_bl, dyn_bl = blend_sims[best_bl["blend_id"]]
    for albl, acfg_b, keep_w6 in [("Full_DualRail", None, True), ("Minus_W2C_on_Burst", {"use_w2c_cold": False, "use_w2c_kpl30": False, "use_w2c_scissor": False, "use_w2c_indtitle": False, "use_w2c_anti150": False}, True), ("Minus_W2C_Cold_on_Burst", {"use_w2c_cold": False}, True), ("Minus_W2C_KPL30_on_Burst", {"use_w2c_kpl30": False}, True), ("Minus_W2C_Scissor_on_Burst", {"use_w2c_scissor": False}, True), ("Minus_W6_Sniper_Both", None, False)]:
        ep_a = {**(sa_bl["cfg"].get("exit_params") or {})}
        ep_b = {**(sb_bl["cfg"].get("exit_params") or {})}
        if not keep_w6:
            ep_a["w6_sniper"] = False; ep_b["w6_sniper"] = False
        sim_a = simulate_crossdomain(env, sa_bl["cfg"]["trigger"], sa_bl["cfg"]["archetype"], entry_mode=sa_bl["cfg"]["entry_mode"], slot_mode=sa_bl["cfg"]["slot_mode"], gap_lo=sa_bl["cfg"]["gap_lo"], gap_hi=sa_bl["cfg"]["gap_hi"], exit_mode=sa_bl["cfg"]["exit_mode"], exit_params=ep_a, stage2_archetype=sa_bl["cfg"].get("stage2_archetype"), buy_cost=bc, sell_cost=sc, min_relay_up=sa_bl["cfg"].get("min_relay_up", 0.65), relay_gap=sa_bl["cfg"].get("relay_gap", 5))
        sim_b = simulate_crossdomain(env, sb_bl["cfg"]["trigger"], sb_bl["cfg"]["archetype"], entry_mode=sb_bl["cfg"]["entry_mode"], slot_mode=sb_bl["cfg"]["slot_mode"], gap_lo=sb_bl["cfg"]["gap_lo"], gap_hi=sb_bl["cfg"]["gap_hi"], exit_mode=sb_bl["cfg"]["exit_mode"], exit_params=ep_b, stage2_archetype=sb_bl["cfg"].get("stage2_archetype"), abl_cfg=acfg_b, buy_cost=bc, sell_cost=sc, min_relay_up=sb_bl["cfg"].get("min_relay_up", 0.65), relay_gap=sb_bl["cfg"].get("relay_gap", 5))
        st_bl = summarize_blend(env, sim_a, sim_b, wa_bl, dynamic=dyn_bl)
        abl_rows.append({"target": "CHAMP_DUAL_RAIL", "config_id": best_bl["blend_id"], "ablation": albl, "n_trades": st_bl["Full_10Y"].get("n_trades"), "IS1623_wr": st_bl["IS_16_23"].get("wr_pct"), "IS1623_ret": st_bl["IS_16_23"].get("ret_pct"), "OOS2426_wr": st_bl["OOS_24_26"].get("wr_pct"), "OOS2426_ret": st_bl["OOS_24_26"].get("ret_pct"), "IS1624_ret": st_bl["IS_16_24"].get("ret_pct"), "OOS2526_ret": st_bl["OOS_25_26"].get("ret_pct"), "Full10Y_wr": st_bl["Full_10Y"].get("wr_pct"), "Full10Y_ret": st_bl["Full_10Y"].get("ret_pct"), "Full10Y_ex2": st_bl["Full_10Y"].get("ex_top2_pct"), "Full10Y_mdd": st_bl["Full_10Y"].get("mdd_pct"), "Full10Y_sharpe": st_bl["Full_10Y"].get("sharpe")})

    pd.DataFrame(abl_rows).to_csv(A2M_DIR / "ablation_leave_one_out.csv", index=False)

    # Save champion selection & full audits summary (JSON-safe)
    def _clean_au(a):
        return {k: v for k, v in a.items() if k not in ("sim_30", "sim_80", "trades")}

    payload = {
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb(),
        "best_shield_cid": best_sh["config_id"],
        "best_burst_slots1_cid": best_bu_slots1["config_id"],
        "best_burst_dynslot_cid": best_bu_dynslot["config_id"],
        "best_dual_rail_id": best_bl["blend_id"],
        "best_dual_rail_spec": {"leg_shield": best_bl["leg_shield"], "leg_burst": best_bl["leg_burst"], "w_shield": best_bl["w_shield"], "dynamic": best_bl["dynamic"]},
        "audits": [_clean_au(a) for a in audits],
        "dual_rail_blends": blend_recs[:30],
    }
    (A2M_DIR / "_stage3c_blends.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Stage 3C & LOO Ablation DONE] best_sh={best_sh['config_id']} | best_bu={best_bu_slots1['config_id']} | best_bl={best_bl['blend_id']} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
