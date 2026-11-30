#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""finalize_pruned_champion.py: Finalizes LOO-pruned Champion, verifies plat, 2024-12-31 trunc=0.0 & exports final trades."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cd_helpers import (
    A2M_DIR, CrossDomainEnv, W2_DIR, W567A_DIR, _cost_pair, annual_csi300_table,
    build_blend_sim, impact_bps, rss_mb, run_stress_and_plateau, simulate_crossdomain, summarize_blend,
)
from run_trunc_and_export import build_trunc_w567a


def main() -> None:
    t0 = time.time()
    env = CrossDomainEnv(W567A_DIR / "_cache", W2_DIR / "wave2_cache", A2M_DIR / "_w6_cache")
    amt_yi = np.load(W2_DIR / "wave2_cache/amount_yi.npy", mmap_mode="r")
    zt_op = np.load(W2_DIR / "wave2_cache/is_zt_open.npy", mmap_mode="r")

    ep_w6 = {"chk_day": 10, "promo_ret": 0.12, "floor_ret": 0.08, "trail": 0.15, "max_hold": 50, "promo_ma": "MA20", "exit_ma": "MA20", "ma_conf": 2, "heat_tighten": False, "w6_sniper": True, "w6_shield": False, "w6_mode": "full"}
    pruned_abl = {"use_w2c_scissor": False, "use_w2c_anti150": False}

    cfgs = {
        "SHIELD_FINAL": {
            "trigger": "Ladder_S1_F616", "archetype": "D20_W03_Shield", "stage2_archetype": None,
            "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.055,
            "exit_mode": "AsymTail_D10_P12_F8_T15", "exit_params": ep_w6, "min_relay_up": 0.65, "relay_gap": 5, "abl_cfg": None,
        },
        "SHIELD_CAUSAL_BACKUP": {
            "trigger": "S1_EOD_ge60_causal", "archetype": "D20_W03_Shield", "stage2_archetype": None,
            "entry_mode": "ClusterRelay_Win5", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.055,
            "exit_mode": "AsymTail_D10_P12_F8_T15", "exit_params": ep_w6, "min_relay_up": 0.60, "relay_gap": 4, "abl_cfg": None,
        },
        "BURST_SLOTS1_FINAL": {
            "trigger": "Ladder_S1_F616", "archetype": "D20_W03_Shield", "stage2_archetype": "UX2_Purified_Burst20",
            "entry_mode": "TwoStage_Relay", "slot_mode": "Slots_1", "gap_lo": -0.025, "gap_hi": 0.055,
            "exit_mode": "AsymTail_D10_P12_F8_T15", "exit_params": ep_w6, "min_relay_up": 0.65, "relay_gap": 5, "abl_cfg": None,
        },
        "BURST_DYNSLOT_CD4_PRUNED": {
            "trigger": "Ladder_S1_F616", "archetype": "D20_W03_Shield", "stage2_archetype": "CD4_UX2_W2AC",
            "entry_mode": "TwoStage_Relay", "slot_mode": "DynSlot_1_2", "gap_lo": -0.025, "gap_hi": 0.055,
            "exit_mode": "AsymTail_D10_P12_F8_T15", "exit_params": ep_w6, "min_relay_up": 0.65, "relay_gap": 5, "abl_cfg": pruned_abl,
        },
    }

    audits, annuals, trade_frames = {}, {}, []
    for cid, cfg in cfgs.items():
        au = run_stress_and_plateau(env, cid, cid, cfg, amt_yi, zt_op)
        audits[cid] = au
        annuals[cid] = annual_csi300_table(env, au["sim_30"])
        trade_frames.append(au["trades"])

    # Dual-Rail Pruned Champion (25% Shield + 75% CD4_UX2_Pruned DynSlot)
    sa, sb = audits["SHIELD_FINAL"], audits["BURST_DYNSLOT_CD4_PRUNED"]
    bl_id = "DUAL_RAIL_25_75_CD4_PRUNED"
    sim_bl30 = build_blend_sim(env, sa["sim_30"], sb["sim_30"], 0.25, dynamic=False)
    bl_summary = {
        "blend_id": bl_id, "leg_shield": "SHIELD_FINAL", "leg_burst": "BURST_DYNSLOT_CD4_PRUNED", "w_shield": 0.25, "dynamic": False,
        "bps_30": summarize_blend(env, sa["sim_30"], sb["sim_30"], 0.25, dynamic=False),
        "bps_80": summarize_blend(env, sa["sim_80"], sb["sim_80"], 0.25, dynamic=False),
        "plat": bool(sa["plat"] and sb["plat"]),
    }
    annuals[bl_id] = annual_csi300_table(env, sim_bl30)
    tr_bl = sim_bl30["trades"].copy()
    tr_bl.insert(0, "role", bl_id); tr_bl.insert(1, "config_id", bl_id)
    tr_bl["sig_amt20_yi"] = [round(float(env.amt20_yi[int(r["signal_t"]), int(r["j"])]), 2) for _, r in tr_bl.iterrows()]
    tr_bl["t1_amt_yi"] = [round(float(amt_yi[int(r["entry_t"]), int(r["j"])]), 2) for _, r in tr_bl.iterrows()]
    tr_bl["imp_200w_bps"] = [round(impact_bps(200.0, a), 1) for a in tr_bl["t1_amt_yi"]]
    trade_frames.append(tr_bl)

    pd.concat(trade_frames, ignore_index=True).to_csv(A2M_DIR / "s1_crossdomain_champion_trades.csv", index=False)

    # Physical 2024-12-31 Truncation Zero-Diff Verification across ALL final champions
    tr_w567, tr_w2, tr_w6 = A2M_DIR / "_tmp_w567a_tr24", A2M_DIR / "_tmp_w2_tr24", A2M_DIR / "_tmp_w6_tr24"
    for td in (tr_w567, tr_w2, tr_w6):
        if td.exists():
            shutil.rmtree(td)
    build_trunc_w567a(tr_w567)
    subprocess.run([sys.executable, str(W2_DIR / "wave2_cache_builder.py"), "--build-only", "--out", str(tr_w2), "--cutoff", "2024-12-31"], check=True)
    subprocess.run([sys.executable, str(A2M_DIR / "build_w6_cache.py"), "--build-only", "--out", str(tr_w6), "--cutoff", "2024-12-31"], check=True)
    env_tr = CrossDomainEnv(tr_w567, tr_w2, tr_w6, cutoff_date="2024-12-31")
    T_tr = env_tr.T
    bc, sc = _cost_pair(30)
    max_nav_diff, trade_mismatches, trunc_det = 0.0, 0, {}
    for cid, cfg in cfgs.items():
        sim_f = audits[cid]["sim_30"]
        sim_t = simulate_crossdomain(env_tr, cfg["trigger"], cfg["archetype"], entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"], gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"], exit_params=cfg["exit_params"], stage2_archetype=cfg["stage2_archetype"], abl_cfg=cfg["abl_cfg"], buy_cost=bc, sell_cost=sc, min_relay_up=cfg["min_relay_up"], relay_gap=cfg["relay_gap"])
        nd = float(np.max(np.abs(sim_f["nav"][:T_tr] - sim_t["nav"])))
        tf = sim_f["trades"]; tt = sim_t["trades"]
        tf_c = tf[tf["exit_date"] <= "2024-12-31"] if not tf.empty else tf
        tt_c = tt[tt["reason"] != "EOD_OPEN"] if not tt.empty else tt
        mm = 0 if (len(tf_c) == len(tt_c) and (len(tf_c) == 0 or (np.array_equal(tf_c["ticker"].to_numpy(), tt_c["ticker"].to_numpy()) and float(np.max(np.abs(tf_c["ret"].to_numpy() - tt_c["ret"].to_numpy()))) <= 1e-12))) else 1
        max_nav_diff = max(max_nav_diff, nd); trade_mismatches += mm
        trunc_det[cid] = {"max_abs_nav_diff": nd, "closed_24": int(len(tf_c)), "mismatches": mm}
    shutil.rmtree(tr_w567, ignore_errors=True); shutil.rmtree(tr_w2, ignore_errors=True); shutil.rmtree(tr_w6, ignore_errors=True)
    assert max_nav_diff == 0.0 and trade_mismatches == 0

    clean_au = {k: {ak: av for ak, av in v.items() if ak not in ("sim_30", "sim_80", "trades")} for k, v in audits.items()}
    out = {"elapsed_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(), "audits": clean_au, "dual_rail": bl_summary, "annual_2016_2026": annuals, "sim_trunc_20241231_proof": {"trunc_date": "2024-12-31", "trunc_days": T_tr, "max_abs_nav_diff": max_nav_diff, "trade_mismatches": trade_mismatches, "status": "PASS", "details": trunc_det}}
    (A2M_DIR / "_final_champions_verified.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[FINAL PRUNED VERIFIED] CD4_PRUNED plat={audits['BURST_DYNSLOT_CD4_PRUNED']['plat']} | trunc_diff={max_nav_diff} | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
