#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_trunc_and_export.py: Stage 4 Physical 2024-12-31 Sim Truncation Proof, 2016-2026 CSI300 Annuals & Trade Export."""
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
    build_blend_sim, compute_ex_topk, impact_bps, rss_mb, simulate_crossdomain, summarize_wave2,
)


def build_trunc_w567a(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    meta_full = json.loads((W567A_DIR / "_cache/_meta.json").read_text(encoding="utf-8"))
    dates_tr = [d for d in meta_full["dates_ev"] if d <= "2024-12-31"]
    t_cut = len(dates_tr)
    meta_tr = {**meta_full, "cutoff_date": "2024-12-31", "T_ev": t_cut, "dates_ev": dates_tr}
    (dst / "_meta.json").write_text(json.dumps(meta_tr, ensure_ascii=False), encoding="utf-8")
    for p in sorted((W567A_DIR / "_cache").glob("*.npy")):
        if p.name == "last_trade_idx.npy":
            continue
        arr = np.load(p, mmap_mode="r")
        np.save(dst / p.name, np.array(arr[:t_cut] if (arr.ndim == 2 and arr.shape[0] == meta_full["T_ev"]) else arr, copy=True))
    c_tr = np.load(dst / "adj_c_ff.npy", mmap_mode="r")
    last_tr = np.full(meta_tr["N"], -1, dtype=np.int32)
    for j in range(meta_tr["N"]):
        fin = np.flatnonzero(np.isfinite(c_tr[:, j]) & (c_tr[:, j] > 0))
        if len(fin) > 0:
            last_tr[j] = int(fin[-1])
    np.save(dst / "last_trade_idx.npy", last_tr)


def main() -> None:
    t0 = time.time()
    st3 = json.loads((A2M_DIR / "_stage3c_blends.json").read_text(encoding="utf-8"))
    au_by_id = {a["config_id"]: a for a in st3["audits"]}

    final_single_cids = [
        ("CHAMP_SHIELD", st3["best_shield_cid"]),
        ("CHAMP_BURST_SLOTS1", st3["best_burst_slots1_cid"]),
        ("CHAMP_BURST_DYNSLOT", st3["best_burst_dynslot_cid"]),
    ]
    bl_spec = st3["best_dual_rail_spec"]
    for leg_role, lcid in [("BLEND_LEG_SHIELD", bl_spec["leg_shield"]), ("BLEND_LEG_BURST", bl_spec["leg_burst"])]:
        if lcid not in [x[1] for x in final_single_cids]:
            final_single_cids.append((leg_role, lcid))

    env = CrossDomainEnv(W567A_DIR / "_cache", W2_DIR / "wave2_cache", A2M_DIR / "_w6_cache")
    amt_yi = np.load(W2_DIR / "wave2_cache/amount_yi.npy", mmap_mode="r")
    bc, sc = _cost_pair(30)

    sims_full, annuals, trade_frames = {}, {}, []
    for role, cid in final_single_cids:
        cfg = au_by_id[cid]["cfg"]
        sim = simulate_crossdomain(env, cfg["trigger"], cfg["archetype"], entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"], gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"), stage2_archetype=cfg.get("stage2_archetype"), abl_cfg=cfg.get("abl_cfg"), buy_cost=bc, sell_cost=sc, min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5))
        sims_full[cid] = sim
        annuals[cid] = annual_csi300_table(env, sim)
        tr = sim["trades"].copy()
        tr.insert(0, "role", role); tr.insert(1, "config_id", cid)
        tr["sig_amt20_yi"] = [round(float(env.amt20_yi[int(r["signal_t"]), int(r["j"])]), 2) for _, r in tr.iterrows()]
        tr["t1_amt_yi"] = [round(float(amt_yi[int(r["entry_t"]), int(r["j"])]), 2) for _, r in tr.iterrows()]
        tr["imp_200w_bps"] = [round(impact_bps(200.0, a), 1) for a in tr["t1_amt_yi"]]
        trade_frames.append(tr)

    # Dual-Rail Blend trade ledger & 2016-2026 annuals
    sim_bl = build_blend_sim(env, sims_full[bl_spec["leg_shield"]], sims_full[bl_spec["leg_burst"]], bl_spec["w_shield"], bl_spec["dynamic"])
    annuals["CHAMP_DUAL_RAIL"] = annual_csi300_table(env, sim_bl)
    tr_bl = sim_bl["trades"].copy()
    tr_bl.insert(0, "role", "CHAMP_DUAL_RAIL"); tr_bl.insert(1, "config_id", st3["best_dual_rail_id"])
    tr_bl["sig_amt20_yi"] = [round(float(env.amt20_yi[int(r["signal_t"]), int(r["j"])]), 2) for _, r in tr_bl.iterrows()]
    tr_bl["t1_amt_yi"] = [round(float(amt_yi[int(r["entry_t"]), int(r["j"])]), 2) for _, r in tr_bl.iterrows()]
    tr_bl["imp_200w_bps"] = [round(impact_bps(200.0, a), 1) for a in tr_bl["t1_amt_yi"]]
    trade_frames.append(tr_bl)

    pd.concat(trade_frames, ignore_index=True).to_csv(A2M_DIR / "s1_crossdomain_champion_trades.csv", index=False)

    # Physical 2024-12-31 Truncated Caches + Full-Simulation Zero-Diff Proof
    tr_w567 = A2M_DIR / "_tmp_w567a_tr24"
    tr_w2 = A2M_DIR / "_tmp_w2_tr24"
    tr_w6 = A2M_DIR / "_tmp_w6_tr24"
    for td in (tr_w567, tr_w2, tr_w6):
        if td.exists():
            shutil.rmtree(td)
    build_trunc_w567a(tr_w567)
    subprocess.run([sys.executable, str(W2_DIR / "wave2_cache_builder.py"), "--build-only", "--out", str(tr_w2), "--cutoff", "2024-12-31"], check=True)
    subprocess.run([sys.executable, str(A2M_DIR / "build_w6_cache.py"), "--build-only", "--out", str(tr_w6), "--cutoff", "2024-12-31"], check=True)

    env_tr = CrossDomainEnv(tr_w567, tr_w2, tr_w6, cutoff_date="2024-12-31")
    T_tr = env_tr.T
    max_nav_diff, trade_mismatches, trunc_details = 0.0, 0, {}
    for _, cid in final_single_cids:
        cfg = au_by_id[cid]["cfg"]
        sim_f = sims_full[cid]
        sim_t = simulate_crossdomain(env_tr, cfg["trigger"], cfg["archetype"], entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"], gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"), stage2_archetype=cfg.get("stage2_archetype"), abl_cfg=cfg.get("abl_cfg"), buy_cost=bc, sell_cost=sc, min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5))
        nd = float(np.max(np.abs(sim_f["nav"][:T_tr] - sim_t["nav"])))
        tf = sim_f["trades"]; tt = sim_t["trades"]
        tf_c = tf[tf["exit_date"] <= "2024-12-31"] if not tf.empty else tf
        tt_c = tt[tt["reason"] != "EOD_OPEN"] if not tt.empty else tt
        mm = 0 if (len(tf_c) == len(tt_c) and (len(tf_c) == 0 or (np.array_equal(tf_c["ticker"].to_numpy(), tt_c["ticker"].to_numpy()) and float(np.max(np.abs(tf_c["ret"].to_numpy() - tt_c["ret"].to_numpy()))) <= 1e-12))) else 1
        max_nav_diff = max(max_nav_diff, nd); trade_mismatches += mm
        trunc_details[cid] = {"max_abs_nav_diff": nd, "closed_24": int(len(tf_c)), "mismatches": mm}

    shutil.rmtree(tr_w567, ignore_errors=True); shutil.rmtree(tr_w2, ignore_errors=True); shutil.rmtree(tr_w6, ignore_errors=True)
    assert max_nav_diff == 0.0 and trade_mismatches == 0, f"TRUNC FAIL: {trunc_details}"

    out = {"elapsed_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(), "sim_trunc_20241231_proof": {"trunc_date": "2024-12-31", "trunc_days": T_tr, "max_abs_nav_diff": max_nav_diff, "trade_mismatches": trade_mismatches, "status": "PASS", "details": trunc_details}, "annual_2016_2026": annuals}
    (A2M_DIR / "_stage4_trunc_annual.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[TRUNC 2024-12-31 PASS] max_abs_nav_diff={max_nav_diff} | trade_mismatches={trade_mismatches} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
