#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_crossdomain_grid.py: Stage 3A Cross-Domain Entry Grid + Strict IS-Lock + Stage 3B Wave 6 A/B Matrix."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cd_helpers import A2M_DIR, CrossDomainEnv, EXITS_BASE, W2_DIR, W567A_DIR, W6_VARIANTS, _cost_pair, flatten_row, rss_mb, simulate_crossdomain, summarize_wave2


def main() -> None:
    t0 = time.time()
    env = CrossDomainEnv(W567A_DIR / "_cache", W2_DIR / "wave2_cache", A2M_DIR / "_w6_cache")
    bc, sc = _cost_pair(30)
    rows: list[dict] = []
    seen: set[tuple] = set()
    cfg_map: dict[str, dict] = {}

    def run_cfg(stage: str, cid: str, cfg: dict) -> None:
        key = (
            cfg["trigger"], cfg["archetype"], cfg.get("stage2_archetype") or "",
            cfg["entry_mode"], cfg["slot_mode"], cfg["exit_mode"],
            json.dumps(cfg.get("exit_params", {}), sort_keys=True),
            cfg.get("min_relay_up", 0.65), cfg.get("relay_gap", 5),
        )
        if key in seen:
            return
        seen.add(key)
        sim = simulate_crossdomain(
            env, cfg["trigger"], cfg["archetype"], entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
            gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"], exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
            stage2_archetype=cfg.get("stage2_archetype"), buy_cost=bc, sell_cost=sc,
            min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
        )
        st = summarize_wave2(env, sim)
        rows.append(flatten_row(stage, cid, cfg, st, cost_bps=30))
        cfg_map[cid] = cfg

    triggers = ["S1_EOD_ge60_causal", "S1_EOD_ge60", "V3Pol_Combo", "F6_16", "F6_01", "Ladder_S1_F616", "Ladder_V3_F616", "Ladder_V3_F616_F720", "Ladder_S1_V3_F616", "Ladder_All4_Gold", "Ladder_All5_Burst"]
    archs_1 = ["D20_W03_Shield", "CD_D20_W2C_Shield", "CD4_Shield_Drg", "UA2_Strict20_W03", "CD_UA2_Strict20_W2C", "UA3_Relay_W03_T1", "CD_UA3_W2C_Steel", "CD4_UA3_W2AC_Steel", "UX2_Purified_Burst20", "CD_UX2_W2C_Burst20", "CD4_UX2_W2AC", "CD_TriPillar_Burst20"]
    entries_1 = [("T1_Only", "Slots_2", 0.65, 5), ("ClusterRelay_Win5", "Slots_1", 0.60, 4), ("ClusterRelay_Win5", "Slots_1", 0.65, 5), ("ClusterRelay_Win5", "DynSlot_1_2", 0.65, 5)]

    for tr in triggers:
        for arch in archs_1:
            for em, sm, mup, rg in entries_1:
                for ex_lbl, ex_m, ex_p in EXITS_BASE:
                    cid = f"G1_{tr}__{arch}__{em}_{sm}_u{int(mup*100)}g{rg}__{ex_lbl}"
                    run_cfg("S3A_SingleStage", cid, {"trigger": tr, "archetype": arch, "stage2_archetype": None, "entry_mode": em, "slot_mode": sm, "gap_lo": -0.025, "gap_hi": 0.055, "exit_mode": ex_m, "exit_params": ex_p, "min_relay_up": mup, "relay_gap": rg})

    tsr_pairs = [
        ("D20_W03_Shield", "UX2_Purified_Burst20"), ("D20_W03_Shield", "CD_UX2_W2C_Burst20"), ("D20_W03_Shield", "CD4_UX2_W2AC"),
        ("D20_W03_Shield", "UA3_Relay_W03_T1"), ("D20_W03_Shield", "CD_UA3_W2C_Steel"), ("D20_W03_Shield", "UA2_Strict20_W03"),
        ("D20_W03_Shield", "CD_UA2_Strict20_W2C"), ("CD4_Shield_Drg", "CD_UX2_W2C_Burst20"), ("CD4_Shield_Drg", "CD4_UX2_W2AC"), ("CD4_Shield_Drg", "CD_UA3_W2C_Steel"),
    ]
    for tr in ["V3Pol_Combo", "F6_16", "Ladder_S1_F616", "Ladder_V3_F616", "Ladder_All4_Gold", "Ladder_All5_Burst"]:
        for s1a, s2a in tsr_pairs:
            for em, sm in [("TwoStage_Relay", "Slots_1"), ("TwoStage_Relay", "DynSlot_1_2"), ("ClusterRelay_Win5", "Slots_1")]:
                for ex_lbl, ex_m, ex_p in EXITS_BASE[1:]:
                    cid = f"TSR_{tr}__{s1a}_to_{s2a}__{em}_{sm}__{ex_lbl}"
                    run_cfg("S3A_TwoStage", cid, {"trigger": tr, "archetype": s1a, "stage2_archetype": s2a, "entry_mode": em, "slot_mode": sm, "gap_lo": -0.025, "gap_hi": 0.055, "exit_mode": ex_m, "exit_params": ex_p, "min_relay_up": 0.65, "relay_gap": 5})

    df_g = pd.DataFrame(rows)
    df_g.to_csv(A2M_DIR / "s1_crossdomain_grid.csv", index=False)
    print(f"[Stage 3A Grid DONE] {len(df_g)} configs in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)

    # Strict Dual-Split IS-Locked Top Candidates (ZERO OOS PEEKING!)
    ca = df_g[(df_g["IS1623_n"] >= 6) & (df_g["IS1623_ex2"].fillna(0) > 0)].copy()
    a_sh = ca[(ca["IS1623_wr"] >= 82.0) & (ca["IS2123_wr"].fillna(100.0) >= 80.0)].copy()
    a_sh["_sc"] = a_sh["IS1623_ret"].fillna(0) + 1.5 * a_sh["IS2123_ret"].fillna(0) + 1.8 * a_sh["IS1623_ex2"].fillna(0) + 2.0 * a_sh["IS1623_wr"].fillna(0) + a_sh["IS1623_mdd"].fillna(-50)
    a_bu = ca[(ca["IS1623_wr"] >= 73.0) & (ca["IS2123_ret"].fillna(0) > 0) & (ca["archetype"].str.contains("UA|UX|CD") | ca["stage2_archetype"].str.contains("UA|UX|CD"))].copy()
    a_bu["_sc"] = 1.5 * a_bu["IS2123_ret"].fillna(0) + a_bu["IS1623_ret"].fillna(0) + 1.2 * a_bu["IS1623_ex2"].fillna(0) + 1.5 * a_bu["IS1623_wr"].fillna(0)
    cb = df_g[(df_g["IS1624_n"] >= 8) & (df_g["IS1624_ex2"].fillna(0) > 0)].copy()
    b_sh = cb[cb["IS1624_wr"] >= 80.0].copy()
    b_sh["_sc"] = b_sh["IS1624_ret"].fillna(0) + 1.5 * b_sh["IS1624_ex2"].fillna(0) + 2.0 * b_sh["IS1624_wr"].fillna(0) + b_sh["IS1624_mdd"].fillna(-50)
    b_bu = cb[(cb["IS1624_wr"] >= 72.0) & (cb["IS1624_ret"] >= 180.0)].copy()
    b_bu["_sc"] = b_bu["IS1624_ret"].fillna(0) + 1.3 * b_bu["IS1624_ex2"].fillna(0) + 2.5 * b_bu["IS1624_wr"].fillna(0)

    sel: list[tuple[str, str]] = []
    seen_fam: set[tuple] = set()
    for role, pool, lim in [("IS_A_SHIELD", a_sh.sort_values("_sc", ascending=False), 4), ("IS_A_BURST", a_bu.sort_values("_sc", ascending=False), 5), ("IS_B_SHIELD", b_sh.sort_values("_sc", ascending=False), 4), ("IS_B_BURST", b_bu.sort_values("_sc", ascending=False), 5)]:
        c = 0
        for _, r in pool.iterrows():
            cid = str(r["config_id"])
            fam = (str(r["trigger"]), str(r["archetype"]), str(r["stage2_archetype"]), str(r["entry_mode"]))
            if cid in [x[1] for x in sel] or fam in seen_fam:
                continue
            seen_fam.add(fam); sel.append((role, cid)); c += 1
            if c >= lim:
                break

    for role, cid in [
        ("ANCHOR_SH_CAUSAL", "G1_S1_EOD_ge60_causal__D20_W03_Shield__ClusterRelay_Win5_Slots_1_u60g4__AsymP12"),
        ("ANCHOR_SH_LAD", "G1_Ladder_S1_F616__D20_W03_Shield__ClusterRelay_Win5_Slots_1_u65g5__AsymP12"),
        ("ANCHOR_SH_CD4", "G1_Ladder_S1_F616__CD4_Shield_Drg__ClusterRelay_Win5_Slots_1_u65g5__AsymP12"),
        ("ANCHOR_TSR_UX2", "TSR_Ladder_S1_F616__D20_W03_Shield_to_UX2_Purified_Burst20__TwoStage_Relay_Slots_1__AsymP12"),
        ("ANCHOR_TSR_UX2_W2C", "TSR_Ladder_S1_F616__D20_W03_Shield_to_CD_UX2_W2C_Burst20__TwoStage_Relay_Slots_1__AsymP12"),
        ("ANCHOR_TSR_UX2_W2AC", "TSR_Ladder_S1_F616__D20_W03_Shield_to_CD4_UX2_W2AC__TwoStage_Relay_Slots_1__AsymP12"),
        ("ANCHOR_TSR_UA3_W2C", "TSR_Ladder_S1_F616__D20_W03_Shield_to_CD_UA3_W2C_Steel__TwoStage_Relay_Slots_1__AsymW18"),
    ]:
        if cid in cfg_map and cid not in [x[1] for x in sel]:
            sel.append((role, cid))

    # Stage 3B: Wave 6 Strict A/B Matrix on every IS-locked candidate & anchor
    w6_rows, w6_cfgs = [], {}
    for role, cid in sel:
        base_cfg = cfg_map[cid]
        for wlbl, wpar in W6_VARIANTS:
            ep = dict(base_cfg.get("exit_params") or {})
            ep.update(wpar)
            wcid = f"{cid}__{wlbl}"
            wcfg = {**base_cfg, "exit_params": ep}
            sim = simulate_crossdomain(env, wcfg["trigger"], wcfg["archetype"], entry_mode=wcfg["entry_mode"], slot_mode=wcfg["slot_mode"], gap_lo=wcfg["gap_lo"], gap_hi=wcfg["gap_hi"], exit_mode=wcfg["exit_mode"], exit_params=ep, stage2_archetype=wcfg.get("stage2_archetype"), buy_cost=bc, sell_cost=sc, min_relay_up=wcfg.get("min_relay_up", 0.65), relay_gap=wcfg.get("relay_gap", 5))
            st = summarize_wave2(env, sim)
            row = flatten_row("S3B_Wave6AB", wcid, wcfg, st, cost_bps=30)
            row["base_role"] = role; row["base_cid"] = cid; row["w6_variant"] = wlbl
            w6_rows.append(row); w6_cfgs[wcid] = wcfg

    pd.DataFrame(w6_rows).to_csv(A2M_DIR / "s1_w6_ab_matrix.csv", index=False)
    (A2M_DIR / "_selected_candidates.json").write_text(json.dumps({"selected": sel, "base_cfgs": {c: cfg_map[c] for _, c in sel}, "w6_cfgs": w6_cfgs}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Stage 3B W6 A/B DONE] {len(w6_rows)} A/B rows | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
