#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_gate3_gate4.py — Independent Audit of Death Gate 3 (12 Monthly 2025 Anchors)
and Death Gate 4 (all4 Full-Stack Perturbation + 1-by-1 + 3x3 Exit Threshold Grid).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

CRITIC_DIR = Path(__file__).resolve().parent
if str(CRITIC_DIR) not in sys.path:
    sys.path.insert(0, str(CRITIC_DIR))

import _critic_common as cc  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402


def first_trading_days_2025(dates: np.ndarray) -> list[str]:
    out = []
    for m in range(1, 13):
        prefix = f"2025-{m:02d}-"
        cand = [str(d) for d in dates if str(d).startswith(prefix)]
        assert cand, f"No trading day for {prefix}"
        out.append(cand[0])
    return out


def eval_config_metrics(
    hub: dict[str, Any],
    siphon: dict[str, Any],
    qq: dict[str, dict[int, list[dict[str, Any]]]],
    tags: dict[tuple[int, int], bool],
    slim_ctx: dict[str, Any],
    thrs: dict[str, float],
    use_harv: bool,
    age_min: int = 4,
    pk_thr: float = 0.15,
    dd_thr: float = 0.06,
) -> dict[str, Any]:
    r_full = cc.run_param_harv_sim(hub, siphon, qq, tags, slim_ctx, cc.IS_LO, cc.VLT_HI, 30.0, thrs, use_harv, age_min, pk_thr, dd_thr)
    mf = w3e.slice_7metrics(r_full, cc.IS_LO, cc.VLT_HI)
    mi = w3e.slice_7metrics(r_full, cc.IS_LO, cc.IS_HI)
    mv = w3e.slice_7metrics(r_full, cc.VAL_LO, cc.VAL_HI, exclude_924=True)
    mvlt = w3e.slice_7metrics(r_full, cc.VLT_LO, cc.VLT_HI)
    return {
        "full": mf["mult"], "ex3": mf["ex3_mult"], "mdd": mf["mdd_pct"], "calmar": mf["calmar"], "n": mf["n"],
        "is": mi["mult"], "val_ex924": mv["mult"], "vault_cont": mvlt["mult"],
    }


def main() -> None:
    t0 = time.time()
    hub, siphon, dfs, tags, slim_ctx = cc.load_critic_env("full")

    # Precompute nominal scores & queues
    sc_p1 = cc.compute_scores(dfs, use_s3_ps4=False, use_s4_dm=False, wm_new=1.0, wm_2b=1.0)
    sc_c2 = cc.compute_scores(dfs, use_s3_ps4=True, use_s4_dm=True, wm_new=1.0, wm_2b=1.0)
    q_p1 = cc.build_queues(dfs, hub, sc_p1)
    q_c2 = cc.build_queues(dfs, hub, sc_c2)

    # --- DEATH GATE 3: ALL 12 MONTHLY 2025 RESET ANCHORS + 07/01 TRADE DIFF ---
    anchors_12 = first_trading_days_2025(hub["dates"])
    monthly_12 = []
    for ad in anchors_12:
        row: dict[str, Any] = {"anchor_date": ad}
        res_map = {}
        for nm, qq_u, uh in [("P1", q_p1, False), ("C2", q_c2, False), ("P1_HarvOnly", q_p1, True), ("C2d", q_c2, True)]:
            ra = cc.run_param_harv_sim(hub, siphon, qq_u, tags, slim_ctx, ad, cc.VLT_HI, 30.0, cc.THRS0, uh, log_triggers=True)
            ma = w3e.slice_7metrics(ra, ad, cc.VLT_HI)
            row[nm] = {
                "mult": ma["mult"], "mdd": ma["mdd_pct"], "calmar": ma["calmar"],
                "ex3": ma["ex3_mult"], "n": ma["n"],
                "csi_ex": cc.calc_csi300_excess(ra, ad, cc.VLT_HI),
                "n_harv_trig": len(ra["trigger_logs"]),
                "harv_trig_codes": [f"{x['entry_date']}:{x['code']}{x['name']}" for x in ra["trigger_logs"]],
            }
            res_map[nm] = ra
        # Compare vs P1
        for nm in ("C2", "P1_HarvOnly", "C2d"):
            diff_m = row[nm]["mult"] - row["P1"]["mult"]
            row[f"{nm}_vs_P1_status"] = "WIN" if diff_m > 1e-4 else ("LOSS" if diff_m < -1e-4 else "TIE")
            row[f"{nm}_vs_P1_mdd_ok"] = bool(row[nm]["mdd"] >= row["P1"]["mdd"] - 0.01)
        monthly_12.append(row)

    monthly_wtl = {}
    for nm in ("C2", "P1_HarvOnly", "C2d"):
        monthly_wtl[nm] = {
            "win": sum(1 for r in monthly_12 if r[f"{nm}_vs_P1_status"] == "WIN"),
            "tie": sum(1 for r in monthly_12 if r[f"{nm}_vs_P1_status"] == "TIE"),
            "loss": sum(1 for r in monthly_12 if r[f"{nm}_vs_P1_status"] == "LOSS"),
            "mdd_ok": sum(1 for r in monthly_12 if r[f"{nm}_vs_P1_mdd_ok"]),
        }

    # Check 07/01 anchor trade diff (P1 vs C2 vs C2d) to confirm why 13.16 -> 13.95
    r07_p1 = cc.run_param_harv_sim(hub, siphon, q_p1, tags, slim_ctx, "2025-07-01", cc.VLT_HI, 30.0, cc.THRS0, False)
    r07_c2 = cc.run_param_harv_sim(hub, siphon, q_c2, tags, slim_ctx, "2025-07-01", cc.VLT_HI, 30.0, cc.THRS0, False)
    r07_c2d = cc.run_param_harv_sim(hub, siphon, q_c2, tags, slim_ctx, "2025-07-01", cc.VLT_HI, 30.0, cc.THRS0, True, log_triggers=True)
    tr07_p1 = set(zip(r07_p1["trades"]["entry_date"], r07_p1["trades"]["code"], r07_p1["trades"]["ret_pct"]))
    tr07_c2d = set(zip(r07_c2d["trades"]["entry_date"], r07_c2d["trades"]["code"], r07_c2d["trades"]["ret_pct"]))
    diff_0701 = {
        "P1_mult": w3e.slice_7metrics(r07_p1, "2025-07-01", cc.VLT_HI)["mult"],
        "C2_mult": w3e.slice_7metrics(r07_c2, "2025-07-01", cc.VLT_HI)["mult"],
        "C2d_mult": w3e.slice_7metrics(r07_c2d, "2025-07-01", cc.VLT_HI)["mult"],
        "C2d_harv_triggers": r07_c2d["trigger_logs"],
        "only_in_P1": sorted(list(tr07_p1 - tr07_c2d)),
        "only_in_C2d": sorted(list(tr07_c2d - tr07_p1)),
    }

    # --- DEATH GATE 4A: WAVE 5 STYLE ALL4 FULL GRID (P1 / C2 / P1_HarvOnly / C2d) ---
    all4_w5_style = {}
    for nm, use_s3, use_s4, uh, wms in [
        ("P1", False, False, False, (1.0,)),
        ("P1_HarvOnly", False, False, True, (1.0,)),
        ("C2", True, True, False, (0.8, 1.0, 1.2)),
        ("C2d", True, True, True, (0.8, 1.0, 1.2)),
    ]:
        cells = []
        for wm in wms:
            sc_u = cc.compute_scores(dfs, use_s3_ps4=use_s3, use_s4_dm=use_s4, wm_new=wm, wm_2b=1.0)
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                th_g = {k: v + off for k, v in cc.THRS0.items()}
                qg = cc.build_queues(dfs, hub, sc_u, th_g)
                ev = eval_config_metrics(hub, siphon, qg, tags, slim_ctx, th_g, uh)
                rv = cc.run_param_harv_sim(hub, siphon, qg, tags, slim_ctx, "2025-07-01", cc.VLT_HI, 30.0, th_g, uh)
                ev["vlt_0701"] = w3e.slice_7metrics(rv, "2025-07-01", cc.VLT_HI)["mult"]
                ev["wm_new"] = wm
                ev["off"] = off
                cells.append(ev)
        all4_w5_style[nm] = {
            "n_cells": len(cells),
            "med": round(float(np.median([c["full"] for c in cells])), 4),
            "min": round(min(c["full"] for c in cells), 4),
            "max": round(max(c["full"] for c in cells), 4),
            "worst_mdd": round(min(c["mdd"] for c in cells), 2),
            "is_min": round(min(c["is"] for c in cells), 4),
            "val_min": round(min(c["val_ex924"] for c in cells), 4),
            "vlt0701_min": round(min(c["vlt_0701"] for c in cells), 4),
            "cells": cells,
        }

    # --- DEATH GATE 4B: TRUE FULL-STACK ALL4 (PERTURB S2_2B & S4_2B WEIGHTS TOO!) ---
    all4_fullstack = {}
    for nm, use_s3, use_s4, uh in [("P1", False, False, False), ("P1_HarvOnly", False, False, True), ("C2", True, True, False), ("C2d", True, True, True)]:
        cells = []
        for wm in (0.8, 1.0, 1.2):
            sc_u = cc.compute_scores(dfs, use_s3_ps4=use_s3, use_s4_dm=use_s4, wm_new=wm, wm_2b=wm)
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                th_g = {k: v + off for k, v in cc.THRS0.items()}
                qg = cc.build_queues(dfs, hub, sc_u, th_g)
                ev = eval_config_metrics(hub, siphon, qg, tags, slim_ctx, th_g, uh)
                rv = cc.run_param_harv_sim(hub, siphon, qg, tags, slim_ctx, "2025-07-01", cc.VLT_HI, 30.0, th_g, uh)
                ev["vlt_0701"] = w3e.slice_7metrics(rv, "2025-07-01", cc.VLT_HI)["mult"]
                ev["wm_all"] = wm
                ev["off"] = off
                cells.append(ev)
        all4_fullstack[nm] = {
            "n_cells": len(cells),
            "med": round(float(np.median([c["full"] for c in cells])), 4),
            "min": round(min(c["full"] for c in cells), 4),
            "max": round(max(c["full"] for c in cells), 4),
            "worst_mdd": round(min(c["mdd"] for c in cells), 2),
            "is_min": round(min(c["is"] for c in cells), 4),
            "val_min": round(min(c["val_ex924"] for c in cells), 4),
            "vlt0701_min": round(min(c["vlt_0701"] for c in cells), 4),
            "cells": cells,
        }

    # --- DEATH GATE 4C: ONE-BY-ONE STRATEGY ±2 THRESHOLD PERTURBATION ---
    one_by_one = {}
    for nm, sc_u, uh in [("P1", sc_p1, False), ("C2", sc_c2, False), ("C2d", sc_c2, True)]:
        one_by_one[nm] = {}
        for fam in ("S1", "S2", "S3", "S4"):
            sub_cells = []
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                th_g = {**cc.THRS0, fam: cc.THRS0[fam] + off}
                qg = cc.build_queues(dfs, hub, sc_u, th_g)
                ev = eval_config_metrics(hub, siphon, qg, tags, slim_ctx, th_g, uh)
                ev["off"] = off
                sub_cells.append(ev)
            one_by_one[nm][fam] = {
                "min": round(min(c["full"] for c in sub_cells), 4),
                "med": round(float(np.median([c["full"] for c in sub_cells])), 4),
                "max": round(max(c["full"] for c in sub_cells), 4),
                "worst_mdd": round(min(c["mdd"] for c in sub_cells), 2),
                "cells": {str(c["off"]): c["full"] for c in sub_cells},
            }

    # --- DEATH GATE 4D: 3x3 EXIT THRESHOLD GRID (PEAK 12/15/18% x DD 5/6/8%) + AGE 3/4/5 ---
    exit_grid_3x3 = []
    for pk_t in (0.12, 0.15, 0.18):
        for dd_t in (0.05, 0.06, 0.08):
            ev = eval_config_metrics(hub, siphon, q_c2, tags, slim_ctx, cc.THRS0, True, age_min=4, pk_thr=pk_t, dd_thr=dd_t)
            r07 = cc.run_param_harv_sim(hub, siphon, q_c2, tags, slim_ctx, "2025-07-01", cc.VLT_HI, 30.0, cc.THRS0, True, 4, pk_t, dd_t)
            r715 = cc.run_param_harv_sim(hub, siphon, q_c2, tags, slim_ctx, "2025-07-15", cc.VLT_HI, 30.0, cc.THRS0, True, 4, pk_t, dd_t)
            m07 = w3e.slice_7metrics(r07, "2025-07-01", cc.VLT_HI)
            m715 = w3e.slice_7metrics(r715, "2025-07-15", cc.VLT_HI)
            # Also check 5-cell off sensitivity at wm=1.0 and 15-cell full-stack min for this exit threshold
            w5_min = 1e9
            for wm in (0.8, 1.0, 1.2):
                sc_u = cc.compute_scores(dfs, use_s3_ps4=True, use_s4_dm=True, wm_new=wm, wm_2b=1.0)
                for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                    th_g = {k: v + off for k, v in cc.THRS0.items()}
                    qg = cc.build_queues(dfs, hub, sc_u, th_g)
                    rg = cc.run_param_harv_sim(hub, siphon, qg, tags, slim_ctx, cc.IS_LO, cc.VLT_HI, 30.0, th_g, True, 4, pk_t, dd_t)
                    w5_min = min(w5_min, w3e.slice_7metrics(rg, cc.IS_LO, cc.VLT_HI)["mult"])
            exit_grid_3x3.append({
                "pk_thr": pk_t, "dd_thr": dd_t, **ev,
                "vlt_0701": m07["mult"], "anc_0715": m715["mult"], "anc_0715_mdd": m715["mdd_pct"],
                "all4_w5_min15": round(float(w5_min), 4),
            })

    age_grid = []
    for ag in (3, 4, 5):
        ev = eval_config_metrics(hub, siphon, q_c2, tags, slim_ctx, cc.THRS0, True, age_min=ag, pk_thr=0.15, dd_thr=0.06)
        r715 = cc.run_param_harv_sim(hub, siphon, q_c2, tags, slim_ctx, "2025-07-15", cc.VLT_HI, 30.0, cc.THRS0, True, ag, 0.15, 0.06)
        m715 = w3e.slice_7metrics(r715, "2025-07-15", cc.VLT_HI)
        age_grid.append({"age_min": ag, **ev, "anc_0715": m715["mult"], "anc_0715_mdd": m715["mdd_pct"]})

    payload = {
        "gate3_12_monthly_anchors": monthly_12,
        "gate3_12_monthly_wtl": monthly_wtl,
        "gate3_0701_trade_diff": diff_0701,
        "gate4_all4_w5_style": all4_w5_style,
        "gate4_all4_fullstack_2b_perturbed": all4_fullstack,
        "gate4_one_by_one": one_by_one,
        "gate4_exit_3x3_grid": exit_grid_3x3,
        "gate4_age_grid": age_grid,
        "rss_mb": cc.rss_mb(),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (cc.CRITIC_DIR / "_tmp_g3_g4.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Gate 3 & 4 Complete] elapsed={time.time()-t0:.1f}s | 12m C2d vs P1 W/T/L={monthly_wtl['C2d']} | w5_all4_min={all4_w5_style['C2d']['min']} | fullstack_all4_min={all4_fullstack['C2d']['min']} | RSS={cc.rss_mb()} MB")
    assert cc.rss_mb() <= 1800.0


if __name__ == "__main__":
    main()
