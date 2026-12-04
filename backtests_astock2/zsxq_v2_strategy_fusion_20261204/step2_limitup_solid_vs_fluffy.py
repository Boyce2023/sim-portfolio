#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Task 2: Limit-Up & Streak Premium Evaluation — Solid Mainline vs Neutral vs Fluffy FakeHot."""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

import fusion_common as fc  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_theme_tier_mats(hub: dict[str, Any], th: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build (T, K) boolean Solid & Fluffy matrices for SW2 and SUB_THEME strictly <= cutoff."""
    T, d2i = hub["T"], hub["d2i"]
    K2, KS = len(hub["sw2_list"]), len(hub["sub_ids"])
    sw2_map = {s: i for i, s in enumerate(hub["sw2_list"])}
    sub_map = {s: i for i, s in enumerate(hub["sub_ids"])}

    def _layer_mats(layer: str, K: int, mp: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sub_df = th[th["theme_layer"] == layer]
        ti_m = sub_df["trade_date"].map(d2i).fillna(-1).to_numpy(np.int32)
        ki_m = sub_df["theme_id"].map(mp).fillna(-1).to_numpy(np.int32)
        ok = (ti_m >= 0) & (ki_m >= 0)

        def _fill(col: str, dv: float = 0.0) -> np.ndarray:
            arr = np.full((T, K), dv, dtype=np.float32)
            arr[ti_m[ok], ki_m[ok]] = sub_df[col].fillna(dv).to_numpy(np.float32)[ok]
            return arr

        q1 = _fill("Z_Q1_Resonance", 0.0) > 0.5
        q3 = _fill("Z_Q3_FakeNoise", 0.0) > 0.5
        q4 = _fill("Z_Q4_SpiralBreak", 0.0) > 0.5
        z60 = _fill("eod_all_z60", 0.0)
        ind = _fill("eod_indep_cnt", 0.0)
        phz = _fill("eod_price_hike_z60", 0.0)
        ocz = _fill("eod_order_cat_z60", 0.0)
        minz = _fill("eod_minutes_z60", 0.0)
        brkz = _fill("eod_broker_z60", 0.0)
        digr = _fill("eod_digit_ratio", 0.0)
        rep = _fill("eod_repeat_ratio", 1.0)
        t2m = _fill("t2_score_money", 0.0)
        amtc = _fill("t2_amt_share_2d_chg", 0.0)
        relsp = _fill("t2_rel_spread_2d", 0.0)

        has_sub_substance = (phz >= 0.8) | (ocz >= 0.8) | ((minz >= 0.8) & (brkz >= 0.5)) | (digr >= 0.78)
        money_ack = (t2m >= 45.0) & ((amtc > 0.0) | (relsp >= 0.12))
        solid = (q1 | ((z60 >= 0.8) & (ind >= 4) & has_sub_substance & money_ack)) & (~q3) & (~q4)
        fluffy = q3 | ((z60 >= 0.8) & ((rep >= 1.15) | (digr < 0.72)) & (t2m < 42.0) & (relsp <= 0.05))
        return solid, fluffy, t2m

    sw_sol, sw_flu, sw_t2 = _layer_mats("SW2", K2, sw2_map)
    sb_sol, sb_flu, sb_t2 = _layer_mats("SUB_THEME", KS, sub_map)
    return {
        "sw_solid": sw_sol, "sw_fluffy": sw_flu, "sw_t2": sw_t2,
        "sb_solid": sb_sol, "sb_fluffy": sb_flu, "sb_t2": sb_t2,
    }


def collect_limitup_events(hub: dict[str, Any], tmats: dict[str, np.ndarray], cutoff: str) -> pd.DataFrame:
    """Collect non-ST, non-yizi limit-up attempts (incl broken boards) and T+1 outcomes."""
    T, d2i = hub["T"], hub["d2i"]
    K2, KS = len(hub["sw2_list"]), len(hub["sub_ids"])
    t_start = d2i["2025-02-13"]
    bits = np.uint64(1) << np.arange(KS, dtype=np.uint64)

    con = sqlite3.connect(fc.DATA_DIR / "zt_micro_tape_5y_pit.db")
    zt_db = pd.read_sql(
        f"SELECT trade_date, substr(sec_code, 1, 6) AS code6, board_count, open_board_count "
        f"FROM zt_micro_tape WHERE trade_date >= '2025-02-13' AND trade_date <= '{cutoff}'",
        con,
    )
    con.close()
    zt_lookup = {
        (str(r.trade_date), str(r.code6)): (
            int(r.board_count) if pd.notna(r.board_count) else 1,
            int(r.open_board_count) if pd.notna(r.open_board_count) else 0,
        )
        for r in zt_db.itertuples(index=False)
    }

    rows = []
    for t in range(t_start, T - 1):
        dt_s = str(hub["cal"][t])
        m_hit = hub["hit_zt"][t] & (~hub["is_st"][t]) & (~hub["is_yz"][t]) & hub["ht"][t + 1]
        for j in np.flatnonzero(m_hit):
            sw_k = int(hub["stock_sw2"][t, j])
            has_sw = 0 <= sw_k < K2
            s_sol = bool(tmats["sw_solid"][t, sw_k]) if has_sw else False
            s_flu = bool(tmats["sw_fluffy"][t, sw_k]) if has_sw else False
            sm = int(hub["sub_mask"][t, j])
            if sm:
                mem = (np.uint64(sm) & bits) != 0
                bk = int(np.argmax(np.where(mem, tmats["sb_t2"][t], -1e9)))
                b_sol = bool(tmats["sb_solid"][t, bk])
                b_flu = bool(tmats["sb_fluffy"][t, bk])
            else:
                b_sol, b_flu = False, False

            if s_sol or b_sol:
                tier = "Solid_Mainline"
            elif s_flu or b_flu:
                tier = "Fluffy_FakeHot"
            else:
                tier = "Neutral"

            is20 = bool(hub["is_20"][j])
            prev_st = int(hub["streak"][t - 1, j]) if t > 0 else 0
            pool = "20cm_elastic" if is20 else ("10cm_1to2" if prev_st == 0 else "10cm_2plus")
            is_sealed = bool(hub["is_zt"][t, j])

            zt_px = float(hub["pac"][t, j]) * (1.20 if is20 else 1.10)
            op_next = float(hub["ao"][t + 1, j])
            cl_next = float(hub["ac"][t + 1, j]) if np.isfinite(hub["ac"][t + 1, j]) else float(hub["ac_ff"][t + 1, j])
            cl_t = float(hub["ac"][t, j])
            if not (np.isfinite(zt_px) and zt_px > 0 and np.isfinite(op_next) and op_next > 0
                    and np.isfinite(cl_next) and cl_next > 0 and np.isfinite(cl_t) and cl_t > 0):
                continue

            c6 = str(hub["codes"][j])
            db_hit = (dt_s, c6) in zt_lookup
            op_prem = op_next / cl_t - 1.0
            ret_vs_zt = cl_next / zt_px - 1.0 - fc.COST_BPS
            ret_vs_cls = cl_next / cl_t - 1.0 - fc.COST_BPS
            oc_next = cl_next / op_next - 1.0 - fc.COST_BPS
            promo = int(hub["is_zt"][t + 1, j])
            drop5_vs_cls = int((cl_next / cl_t - 1.0) <= -0.05)
            drop5_vs_zt = int((cl_next / zt_px - 1.0) <= -0.05)
            split = "IS" if dt_s <= fc.IS_HI else "OOS"
            rows.append((
                dt_s, c6, split, pool, tier, int(is_sealed), int(db_hit),
                op_prem, ret_vs_zt, ret_vs_cls, oc_next, promo, drop5_vs_cls, drop5_vs_zt,
            ))

    return pd.DataFrame(rows, columns=[
        "trade_date", "code6", "split", "pool", "tier", "is_sealed", "zt_db_matched",
        "op_prem", "ret_vs_zt", "ret_vs_cls", "oc_next", "promo", "drop5_vs_cls", "drop5_vs_zt",
    ])


def summarize_limitup(df_ev: pd.DataFrame) -> pd.DataFrame:
    """Summarize Solid vs Neutral vs Fluffy across pools, IS/OOS, and Hit-incl-Broken vs Sealed-Only."""
    out_rows = []
    for scope_nm, sub_base in [("ALL_HIT_INCL_BROKEN", df_ev), ("SEALED_ONLY", df_ev[df_ev["is_sealed"] == 1])]:
        for pool in ("10cm_1to2", "10cm_2plus", "20cm_elastic", "ALL_POOLS"):
            p_df = sub_base if pool == "ALL_POOLS" else sub_base[sub_base["pool"] == pool]
            for split in ("IS", "OOS", "ALL"):
                s_df = p_df if split == "ALL" else p_df[p_df["split"] == split]
                for tier in ("Solid_Mainline", "Neutral", "Fluffy_FakeHot"):
                    g = s_df[s_df["tier"] == tier]
                    n = len(g)
                    out_rows.append({
                        "scope": scope_nm, "pool": pool, "split": split, "tier": tier, "n": n,
                        "seal_rate_pct": round(float(g["is_sealed"].mean() * 100.0), 2) if n else np.nan,
                        "zt_db_match_pct": round(float(g["zt_db_matched"].mean() * 100.0), 2) if n else np.nan,
                        "next_open_prem_pct": round(float(g["op_prem"].mean() * 100.0), 3) if n else np.nan,
                        "next_close_vs_zt_net30_pct": round(float(g["ret_vs_zt"].mean() * 100.0), 3) if n else np.nan,
                        "next_close_vs_cls_net30_pct": round(float(g["ret_vs_cls"].mean() * 100.0), 3) if n else np.nan,
                        "next_oc_net30_pct": round(float(g["oc_next"].mean() * 100.0), 3) if n else np.nan,
                        "promo_rate_pct": round(float(g["promo"].mean() * 100.0), 2) if n else np.nan,
                        "drop_gt5_vs_cls_pct": round(float(g["drop5_vs_cls"].mean() * 100.0), 2) if n else np.nan,
                        "drop_gt5_vs_zt_pct": round(float(g["drop5_vs_zt"].mean() * 100.0), 2) if n else np.nan,
                    })
    return pd.DataFrame(out_rows)


def run_step2(cutoff: str = "2026-12-03") -> dict[str, Any]:
    t0 = time.time()
    hub = fc.load_stock_hub(cutoff, lo_date="2025-01-02")
    th = fc.load_theme_panel(cutoff)
    tmats = build_theme_tier_mats(hub, th)
    df_ev = collect_limitup_events(hub, tmats, cutoff)
    df_sum = summarize_limitup(df_ev)
    df_sum.to_csv(WORK_DIR / "limitup_solid_vs_fluffy.csv", index=False)
    return {"n_events": len(df_ev), "summary_df": df_sum, "elapsed": round(time.time() - t0, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-12-03")
    args = ap.parse_args()
    res = run_step2(args.cutoff)
    df_sum = res["summary_df"]
    print(f"=== TASK 2 TOTAL EVENTS: {res['n_events']} (elapsed {res['elapsed']}s) ===")
    for sc in ("ALL_HIT_INCL_BROKEN", "SEALED_ONLY"):
        print(f"\n--- {sc} (IS vs OOS) ---")
        sub = df_sum[(df_sum["scope"] == sc) & (df_sum["split"].isin(["IS", "OOS"])) & (df_sum["pool"] != "ALL_POOLS")]
        cols = ["pool", "split", "tier", "n", "seal_rate_pct", "next_open_prem_pct", "next_close_vs_zt_net30_pct", "next_close_vs_cls_net30_pct", "promo_rate_pct", "drop_gt5_vs_zt_pct"]
        print(sub[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
