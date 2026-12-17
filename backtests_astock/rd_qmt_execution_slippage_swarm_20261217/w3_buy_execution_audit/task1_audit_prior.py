#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""task1_audit_prior.py — Audit 12-02 microstructure & pullback studies for sample bias, 2% cage, and 2026 S6.1 omissions."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_s61_loader as cl  # noqa: E402

sys.path.insert(0, str(cl.SIM / "backtests_astock/open_miss_pullback_audit_20261202"))
import run_audit as ra  # noqa: E402


def audit_sample_composition(slot_df: pd.DataFrame, m1_map: dict, tk3_map: dict) -> pd.DataFrame:
    """Compare 12-02 audit sample universe vs S6.1 actual strategy composition."""
    old_ds = ra.load_all_datasets()
    canon_ids = {
        "1a_1to2_0925_v20", "2a_2to3_slot", "3a_3to4_0925_slot", "4_slot_4to5",
        "5a_pry_slot", "6a_20cm_S82", "7a_high_0925", "8a_fangong_tape17",
    }
    rows: list[dict[str, Any]] = []
    for d in old_ds:
        df_all = d["df"].copy()
        df_all["buy_date"] = df_all["buy_date"].astype(str).str[:10]
        df1y = df_all[(df_all["buy_date"] >= "2025-12-04") & (df_all["buy_date"] <= "2026-11-20")]
        rows.append({
            "universe": "1202_audit_canon" if d["id"] in canon_ids else "1202_audit_other",
            "strategy_id": d["id"],
            "n_5y": int(len(df_all)),
            "n_1y_2512_2611": int(len(df1y)),
            "in_1y_1m": int(sum((c, b) in m1_map for c, b in zip(df1y["c6"], df1y["buy_date"]))),
            "in_s61_active": "RETIRED" if "pry" in d["id"] else ("PRE_WINDOW_MIXED" if "G3" in d["id"] or "aux" in d["id"] else "LEGACY_V22_V23"),
        })

    s61_1y = slot_df[slot_df["buy_date"] >= "2025-12-04"]
    for sid, grp in slot_df.groupby("strategy_id"):
        g1y = s61_1y[s61_1y["strategy_id"] == sid]
        rows.append({
            "universe": "S6.1_slot_actual",
            "strategy_id": sid,
            "n_5y": int(len(grp)),
            "n_1y_2512_2611": int(len(g1y)),
            "in_1y_1m": int(sum((c, b) in m1_map for c, b in zip(g1y["c6"], g1y["buy_date"]))),
            "in_s61_active": "TRANSIENT" if sid in cl.TRANSIENT_START else "PERMANENT",
        })
    return pd.DataFrame(rows)


def sim_1m_prebury_exact(
    m: dict[str, Any],
    op: float,
    zt: float,
    pre_pct: float,
    chase_cap_pct: float | None,
    spread_bps: float = 0.0,
    enforce_cage: bool = True,
    ins_b_delay_mode: str = "real_3s_thaw",
) -> dict[str, Any]:
    """Simulate 09:26 pre-bury + InsA + InsB on 1m bars.

    ins_b_delay_mode:
      - '1202_legacy': reproduces prop_cde.py optimistic midpoint fill on bar1
      - 'real_3s_thaw': models >=3s cancel-thaw delay (uses bar1 close/next bar if bar1 opens above pre_px,
                        and enforces 2% price cage around ask1).
    """
    pre_px = cl.calc_pre_bury_px(op, zt, pre_pct, floor_006=True)
    max_ok = pre_px if chase_cap_pct is None else (
        zt if chase_cap_pct >= 99.0 else cl.round2(op * (1.0 + chase_cap_pct / 100.0))
    )
    if np.isfinite(zt) and zt > 0:
        max_ok = min(max_ok, zt)
    if np.isfinite(zt) and op >= zt - 0.005:
        return {"filled": False, "px": np.nan, "ins_a": False, "ins_b": False, "how": "yizi_zt_open"}

    b1 = m["by_hhmm"].get(931)
    if b1 is None:
        return {"filled": False, "px": np.nan, "ins_a": False, "ins_b": False, "how": "no_931"}
    o1, h1, l1, c1 = float(b1.open), float(b1.high), float(b1.low), float(b1.close)
    ask_o1 = cl.round2(o1 * (1.0 + spread_bps / 1e4))
    if np.isfinite(zt) and zt > 0:
        ask_o1 = min(ask_o1, zt)

    ins_a = enforce_cage and cl.is_ins_a_reject(pre_px, ask_o1)
    ins_b = False
    lim_px = pre_px

    if ins_a:
        # Order rejected at 09:30:00 due to >2% cage above ask1 -> ~3s thaw -> re-order at cage(ask1) capped by max_ok
        re_px = cl.round2(min(max_ok, max(ask_o1, (ask_o1 + c1) * 0.5) if ins_b_delay_mode == "real_3s_thaw" else ask_o1))
        if np.isfinite(zt) and zt > 0:
            re_px = min(re_px, zt)
        if not (np.isfinite(zt) and re_px >= zt - 0.005 and c1 >= zt - 0.005):
            if l1 <= re_px + 1e-9:
                return {"filled": True, "px": min(re_px, max(ask_o1, l1)), "ins_a": True, "ins_b": False, "how": "insA_re"}
    elif ask_o1 <= pre_px + 1e-9 and not (np.isfinite(zt) and o1 >= zt - 0.005):
        return {"filled": True, "px": ask_o1, "ins_a": False, "ins_b": False, "how": "pre_0930"}
    elif chase_cap_pct is not None and max_ok > pre_px:
        # Ask1 > pre_px at 09:30:00 -> 09:30:03 InsB triggers cancel + ~3s thaw -> re-order at 09:30:05..06
        if ask_o1 <= max_ok + 1e-9:
            ins_b = True
            if ins_b_delay_mode == "1202_legacy":
                chase_px = min(max_ok, cl.round2(max(ask_o1, min(h1, (ask_o1 + c1) * 0.5))))
                if not (np.isfinite(zt) and chase_px >= zt - 0.005 and c1 >= zt - 0.005):
                    return {"filled": True, "px": chase_px, "ins_a": False, "ins_b": True, "how": "insB_1202"}
            else:
                # Realistic 3-6s thaw: price moves from o1 toward c1 (or h1 if sealed).
                # If c1 > max_ok (or c1 == zt), 5s delay risks missing! Only fills if bar1 low/close stays fillable or pulls back.
                est_5s = cl.round2(ask_o1 + 0.35 * (c1 - ask_o1)) if c1 >= ask_o1 else cl.round2(max(l1, ask_o1 + 0.35 * (c1 - ask_o1)))
                if np.isfinite(zt) and est_5s >= zt - 0.005 and c1 >= zt - 0.005:
                    pass
                elif est_5s <= max_ok + 1e-9:
                    cage_est = cl.calc_cage_buy_px(est_5s, zt, safe_mode=True)
                    fill_px = min(max_ok, cage_est, est_5s)
                    return {"filled": True, "px": fill_px, "ins_a": False, "ins_b": True, "how": "insB_real"}
            lim_px = max_ok

    # Pullback fill on bar1 (if open was above lim_px and dipped <= lim_px) or subsequent bars
    if l1 <= lim_px + 1e-9 and not (np.isfinite(zt) and l1 >= zt - 0.005):
        return {"filled": True, "px": min(lim_px, o1) if o1 <= lim_px else lim_px, "ins_a": ins_a, "ins_b": ins_b, "how": "m1_pull"}
    hh, lows = m["hhmm"], m["low"]
    for i in range(len(hh)):
        if hh[i] > 931 and lows[i] <= lim_px + 1e-9:
            if not (np.isfinite(zt) and lows[i] >= zt - 0.005):
                return {"filled": True, "px": lim_px, "ins_a": ins_a, "ins_b": ins_b, "how": "later_pull"}
    return {"filled": False, "px": np.nan, "ins_a": ins_a, "ins_b": ins_b, "how": "unfilled"}


def audit_legacy_1202_1m(m1_map: dict, dmap: dict) -> pd.DataFrame:
    """Re-test 12-02 CANON_0925_IDS (N=87) & POOL_0925_IDS (N=125) on full pre-bury ladder + InsA + adverse selection."""
    old_ds = ra.load_all_datasets()
    canon_ids = {
        "1a_1to2_0925_v20", "2a_2to3_slot", "3a_3to4_0925_slot", "4_slot_4to5",
        "5a_pry_slot", "6a_20cm_S82", "7a_high_0925", "8a_fangong_tape17",
    }
    frames = []
    for d in old_ds:
        if d["id"] in canon_ids:
            df = d["df"][(d["df"]["buy_date"] >= "2025-12-04") & (d["df"]["buy_date"] <= "2026-11-20")].copy()
            frames.append(df[["c6", "buy_date", "orig_buy_px", "ret"]])
    pooled = pd.concat(frames, ignore_index=True).drop_duplicates(["c6", "buy_date"])
    rows_meta = []
    for r in pooled.itertuples(index=False):
        k = (r.c6, r.buy_date)
        if k not in m1_map or k not in dmap:
            continue
        op = float(m1_map[k]["by_hhmm"][930].open)
        orig_px = float(r.orig_buy_px) if pd.notna(r.orig_buy_px) and r.orig_buy_px > 0 else op
        rows_meta.append({
            "c6": r.c6, "buy_date": r.buy_date, "open_d": op,
            "zt_px": dmap[k]["zt_px"], "orig_px": orig_px, "orig_ret": float(r.ret),
        })

    out_rows = []
    configs = [
        ("pre_0.0_noInsB", 0.0, None, 38.6, True, "real_3s_thaw"),
        ("pre_0.5_noInsB", 0.5, None, 38.6, True, "real_3s_thaw"),
        ("pre_1.0_noInsB", 1.0, None, 38.6, True, "real_3s_thaw"),
        ("pre_1.5_noInsB", 1.5, None, 38.6, True, "real_3s_thaw"),
        ("pre_1.8_noInsB", 1.8, None, 38.6, True, "real_3s_thaw"),
        ("pre_1.5_insB2.0_real", 1.5, 2.0, 38.6, True, "real_3s_thaw"),
        ("pre_1.5_insB3.5_1202", 1.5, 3.5, 38.6, True, "1202_legacy"),
        ("pre_1.5_insB3.5_real", 1.5, 3.5, 38.6, True, "real_3s_thaw"),
        ("pre_1.8_insB3.5_real", 1.8, 3.5, 38.6, True, "real_3s_thaw"),
    ]
    for label, pre_p, ch_p, sp, cage, mode in configs:
        f_mask, f_rets, slips, ins_a_n, ins_b_n = [], [], [], 0, 0
        for rm in rows_meta:
            sim = sim_1m_prebury_exact(m1_map[(rm["c6"], rm["buy_date"])], rm["open_d"], rm["zt_px"],
                                       pre_p, ch_p, sp, cage, mode)
            ins_a_n += int(sim["ins_a"])
            ins_b_n += int(sim["ins_b"])
            f_mask.append(bool(sim["filled"]))
            if sim["filled"]:
                px = float(sim["px"])
                f_rets.append((1.0 + rm["orig_ret"]) * (rm["orig_px"] / px) - 1.0)
                slips.append((px / rm["open_d"] - 1.0) * 1e4)
        st = cl.calc_adv_sel_stats(rows_meta, f_mask, f_rets, slips)
        st["config"] = label
        st["insA_pct"] = round(ins_a_n / len(rows_meta) * 100.0, 2)
        st["insB_pct"] = round(ins_b_n / len(rows_meta) * 100.0, 2)
        out_rows.append(st)
    return pd.DataFrame(out_rows)


def main() -> None:
    slot_df, _ = cl.load_s61_universes()
    old_ds = ra.load_all_datasets()
    old_pairs = set()
    for d in old_ds:
        sub = d["df"][(d["df"]["buy_date"] >= "2025-12-04") & (d["df"]["buy_date"] <= "2026-11-20")]
        old_pairs |= set(zip(sub["c6"], sub["buy_date"]))
    needed = old_pairs | set(zip(slot_df["c6"], slot_df["buy_date"]))
    dmap = cl.load_daily_context(needed)
    m1_map = cl.load_1m_context(needed)
    tk3_map, _ = cl.load_3s_context(needed)

    sb = audit_sample_composition(slot_df, m1_map, tk3_map)
    sb.to_csv(cl.OUT / "t1_sample_bias_comparison.csv", index=False)

    repro = audit_legacy_1202_1m(m1_map, dmap)
    repro.to_csv(cl.OUT / "t1_repro_and_gaps_1m.csv", index=False)

    print("=== T1 Sample Bias Comparison (Summary) ===")
    print(sb.to_string(index=False))
    print("\n=== T1 Repro & Pre-Bury Ladder on 12-02 Legacy CANON_0925_IDS (N=87, spread=38.6bps) ===")
    print(repro[["config", "n_total", "n_filled", "fill_pct", "slip_mean_bps", "insA_pct", "insB_pct",
                 "filled_ret_mean_pct", "missed_ret_mean_pct", "adverse_sel_spread_pct", "opp_expected_ret_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
