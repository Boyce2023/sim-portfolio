#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_per_leg_entry_replace.py — Evaluate all 5m entry replacement rules per S4.5 leg."""
from __future__ import annotations

import json
import pickle
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _l3_common import CACHE_DIR, OUT_DIR, SCALE_80_TO_120, SPLITS_A, SPLITS_B  # noqa: E402
from _l3_entry_rules import RULES_CORE, eval_all_rules_for_bar  # noqa: E402
from _l3_sim_helpers import (  # noqa: E402
    calc_leg_split_d15, rescale_single_trade, sim_fangong_basket_rule, sim_untrig_activated_exit,
)


def _mtm_to_120(pairs80: list[list[Any]]) -> list[list[Any]]:
    return [[p[0], float(p[1]) * SCALE_80_TO_120 if i == len(pairs80) - 1 else float(p[1])] for i, p in enumerate(pairs80)]


def _eval_rows_for_rule(
    df_all: pd.DataFrame, bars: dict, sfc: dict, rule: str, incl_untrig: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fills, miss_zt, miss_nf = [], [], []
    dmap, stk, cal_all = sfc["daily_map"], sfc["stk"], sfc["cal_all"]
    for r in df_all.itertuples(index=False):
        bd, sid = str(r.buy_date)[:10], str(r.sid)
        is_ut = bool(r.is_untrig)
        if is_ut and not incl_untrig:
            continue
        if is_ut and rule == "R0_BASE":
            miss_nf.append({"buy_date": bd, "code6": str(r.code6), "sid": sid, "orig_net_ret_080": 0.0})
            continue

        if sid == "s_fangong":
            fg = sim_fangong_basket_rule(r, rule, bars, sfc, cal_all)
            if fg["status"] == "FILL":
                fills.append({
                    "buy_date": bd, "buy_hhmm": fg["buy_hhmm"], "exit_date": fg["exit_date"], "exit_hhmm": fg["exit_hhmm"],
                    "code6": str(r.code6), "name": str(r.name), "sid": sid, "score": float(r.score),
                    "is_untrig_orig": is_ut, "buy_px": np.nan, "orig_entry_px": np.nan,
                    "orig_net_ret_080": float(r.net_ret),
                    "net_ret_080": fg["net_ret_080"], "net_ret_120": fg["net_ret_120"],
                    "mtm_080": fg["mtm_080"], "mtm_120": _mtm_to_120(fg["mtm_080"]), "epoch": str(r.epoch),
                })
            elif fg["status"] == "MISSED_ZT":
                miss_zt.append({"buy_date": bd, "code6": str(r.code6), "sid": sid, "orig_net_ret_080": float(r.net_ret)})
            else:
                miss_nf.append({"buy_date": bd, "code6": str(r.code6), "sid": sid, "orig_net_ret_080": float(r.net_ret)})
            continue

        c6 = str(r.code6).zfill(6)
        arr = bars[(c6, bd)]
        dm = dmap[(c6, bd)]
        if rule == "R0_BASE":
            info = {"status": "FILL", "buy_hhmm": int(r.buy_hhmm), "buy_px": float(r.orig_entry_px)}
        else:
            info = eval_all_rules_for_bar(arr, float(dm[4]), float(dm[0]), bool(r.is_20cm))[rule]

        if info["status"] != "FILL":
            rec_m = {"buy_date": bd, "code6": c6, "name": str(r.name), "sid": sid, "orig_net_ret_080": np.nan if is_ut else float(r.net_ret)}
            (miss_zt if info["status"] == "MISSED_ZT" else miss_nf).append(rec_m)
            continue

        new_px = float(info["buy_px"])
        if not is_ut:
            pairs_0 = json.loads(r.mtm_pairs_json) if isinstance(r.mtm_pairs_json, str) else r.mtm_pairs_json
            r080, r120, new_pairs = rescale_single_trade(float(r.orig_entry_px), new_px, float(r.net_ret), pairs_0)
            ed_s, eh_i = str(r.exit_date)[:10], int(r.exit_hhmm)
            orig_r = float(r.net_ret)
        else:
            ex = sim_untrig_activated_exit(stk[c6], bd, new_px, "X2_ZTRide_ElseT1Cut")
            if ex is None:
                continue
            r080, r120, new_pairs = float(ex["net_ret_080"]), float(ex["net_ret_120"]), ex["mtm_080"]
            ed_s, eh_i, orig_r = str(ex["exit_date"])[:10], int(ex["exit_hhmm"]), np.nan

        fills.append({
            "buy_date": bd, "buy_hhmm": int(info["buy_hhmm"]), "exit_date": ed_s, "exit_hhmm": eh_i,
            "code6": c6, "name": str(r.name), "sid": sid, "score": float(r.score),
            "is_untrig_orig": is_ut, "buy_px": new_px, "orig_entry_px": np.nan if is_ut else float(r.orig_entry_px),
            "orig_net_ret_080": orig_r, "net_ret_080": r080, "net_ret_120": r120,
            "mtm_080": new_pairs, "mtm_120": _mtm_to_120(new_pairs), "epoch": str(r.epoch),
        })
    return pd.DataFrame(fills), pd.DataFrame(miss_zt), pd.DataFrame(miss_nf)


def main() -> None:
    t0 = time.time()
    print("[Step 2] Loading s45_line3_cache.pkl...", flush=True)
    pkg = pickle.load(open(CACHE_DIR / "s45_line3_cache.pkl", "rb"))
    both = pd.concat([pkg["b2"], pkg["b3"]], ignore_index=True)
    bars, sfc = pkg["bars"], pkg["sfc"]
    cal_all, hs300_map = sfc["cal_all"], sfc["hs300_map"]
    all_splits = SPLITS_A + [s for s in SPLITS_B if s[0] != "26_OOS"] + [("ALL", "2021-01-01", "2026-12-10")]

    # Verify s_fangong R0_BASE exact match
    fg_df = both[(both["sid"] == "s_fangong") & (~both["is_untrig"])]
    fg_f, _, _ = _eval_rows_for_rule(fg_df, bars, sfc, "R0_BASE", False)
    fg_diff = np.max(np.abs(fg_f["net_ret_080"].to_numpy() - fg_f["orig_net_ret_080"].to_numpy()))
    print(f"  [Fangong R0 Check] max_ret_diff={fg_diff:.2e}", flush=True)

    metric_rows: list[dict[str, Any]] = []
    rule_cache: dict[tuple[str, bool], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}

    for incl_ut in (False, True):
        scope_lbl = "INCL_UNTRIG" if incl_ut else "TRIG_ONLY"
        df_sub_all = both if incl_ut else both[~both["is_untrig"]].copy()
        sids = sorted(df_sub_all["sid"].unique().tolist()) + ["ALL_11_LEGS"]

        for rule in RULES_CORE:
            df_f, df_zt, df_nf = _eval_rows_for_rule(df_sub_all, bars, sfc, rule, incl_ut)
            rule_cache[(rule, incl_ut)] = (df_f, df_zt, df_nf)

            for sid in sids:
                sub_pool = df_sub_all if sid == "ALL_11_LEGS" else df_sub_all[df_sub_all["sid"] == sid]
                sf = df_f if sid == "ALL_11_LEGS" else (df_f[df_f["sid"] == sid] if not df_f.empty else df_f)
                szt = df_zt if sid == "ALL_11_LEGS" else (df_zt[df_zt["sid"] == sid] if not df_zt.empty else df_zt)
                snf = df_nf if sid == "ALL_11_LEGS" else (df_nf[df_nf["sid"] == sid] if not df_nf.empty else df_nf)
                dts = sub_pool["buy_date"].astype(str).str[:10]
                n_by_sp = {lbl: int(((dts >= lo) & (dts <= hi)).sum()) for lbl, lo, hi in all_splits}
                sp_res = calc_leg_split_d15(sf, szt, snf, n_by_sp, cal_all, hs300_map, all_splits)

                rec: dict[str, Any] = {"scope": scope_lbl, "sid": sid, "rule": rule}
                for lbl, _, _ in all_splits:
                    for k, v in sp_res[lbl].items():
                        rec[f"{lbl}_{k}"] = v
                metric_rows.append(rec)

    mdf = pd.DataFrame(metric_rows)
    mdf.to_csv(OUT_DIR / "step2_per_leg_metrics.csv", index=False)
    with open(CACHE_DIR / "step2_replaced_trades.pkl", "wb") as f:
        pickle.dump({"rule_cache": rule_cache, "metrics_df": mdf}, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Print crisp TRIG_ONLY summary on ALL_11_LEGS & highlight any IS+VAL+OOS winners
    t_all = mdf[(mdf["scope"] == "TRIG_ONLY") & (mdf["sid"] == "ALL_11_LEGS")]
    cols_sh = ["rule", "ALL_pool_n", "ALL_n", "ALL_fill_rate%", "ALL_miss_zt_rate%", "ALL_miss_zt_orig_avg80%", "ALL_miss_nf_orig_avg80%", "ALL_paired_fill_delta80%", "ALL_wr%", "ALL_avg80%", "ALL_slot_80x", "21_23_IS_avg80%", "24_25_VAL_avg80%", "26_OOS_avg80%"]
    print("\n=== ALL_11_LEGS (TRIG_ONLY, Exit Fixed) ===")
    print(t_all[cols_sh].to_string(index=False))

    # Spot any leg x rule beating R0_BASE across IS, VAL, AND 26_OOS on slot_80x & avg80%
    base_m = mdf[mdf["rule"] == "R0_BASE"].set_index(["scope", "sid"])
    wins = []
    for r in mdf.itertuples(index=False):
        if r.rule == "R0_BASE" or r.sid == "ALL_11_LEGS":
            continue
        b = base_m.loc[(r.scope, r.sid)]
        beat_slot = (r._21_23_IS_slot_80x if hasattr(r, "_21_23_IS_slot_80x") else np.nan)
    # Use dict lookup cleanly
    win_rows = []
    for rec in metric_rows:
        if rec["rule"] == "R0_BASE" or rec["sid"] == "ALL_11_LEGS":
            continue
        b = base_m.loc[(rec["scope"], rec["sid"])]
        is_ok = (rec["21_23_IS_slot_80x"] >= b["21_23_IS_slot_80x"] - 1e-6) and (rec["21_23_IS_avg80%"] >= b["21_23_IS_avg80%"] if pd.notna(b["21_23_IS_avg80%"]) else True)
        val_ok = (rec["24_25_VAL_slot_80x"] >= b["24_25_VAL_slot_80x"] - 1e-6) and (rec["24_25_VAL_avg80%"] >= b["24_25_VAL_avg80%"] if pd.notna(b["24_25_VAL_avg80%"]) else True)
        oos_ok = (rec["26_OOS_slot_80x"] >= b["26_OOS_slot_80x"] - 1e-6) and (rec["26_OOS_avg80%"] >= b["26_OOS_avg80%"] if pd.notna(b["26_OOS_avg80%"]) else True)
        if is_ok and val_ok and oos_ok and (rec["ALL_slot_80x"] > b["ALL_slot_80x"]):
            win_rows.append((rec["scope"], rec["sid"], rec["rule"], b["ALL_slot_80x"], rec["ALL_slot_80x"], b["ALL_avg80%"], rec["ALL_avg80%"], rec["ALL_fill_rate%"]))
    print(f"\n[3-Split Beat Count] {len(win_rows)} leg x rule beat R0_BASE in IS+VAL+OOS:")
    for w in win_rows[:30]:
        print(" ", w)
    print(f"[Step 2 DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
