#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part1_autopsy.py — Autopsy of naive XD2/XC1 shakeouts (>= 8pp loss vs E0) on frozen L4.6 trades."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from sm_common import eval_paired_sm_exit_only


def build_shakeout_autopsy(
    px: dict[str, Any], reg_dual: np.ndarray, yctx: dict[str, Any],
    base_trades: pd.DataFrame, qd: dict[int, list[dict[str, Any]]], specs: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    dates = px["dates"]
    sw2_idx, sw2_unk = yctx["sw2_idx"], yctx["sw2_unk"]

    # Evaluate paired SM variants for comparison on those exact trades
    paired_map: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for sid in ("SM1_RepairCheck_Close", "SM4a_ClimaxHarvest_BaseHold", "SM5a_FullWave_BaseHold"):
        _, dfp = eval_paired_sm_exit_only(px, reg_dual, yctx, base_trades, qd, specs[sid]["cfg"], 30.0)
        paired_map[sid] = {
            (str(r.code).zfill(6), str(r.entry_date)): {"ret_pct": float(r.new_ret_pct), "hold": int(r.new_hold), "rsn": str(r.new_reason)}
            for r in dfp.itertuples(index=False)
        }

    raw_rows: list[dict[str, Any]] = []
    for naive_id in ("XD2_Naive_MktDiv", "XC1_Naive_3B_YinCrash"):
        _, dfp = eval_paired_sm_exit_only(px, reg_dual, yctx, base_trades, qd, specs[naive_id]["cfg"], 30.0)
        sub = dfp[dfp["triggered"] & (dfp["delta_pp"] <= -8.0)].sort_values("delta_pp").copy()
        for r_in_rule, r in enumerate(sub.itertuples(index=False), 1):
            c6 = str(r.code).zfill(6)
            ed = str(r.entry_date)
            m = int(px["c2m"][c6])
            bt = base_trades[(base_trades["code"].astype(str).str.zfill(6) == c6) & (base_trades["entry_date"] == ed)].iloc[0]
            ent_t, ex_b = int(bt["ent_t"]), int(bt["ex_t"])
            p_in = float(bt["entry_adj_px"])
            # Naive exit happens at (ent_t + new_hold) open, triggered at (ent_t + new_hold - 1) close
            div_t = ent_t + int(r.new_hold) - 1
            t1 = min(div_t + 1, px["T"] - 1)

            sk_t = int(sw2_idx[div_t, m])
            sk_1 = int(sw2_idx[t1, m])
            v_sk_t = (0 <= sk_t) and (sk_t != sw2_unk)
            v_sk_1 = (0 <= sk_1) and (sk_1 != sw2_unk)

            div_stk = float(yctx["ret"][div_t, m] * 100.0) if np.isfinite(yctx["ret"][div_t, m]) else 0.0
            div_mkt = float(yctx["mkt_med_ret"][div_t] * 100.0)
            div_sec = float(yctx["sw2_med_ret"][div_t, sk_t] * 100.0) if v_sk_t else 0.0

            t1_stk = float(yctx["ret"][t1, m] * 100.0) if np.isfinite(yctx["ret"][t1, m]) else 0.0
            t1_mkt = float(yctx["mkt_med_ret"][t1] * 100.0)
            t1_sec = float(yctx["sw2_med_ret"][t1, sk_1] * 100.0) if v_sk_1 else 0.0

            mkt_rep = float(yctx["mkt_med_ret"][t1]) > 0.0
            sec_rep = v_sk_1 and (float(yctx["sw2_med_ret"][t1, sk_1]) > 0.0)
            stk_c_rep = float(px["ac_ff"][t1, m]) > float(px["ac_ff"][div_t, m])
            stk_o_rep = float(px["ac_ff"][t1, m]) > float(px["ao"][t1, m])
            rep_tags = [k for k, v in [("MKT>0", mkt_rep), ("SEC>0", sec_rep), ("STK>t_C", stk_c_rep), ("STK>O", stk_o_rep)] if v]
            repaired = len(rep_tags) > 0

            # What happened over the rest of E0 hold: (div_t, ex_b]
            post_cum_max = float(r.new_ret_pct)
            post_max_day_stk = -99.0
            climax_days = 0
            for td in range(div_t + 1, min(ex_b + 1, px["T"])):
                cum_d = (float(px["ac_ff"][td, m]) / p_in - 1.0) * 100.0
                post_cum_max = max(post_cum_max, cum_d)
                rk = float(yctx["ret"][td, m] * 100.0) if np.isfinite(yctx["ret"][td, m]) else 0.0
                post_max_day_stk = max(post_max_day_stk, rk)
                amt_prev = px["amt_yi"][max(0, td - 20) : td, m]
                amt20 = float(np.nanmean(amt_prev)) if np.isfinite(amt_prev).any() else 0.0
                avm = float(px["amt_yi"][td, m]) / max(amt20, 1e-4) if (px["ht"][td, m] and amt20 > 1e-4) else 1.0
                if (rk >= 6.0 and avm >= 1.5) or bool(px["is_zt"][td, m]):
                    climax_days += 1

            sm1_d = paired_map["SM1_RepairCheck_Close"][(c6, ed)]
            sm4_d = paired_map["SM4a_ClimaxHarvest_BaseHold"][(c6, ed)]
            sm5_d = paired_map["SM5a_FullWave_BaseHold"][(c6, ed)]

            raw_rows.append({
                "rank_in_rule": r_in_rule, "naive_rule": naive_id,
                "code": c6, "name": str(r.name), "strat": str(r.strat), "sw2": str(r.sw2),
                "entry_date": ed, "div_date": str(dates[div_t]), "div_age": int(div_t - ent_t + 1),
                "div_reason": str(r.new_reason),
                "div_stk_ret_pct": round(div_stk, 2), "div_mkt_med_pct": round(div_mkt, 2), "div_sec_med_pct": round(div_sec, 2),
                "t1_date": str(dates[t1]),
                "t1_stk_ret_pct": round(t1_stk, 2), "t1_mkt_med_pct": round(t1_mkt, 2), "t1_sec_med_pct": round(t1_sec, 2),
                "t1_repaired": repaired, "t1_repair_type": "|".join(rep_tags) if rep_tags else "NONE",
                "rest_hold_max_ret_pct": round(post_cum_max, 2),
                "post_div_max_day_stk_pct": round(post_max_day_stk, 2),
                "post_div_climax_days": int(climax_days),
                "did_climax_follow": bool(climax_days > 0),
                "e0_hold": int(r.base_hold), "naive_hold": int(r.new_hold),
                "e0_ret_pct": float(r.base_ret_pct), "naive_ret_pct": float(r.new_ret_pct),
                "loss_vs_e0_pp": float(r.delta_pp),
                "sm1_ret_pct": sm1_d["ret_pct"], "sm1_rsn": sm1_d["rsn"],
                "sm4_ret_pct": sm4_d["ret_pct"], "sm4_rsn": sm4_d["rsn"],
                "sm5_ret_pct": sm5_d["ret_pct"], "sm5_rsn": sm5_d["rsn"],
            })

    df_out = pd.DataFrame(raw_rows).sort_values("loss_vs_e0_pp").reset_index(drop=True)
    df_out.insert(0, "rank_overall", np.arange(1, len(df_out) + 1))
    return df_out
