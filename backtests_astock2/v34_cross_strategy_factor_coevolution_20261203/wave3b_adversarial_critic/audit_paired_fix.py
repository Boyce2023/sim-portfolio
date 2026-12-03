#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Exact Paired-Entry Attribution (preserving YIELD_R2) + Domino & C1 VAULT Autopsy."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

AUDIT_DIR = Path(__file__).resolve().parent
COEV_DIR = AUDIT_DIR.parent
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"

for _p in (str(W3B_DIR), str(COEV_DIR), str(W2B_DIR), str(W3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w3b_engine as eng
import w3b_r10_vault_showdown as r10
import wave3_unified_engine as w3e
from audit_dg1_dg2_dg5 import run_strict_sim


def eval_paired_with_yield(
    base_trades: pd.DataFrame,
    hub: dict[str, Any],
    siphon: dict[str, Any],
    exit_cfg: dict[str, Any],
    hold_cfg: dict[str, Any],
    v3_thrs: dict[str, float],
    rt_bps: float = 30.0,
) -> pd.DataFrame:
    """Keep YIELD_R2 exits on exact same day as base_trades; only test dynamic compute_exit_scorecard."""
    c_buy, c_sell = w3e.calc_fee_rates(rt_bps, fee_mode="fusion")
    mkt_bull_arr = eng.build_ew_regime(siphon, hub)
    T = hub["T"]
    rows = []
    for idx, tr in base_trades.iterrows():
        if str(tr["exit_reason"]).startswith("YIELD_R2_TO_"):
            rows.append({
                "trade_idx": idx, "strat": tr["strat"], "code": tr["code"], "name": tr["name"],
                "entry_date": tr["entry_date"], "base_exit_date": tr["exit_date"],
                "base_ret": float(tr["ret"]), "base_reason": tr["exit_reason"],
                "new_exit_date": tr["exit_date"], "new_hold_days": int(tr["hold_days"]),
                "new_ret": float(tr["ret"]), "new_reason": tr["exit_reason"], "ret_diff_pp": 0.0,
            })
            continue
        fam = str(tr["strat"])
        m = int(hub["t2m"][str(tr["ticker"])])
        sig_t = int(tr["sig_t"])
        ent_t = int(tr["ent_t"])
        px_in = float(tr["entry_adj_px"])
        sc_v = float(tr["score"])
        thr_e = float(v3_thrs[fam])
        is20 = bool(int(hub["board_id"][m]) in (2, 3))
        bull = bool(mkt_bull_arr[sig_t]) if 0 <= sig_t < len(mkt_bull_arr) else True
        hb, hm, hx = eng.resolve_structural_hold(fam, sc_v, thr_e, is20, bull, hold_cfg)

        pos = {
            "kind": "V3", "strat": fam, "m": m, "sig_t": sig_t, "ent_t": ent_t,
            "px_in": px_in, "last_ac": px_in, "peak_h": 0.0, "peak_close": 0.0,
            "pending": False, "reason": "", "H_base": hb, "H_mid": hm, "H_max": hx,
        }
        ex_t = T - 1
        ex_px = px_in
        rsn = "HOLDING_OPEN_EOD"
        for t in range(ent_t, T):
            if pos["pending"]:
                if hub["ht"][t, m] and hub["sellable_open_v3"][t, m] and np.isfinite(hub["ao"][t, m]) and hub["ao"][t, m] > 0:
                    ex_t = t; ex_px = float(hub["ao"][t, m]); rsn = pos["reason"]
                    break
            ht_t = bool(hub["ht"][t, m])
            cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            if not pos["pending"]:
                trig, r_out, _, _ = eng.compute_exit_scorecard(pos, t, hub, siphon, exit_cfg)
                if trig:
                    pos["pending"] = True; pos["reason"] = r_out
        else:
            ex_t = T - 1; ex_px = float(pos["last_ac"])
        net_r = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0
        rows.append({
            "trade_idx": idx, "strat": fam, "code": tr["code"], "name": tr["name"],
            "entry_date": tr["entry_date"], "base_exit_date": tr["exit_date"],
            "base_ret": float(tr["ret"]), "base_reason": tr["exit_reason"],
            "new_exit_date": str(hub["dates"][ex_t]), "new_hold_days": int(ex_t - ent_t),
            "new_ret": float(net_r), "new_reason": rsn, "ret_diff_pp": round((net_r - float(tr["ret"])) * 100.0, 2),
        })
    return pd.DataFrame(rows)


def main() -> None:
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    v3_dfs, df_eb, df_cm = r10.load_full_pools(hub, cutoff=None)
    tags = r10.load_tags_fast(hub, v3_dfs)
    vq, _ = r10.make_queues(hub, v3_dfs, df_eb, df_cm, "W3B", 1.0, 0.0, 82.0, False, True, "S2_2B", "W3B_SEC", need_swing=False)
    f4 = ("S1", "S2", "S3", "S4")
    base_thrs = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}

    sim_b2_orig = run_strict_sim(hub, siphon, vq, tags, None, f4, eng.IS_LO, eng.VAULT_HI, 30.0, "fusion", base_thrs, r10.HOLD_SPLIT, {"mode": "FIXED"}, allow_same_day_swap=True)
    sim_b2_clean = run_strict_sim(hub, siphon, vq, tags, None, f4, eng.IS_LO, eng.VAULT_HI, 30.0, "fusion", base_thrs, r10.HOLD_SPLIT, {"mode": "FIXED"}, allow_same_day_swap=False)
    sim_c1_orig = run_strict_sim(hub, siphon, vq, tags, None, f4, eng.IS_LO, eng.VAULT_HI, 30.0, "fusion", base_thrs, r10.HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}, allow_same_day_swap=True)
    sim_c2_orig = run_strict_sim(hub, siphon, vq, tags, None, f4, eng.IS_LO, eng.VAULT_HI, 30.0, "fusion", base_thrs, r10.HOLD_SPLIT, {"mode": "SELF_SIP", "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}, allow_same_day_swap=True)

    out = {"paired_preserving_yield": {}}
    for base_lbl, b_tr in [("ORIG_B2", sim_b2_orig["trades"]), ("CLEAN_B2", sim_b2_clean["trades"])]:
        for name, ecfg in [
            ("C1_Fat25Clx", {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}),
            ("C2_Harv15", {"mode": "SELF_SIP", "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}),
            ("C3_SipMod", {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "sip_mod": True, "climax_fat": True}),
        ]:
            dfp = eval_paired_with_yield(b_tr, hub, siphon, ecfg, r10.HOLD_SPLIT, base_thrs)
            b_prod = float(np.prod(1.0 + dfp["base_ret"].to_numpy()))
            n_prod = float(np.prod(1.0 + dfp["new_ret"].to_numpy()))
            chg = dfp[dfp["base_exit_date"] != dfp["new_exit_date"]].copy()
            b_vlt = float(np.prod(1.0 + dfp[dfp["entry_date"] >= eng.VAULT_LO]["base_ret"].to_numpy()))
            n_vlt = float(np.prod(1.0 + dfp[dfp["entry_date"] >= eng.VAULT_LO]["new_ret"].to_numpy()))
            print(f"[{base_lbl} -> {name:11s}] N={len(dfp)} | B2={b_prod:.3f}x -> PureExit={n_prod:.3f}x (ratio={n_prod/b_prod:.3f}x) | VLT: {b_vlt:.3f}x->{n_vlt:.3f}x | Changed={len(chg)}")
            out["paired_preserving_yield"][f"{base_lbl}_{name}"] = {
                "n": len(dfp), "base_prod": round(b_prod, 4), "pure_exit_prod": round(n_prod, 4),
                "pure_exit_ratio": round(n_prod / b_prod, 4),
                "base_vlt_prod": round(b_vlt, 4), "new_vlt_prod": round(n_vlt, 4),
                "n_changed": len(chg), "changed_trades": chg.to_dict("records"),
            }

    # C1 VAULT trades detail
    c1_vlt = sim_c1_orig["trades"][sim_c1_orig["trades"]["entry_date"] >= eng.VAULT_LO]
    print("\n[C1 VAULT trades]")
    for r in c1_vlt.itertuples(index=False):
        print(f"  {r.entry_date} {r.strat} {r.code} {r.name:6s} -> {r.exit_date} ({r.hold_days}d) {r.ret_pct:+.2f}% [{r.exit_reason}]")
    out["c1_vault_trades"] = c1_vlt[["strat", "code", "name", "entry_date", "exit_date", "hold_days", "ret_pct", "exit_reason"]].to_dict("records")

    # Domino timeline divergence B2 vs C2
    b2_t = sim_b2_orig["trades"]; c2_t = sim_c2_orig["trades"]
    # Find trades around each SIPHON_HARV in C2
    print("\n[Domino Timeline: Pre/Post each SIPHON_HARV in C2 vs B2]")
    for r in c2_t[c2_t["exit_reason"] == "SIPHON_HARV"].itertuples(index=False):
        ed = r.entry_date; xd = r.exit_date
        sub_c2 = c2_t[(c2_t["entry_date"] >= ed)].head(4)[["entry_date", "exit_date", "code", "name", "ret_pct", "exit_reason"]].to_dict("records")
        sub_b2 = b2_t[(b2_t["entry_date"] >= ed)].head(4)[["entry_date", "exit_date", "code", "name", "ret_pct", "exit_reason"]].to_dict("records")
        print(f"  Trigger {r.code} {r.name} ({ed}->{xd}):")
        print(f"    C2 next: {[(x['entry_date'], x['code'], x['name'], x['ret_pct']) for x in sub_c2]}")
        print(f"    B2 next: {[(x['entry_date'], x['code'], x['name'], x['ret_pct']) for x in sub_b2]}")

    (AUDIT_DIR / "paired_yield_and_domino.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
