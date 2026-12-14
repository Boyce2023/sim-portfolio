#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_verify_reg_20cm.py — 5-period + turnover verification for mined F004..F039 20cm & F061/F066/F075 clues."""
from __future__ import annotations

import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd

from _miner_common import PERIODS_5, SIM, eval_dew_spread_5seg
from _verify_auth_g23_helpers import eval_picked_5seg

W2B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
G14_DIR = SIM / "backtests_astock/rd_authenticity_5y_20261214/gate1_4"
for _p in (W2B_DIR, G14_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _g_common import SFC_PQ  # noqa: E402
from step3_gate23_20cm_and_gate4 import _eval_20cm_leg  # noqa: E402


def verify_reg_20cm(by_s: dict[str, list[dict[str, Any]]], mods: dict[str, Any], lu: dict, amt_map: dict[str, float]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    keys_20 = [k for k in by_s if k.startswith("5Y_L")]
    if not keys_20:
        return out
    pack = pickle.load(open(W2B_DIR / "_cache_w2b.pkl", "rb"))
    sfc_m = pd.read_parquet(SFC_PQ, columns=["date", "code6", "margin_elig"])
    sfc_m["date"] = sfc_m["date"].astype(str).str[:10]
    sfc_m["code6"] = sfc_m["code6"].astype(str).str.zfill(6)

    l4 = pack["l4"].copy().reset_index(drop=True)
    l4["sd"] = l4["sig_date"].astype(str).str[:10]
    l4["c6s"] = l4["c6"].astype(str).str.zfill(6)
    l4 = l4.merge(sfc_m, left_on=["sd", "c6s"], right_on=["date", "code6"], how="left")
    km_l4_f061 = (
        (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
        & l4["margin_elig"].fillna(False).to_numpy(bool)
        & (l4["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
        & (l4["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3)
    )
    sr, yz = l4["prev_seal_ratio"].to_numpy(float), l4["mkt20_yz0925"].to_numpy(float)
    d_s45 = ((np.where(sr < 0.10, 0.0, np.interp(sr, [0.10, 0.15], [-2.5, -5.0])) - np.where(sr >= 0.10, -5.0, 0.0))
             + (np.where(yz == 1.0, -3.0, np.where(yz >= 2.0, -5.0, 0.0)) - np.where(yz >= 1.0, -5.0, 0.0))) / 6.324420882616706 * 10.0
    sc_l4 = l4["old_score_uni"].to_numpy(float) + d_s45

    l1 = pack["l1"].copy().reset_index(drop=True)
    km_l1 = ((l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool)
             & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)
             & (l1["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0))
    sc_l1 = l1["old_score_uni"].to_numpy(float)

    for k20, lnm, df_l, sc0, km0 in [
        ("5Y_L4", "L4_F061_S45", l4, sc_l4, km_l4_f061),
        ("5Y_L1", "L1", l1, sc_l1, km_l1),
    ]:
        if k20 not in by_s:
            continue
        _, b_pk = _eval_20cm_leg(lnm, "BASE", "00_BASE", df_l, sc0, km0, pack, None)
        for c in by_s[k20]:
            m = mods[c["fid"]]
            dlt = dict(m.make_deltas_20cm(k20.replace("5Y_", ""), df_l, lu))[c["variant"]]
            _, v_pk = _eval_20cm_leg(lnm, c["factor"], c["variant"], df_l, sc0 + dlt, km0, pack, b_pk)
            out.append({**c, "g23_5seg": eval_picked_5seg(b_pk, v_pk, amt_map, "dt", "c6", "net_ret")})
    return out


def verify_f061_f075_diffs(amt_map: dict[str, float]) -> list[dict[str, Any]]:
    """Summarize exact 5-period + >=1.3T trade diffs for F061_GATE5 (L2_S34_inst5d_hard) & F075 anchor."""
    specs = [
        ("F061_S2", "L2_S34_inst5d_hard", SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace/stage2_line2_trade_diffs.csv", "ret80%"),
        ("F075", "G14_2to3_auth_nf_pen10", SIM / "backtests_astock/rd_authenticity_5y_20261214/gate5_critic/gate5_authenticity_trade_diffs.csv", "ret80%"),
    ]
    out: list[dict[str, Any]] = []
    for fid, tag, p, rcol in specs:
        df = pd.read_csv(p)
        sub = df[df["tag"] == tag].copy()
        sub["buy_date"] = sub["buy_date"].astype(str).str[:10]
        sub["amt_t1"] = sub["buy_date"].map(amt_map)
        segs: dict[str, Any] = {}
        for nm, lo, hi in PERIODS_5:
            s = sub[(sub["buy_date"] >= lo) & (sub["buy_date"] <= hi)]
            segs[nm] = _diff_stats(s, rcol)
        segs["AMT_LT_13T"] = _diff_stats(sub[sub["amt_t1"] < 13000.0], rcol)
        segs["AMT_GE_13T"] = _diff_stats(sub[sub["amt_t1"] >= 13000.0], rcol)
        out.append({"fid": fid, "tag": tag, "diffs_5seg": segs})
    return out


def _diff_stats(s: pd.DataFrame, rcol: str) -> dict[str, Any]:
    drp = s[s["kind"] == "DROP"][rcol].to_numpy(float)
    add = s[s["kind"].isin(["ADD", "SWAP", "UNLOCK", "CASCADE"])][rcol].to_numpy(float)
    return {
        "drop_n": int(len(drp)), "drop_avg": round(float(np.mean(drp)), 2) if len(drp) else None,
        "add_n": int(len(add)), "add_avg": round(float(np.mean(add)), 2) if len(add) else None,
    }
