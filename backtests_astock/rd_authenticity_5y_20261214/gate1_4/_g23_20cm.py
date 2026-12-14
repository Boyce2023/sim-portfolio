#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_g23_20cm.py — Gate 2+3 true score-table injection on S4.5 20cm L4_F061_S45, L2_C2, and L1 (w/ T9 bare check)."""
from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pandas as pd

from _g_common import SFC_PQ, W2B_DIR
from _g23_10cm_a import _attach_mat
from _g23_helpers import extract_marginal_rows, judge_ladder_gate23, make_variant_specs
from step3_gate23_20cm_and_gate4 import _add_20cm_plr, _eval_20cm_leg


def run_20cm(
    lu: dict, f_cols: list[str], f_meta: dict[str, tuple[bool, bool]], strong_lu: dict, key_on: str = "buy_date",
) -> tuple[list[dict], list[dict], list[dict], dict[str, pd.DataFrame]]:
    pack = pickle.load(open(W2B_DIR / "_cache_w2b.pkl", "rb"))
    sfc_m = pd.read_parquet(SFC_PQ, columns=["date", "code6", "margin_elig"])
    sfc_m["date"] = sfc_m["date"].astype(str).str[:10]
    sfc_m["code6"] = sfc_m["code6"].astype(str).str.zfill(6)

    l4 = pack["l4"].copy().reset_index(drop=True)
    l4["sd"] = l4["sig_date"].astype(str).str[:10]
    l4["c6s"] = l4["c6"].astype(str).str.zfill(6)
    l4 = l4.merge(sfc_m, left_on=["sd", "c6s"], right_on=["date", "code6"], how="left")
    km_l4 = (
        (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
        & l4["margin_elig"].fillna(False).to_numpy(bool)
        & (l4["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
        & (l4["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3)
    )
    sr, yz = l4["prev_seal_ratio"].to_numpy(float), l4["mkt20_yz0925"].to_numpy(float)
    d_s45 = ((np.where(sr < 0.10, 0.0, np.interp(sr, [0.10, 0.15], [-2.5, -5.0])) - np.where(sr >= 0.10, -5.0, 0.0))
             + (np.where(yz == 1.0, -3.0, np.where(yz >= 2.0, -5.0, 0.0)) - np.where(yz >= 1.0, -5.0, 0.0))) / 6.324420882616706 * 10.0
    sc_l4 = l4["old_score_uni"].to_numpy(float) + d_s45

    l2 = pack["l2"].copy().reset_index(drop=True)
    sc2_0 = l2["old_score_uni"].to_numpy(float)
    sc_l2 = np.where((l2["hn_chg_pct"].fillna(0).to_numpy(float) >= 10.0) | (l2["brok_orgs90"].fillna(0).to_numpy(float) >= 2.0),
                     np.where(sc2_0 >= 70.0, np.maximum(70.01, sc2_0 - 5.0), sc2_0 - 5.0), sc2_0)
    km_l2 = (l2["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0)

    l1 = pack["l1"].copy().reset_index(drop=True)
    km_l1 = ((l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool)
             & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)
             & (l1["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0))
    sc_l1 = l1["old_score_uni"].to_numpy(float)

    dt_col = "dt" if key_on == "buy_date" else "sig_date"
    rows, verdicts, mtrades = [], [], []
    leg_dfs = {"L4_F061_S45": l4, "L2_C2": l2, "L1": l1}

    for leg_nm, df_l, sc0, km0 in [("L4_F061_S45", l4, sc_l4, km_l4), ("L2_C2", l2, sc_l2, km_l2), ("L1", l1, sc_l1, km_l1)]:
        ml, sm = _attach_mat(df_l, dt_col, "c6", lu, len(f_cols), strong_lu, "sig_date")
        b_row, b_pk = _eval_20cm_leg(leg_nm, "BASE", "00_BASE", df_l, sc0, km0, pack, None)
        _add_20cm_plr(b_row, b_pk)
        rows.append(b_row)
        if leg_nm == "L1":
            for tb in (68.0, 67.0, 65.0, 62.0):
                tr, tpk = _eval_20cm_leg("L1", "BARE_THR_BASE", f"THR_{tb:.0f}", df_l, sc0, km0, pack, b_pk, thr=tb)
                _add_20cm_plr(tr, tpk)
                rows.append(tr)
        for fi, fn in enumerate(f_cols):
            ib, ineg, irk = f_meta[fn]
            f_rows = [b_row]
            for nm, dlt, mk in make_variant_specs(ml[:, fi], ib, ineg, sm, True, irk):
                km_u = km0 if mk is None else (km0 & mk)
                r, pk = _eval_20cm_leg(leg_nm, fn, nm, df_l, sc0 + dlt, km_u, pack, b_pk)
                _add_20cm_plr(r, pk)
                f_rows.append(r)
                if r["drop_n"] + r["add_n"] > 0 and nm in ("POS_+5", "POS_+8", "REV_-5", "ALT_PEN_FAKE_-5", "ALT_VETO_FAKE", "ALT_STRONG_VETO"):
                    mtrades.extend(extract_marginal_rows(leg_nm, fn, nm, b_pk, pk, "dt", "c6", "name", "net_ret"))
            rows.extend(f_rows[1:])
            verdicts.append({"strategy": leg_nm, "factor": fn, **judge_ladder_gate23(pd.DataFrame(f_rows), "Y21_24_nav80x", "Y2025_nav80x", "OOS_2026_nav80x", "FULL_5Y_nav80x", "FULL_5Y_mdd80%")})
    return rows, verdicts, mtrades, leg_dfs
