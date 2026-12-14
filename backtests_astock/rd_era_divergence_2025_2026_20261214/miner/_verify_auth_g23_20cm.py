#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_verify_auth_g23_20cm.py — 5-period + turnover-regime verification for mined AUTH_G23 20cm clues."""
from __future__ import annotations

import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd

from _miner_common import SIM
from _verify_auth_g23_helpers import eval_picked_5seg

G14_DIR = SIM / "backtests_astock/rd_authenticity_5y_20261214/gate1_4"
W2B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
for _p in (G14_DIR, W2B_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _g_common import SFC_PQ  # noqa: E402
from _g23_10cm_a import _attach_mat  # noqa: E402
from _g23_helpers import make_variant_specs  # noqa: E402
from step3_gate23_20cm_and_gate4 import _eval_20cm_leg  # noqa: E402


def verify_auth_20cm(
    clues: list[dict[str, Any]], lu: dict, f_cols: list[str], f_meta: dict, strong_lu: dict, amt_map: dict[str, float]
) -> list[dict[str, Any]]:
    fidx = {c: i for i, c in enumerate(f_cols)}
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

    by_l: dict[str, list[dict[str, Any]]] = {}
    for c in clues:
        by_l.setdefault(c["strategy"], []).append(c)
    out: list[dict[str, Any]] = []
    for lnm, df_l, sc0, km0 in [("L4_F061_S45", l4, sc_l4, km_l4), ("L2_C2", l2, sc_l2, km_l2), ("L1", l1, sc_l1, km_l1)]:
        if lnm not in by_l:
            continue
        ml, sm = _attach_mat(df_l, "dt", "c6", lu, len(f_cols), strong_lu, "sig_date")
        _, b_pk = _eval_20cm_leg(lnm, "BASE", "00_BASE", df_l, sc0, km0, pack, None)
        for c in by_l[lnm]:
            fi = fidx[c["factor"]]
            ib, ineg, irk = f_meta[c["factor"]]
            sp_m = {nm: (d_, mk_) for nm, d_, mk_ in make_variant_specs(ml[:, fi], ib, ineg, sm, True, irk)}
            dlt, mk = sp_m[c["variant"]]
            km_u = km0 if mk is None else (km0 & mk)
            _, v_pk = _eval_20cm_leg(lnm, c["factor"], c["variant"], df_l, sc0 + dlt, km_u, pack, b_pk)
            out.append({**c, "g23_5seg": eval_picked_5seg(b_pk, v_pk, amt_map, "dt", "c6", "net_ret")})
    return out
