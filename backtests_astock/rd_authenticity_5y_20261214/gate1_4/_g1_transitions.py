#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_g1_transitions.py — Build unbiased 5Y Table 1 board transitions (2021-01-04..2026-12-11) with Simple2+DT exit."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from _t1_common import FEE_80, FEE_120, load_csi300, load_sfc_panel


def build_unbiased_transitions(auth_lu: dict[tuple[str, str], np.ndarray], f_cols: list[str], key_on: str = "buy_date") -> pd.DataFrame:
    """Build strict PIT buyable board transitions (2021-01-04..2026-12-11), Simple2 exit with DT deferral."""
    sfc = load_sfc_panel()
    _, _, c3_ret = load_csi300()
    c3_dts = sorted(c3_ret.keys())
    prev_c3 = {c3_dts[i]: c3_dts[i - 1] for i in range(1, len(c3_dts))}
    z_vec = np.full(len(f_cols), np.nan, dtype=np.float32)

    recs: list[dict[str, Any]] = []
    for c6, g in sfc.groupby("code6", sort=False):
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        if not is_zt.any():
            continue
        dts = g["date"].tolist()
        is_20 = (g["mkt"].iloc[0] == "20cm")
        op_lim = 0.195 if is_20 else 0.095
        is_st = g["is_st"].fillna(False).to_numpy(bool)
        ldays = g["listed_days"].fillna(0).to_numpy(int)
        op, cl = g["open"].to_numpy(float), g["close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        op_r = g["open_ret"].fillna(0.0).to_numpy(float)
        amt = g["amt_yi"].fillna(0.0).to_numpy(float)
        is_yz = g["is_yizi"].fillna(False).to_numpy(bool)
        is_dt = g["is_dt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)
        n = len(dts)

        for i in range(1, n - 1):
            s = i - 1
            k = int(stk[s])
            if (not is_zt[s]) or k < 1:
                continue
            sd, bd = dts[s], dts[i]
            if bd < "2021-01-04" or is_st[s] or is_st[i] or ldays[s] <= 20:
                continue
            if op[i] <= 0 or cl[i] <= 0 or amt[i] <= 0 or (is_yz[i] and is_zt[i]) or op_r[i] >= op_lim:
                continue
            ao_i = ac[i] * (op[i] / cl[i])
            if not (ao_i > 0):
                continue
            ex_i = i + 1
            if is_zt[i]:
                while ex_i < n - 1 and is_zt[ex_i]:
                    ex_i += 1
            dt_def = False
            while ex_i < n - 1 and is_dt[ex_i]:
                dt_def = True
                ex_i += 1
                if not (is_yz[ex_i] and is_dt[ex_i]):
                    break
            sp = (ac[ex_i] * (op[ex_i] / cl[ex_i])) if (dt_def and op[ex_i] > 0 and cl[ex_i] > 0) else ac[ex_i]
            if not (sp > 0):
                continue
            gross = sp / ao_i
            r80, r120 = gross * (1.0 - FEE_80) - 1.0, gross * (1.0 - FEE_120) - 1.0
            if not np.isfinite(r80):
                continue
            d0 = i - k - 1
            b_grp = ("20cm_1B" if k == 1 else "20cm_2B+") if is_20 else (
                "10cm_1B->2B" if k == 1 else ("10cm_2B->3B" if k == 2 else ("10cm_3B->4B" if k == 3 else "10cm_4B+"))
            )
            kd = bd if key_on == "buy_date" else sd
            fv = auth_lu.get((kd, c6), z_vec)
            row = {
                "sig_date": sd, "buy_date": bd, "exit_date": dts[ex_i], "code6": c6,
                "grp": b_grp, "k": k, "is_20": is_20, "d0_prev_zt": bool(d0 > 0 and is_zt[d0 - 1]),
                "t1_amt_yi": float(amt[s]), "open_ret": float(op_r[i]), "b_zt": bool(is_zt[i]),
                "net_ret_080": float(r80), "net_ret_120": float(r120),
                "d0_c3_ret": float(c3_ret.get(prev_c3.get(bd, ""), 0.0)),
            }
            for idx_c, c in enumerate(f_cols):
                row[c] = float(fv[idx_c])
            recs.append(row)
    return pd.DataFrame(recs)
