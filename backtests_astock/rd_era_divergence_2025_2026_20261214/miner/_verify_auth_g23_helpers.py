#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_verify_auth_g23_helpers.py — 5-period + turnover-regime single-slot trade comparator."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from _miner_common import PERIODS_5


def eval_picked_5seg(
    b_pk: pd.DataFrame, v_pk: pd.DataFrame, amt_map: dict[str, float],
    dt_col: str = "dt", c6_col: str = "c6", ret_col: str = "net_ret_080",
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    b_dts = b_pk[dt_col].astype(str).str[:10] if not b_pk.empty else pd.Series([], dtype=str)
    v_dts = v_pk[dt_col].astype(str).str[:10] if not v_pk.empty else pd.Series([], dtype=str)
    b_amt = b_dts.map(amt_map).to_numpy(float) if not b_pk.empty else np.array([])
    v_amt = v_dts.map(amt_map).to_numpy(float) if not v_pk.empty else np.array([])

    segs = [(nm, (b_dts >= lo) & (b_dts <= hi), (v_dts >= lo) & (v_dts <= hi)) for nm, lo, hi in PERIODS_5]
    segs.extend([
        ("AMT_LT_13T", np.isfinite(b_amt) & (b_amt < 13000.0), np.isfinite(v_amt) & (v_amt < 13000.0)),
        ("AMT_GE_13T", np.isfinite(b_amt) & (b_amt >= 13000.0), np.isfinite(v_amt) & (v_amt >= 13000.0)),
    ])
    for snm, bm, vm in segs:
        bs = b_pk.loc[bm] if not b_pk.empty else b_pk
        vs = v_pk.loc[vm] if not v_pk.empty else v_pk
        nb = float(np.prod(1.0 + bs[ret_col].to_numpy(float))) if not bs.empty else 1.0
        nv = float(np.prod(1.0 + vs[ret_col].to_numpy(float))) if not vs.empty else 1.0
        bk = {(str(r[0])[:10], str(r[1]).zfill(6)): float(r[2]) for r in bs[[dt_col, c6_col, ret_col]].itertuples(index=False)} if not bs.empty else {}
        vk = {(str(r[0])[:10], str(r[1]).zfill(6)): float(r[2]) for r in vs[[dt_col, c6_col, ret_col]].itertuples(index=False)} if not vs.empty else {}
        drp = [bk[k] for k in bk if k not in vk]
        add = [vk[k] for k in vk if k not in bk]
        dn_pct = (nv / max(nb, 1e-8) - 1.0) * 100.0
        st1_pct = dn_pct
        if dn_pct > 0 and add and max(add) > 0:
            st1_pct = ((nv / (1.0 + max(add))) / max(nb, 1e-8) - 1.0) * 100.0
        elif dn_pct < 0 and drp and max(drp) > 0:
            st1_pct = (nv / max(nb / (1.0 + max(drp)), 1e-8) - 1.0) * 100.0
        out[snm] = {
            "b_n": len(bs), "v_n": len(vs), "b_nav": round(nb, 2), "v_nav": round(nv, 2),
            "d_nav_pct": round(dn_pct, 2), "st1_d_nav_pct": round(st1_pct, 2),
            "drop_n": len(drp), "add_n": len(add),
            "drop_avg": round(float(np.mean(drp) * 100.0), 2) if drp else None,
            "add_avg": round(float(np.mean(add) * 100.0), 2) if add else None,
        }
    return out
