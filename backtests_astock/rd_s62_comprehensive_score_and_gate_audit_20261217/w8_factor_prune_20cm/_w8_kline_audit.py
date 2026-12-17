#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w8_kline_audit.py — Independent raw K-line & 5m exit spot-check for W8."""
from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq

from _w8_common import SFC_PQ, ret80_to_120
import _w8_builders as wb
import _w8_pit_stores as ps
import _yf_data_lib as ydl
import _sim_eval_lib as sel

TARGETS = [
    ("l4", "2025-05-29", "300804", "L4_F01_drop"),
    ("l4", "2026-06-08", "300353", "L4_F01_F03_drop"),
    ("l4", "2026-06-09", "300197", "L4_F01_F03_add"),
    ("l4", "2024-08-27", "301326", "L4_F01_F03_IS_drop"),
    ("l4", "2025-02-26", "688343", "L4_F01_F06_drop"),
    ("l4", "2026-05-22", "688055", "L4_F08_drop"),
    ("l2", "2026-04-30", "300209", "L2_dQuad1_drop"),
    ("l2", "2026-06-10", "688596", "L2_F03_cascade_drop"),
    ("l2", "2023-03-23", "300308", "L2_dQuad1_IS_add"),
    ("l2", "2023-03-22", "300291", "L2_dQuad1_IS_drop"),
    ("l1", "2026-04-02", "301312", "L1_dP1_drop"),
    ("l1", "2025-09-02", "300324", "L1_dP1_dP2_add"),
    ("l1", "2023-05-05", "300654", "L1_dP2_IS_add"),
    ("l1", "2022-01-21", "300584", "L1_F01_F03_IS_add"),
]


def run_kline_spotcheck(df4: pd.DataFrame, df2: pd.DataFrame, df1: pd.DataFrame) -> pd.DataFrame:
    pmap = {"l4": df4, "l2": df2, "l1": df1}
    codes = sorted({c for _, _, c, _ in TARGETS})
    sf = pq.read_table(SFC_PQ, columns=["date", "code6", "name", "open", "close", "pre_close", "qfq_factor", "is_zt", "is_dt"],
                       filters=[("code6", "in", codes), ("date", ">=", "2021-01-01"), ("date", "<=", "2026-12-16")]).to_pandas()
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    kmap = {(r.date, r.code6): r for r in sf.itertuples(index=False)}

    stores = ps.load_all_stores("2026-12-14")
    d20, mr, si = wb.build_d20_exit_assets(stores, set(codes), max_dt="2026-12-14")
    rows = []
    for leg, bd, c6, tag in TARGETS:
        sub = pmap[leg]
        r = sub[(sub["buy_date"] == bd) & (sub["code6"] == c6)].iloc[0]
        ed, ehh = str(r["exit_date"])[:10], int(r["exit_hhmm"])
        kb, ke = kmap[(bd, c6)], kmap[(ed, c6)]
        op_raw = float(kb.open) / float(kb.pre_close) - 1.0
        buy_ao = float(kb.open) * float(kb.qfq_factor)
        if ehh == 1500:
            re_80 = (float(ke.close) * float(ke.qfq_factor)) / buy_ao * 0.992 - 1.0
            src = "SFC_close*qfq"
        elif ehh == 925:
            re_80 = (float(ke.open) * float(ke.qfq_factor)) / buy_ao * 0.992 - 1.0
            src = "SFC_open*qfq"
        else:
            dc = d20[c6]
            ex = ydl.sim_v11_4branch_exact(dc, bd, mr, si, c6, fee=0.0080) if (leg == "l4" or -0.10 <= float(r["open_ret"]) <= -0.03) else sel.sim_20cm_exit(dc, bd, mode="simple2", fee=0.0080, entry_type="open")
            re_80 = float(ex["net_ret"])
            src = f"5m_bar@{ehh}"
        re_120 = float(ret80_to_120(re_80))
        err80 = abs(re_80 - float(r["net_ret"]))
        err120 = abs(re_120 - float(r["net_ret_120"]))
        err_op = abs(op_raw - float(r["open_ret"]))
        rows.append({
            "tag": tag, "leg": leg, "buy_date": bd, "code6": c6, "name": str(kb.name),
            "open_ret_sfc%": round(op_raw * 100, 3), "exit_date": ed, "exit_hhmm": ehh, "src": src,
            "stored_80%": round(float(r["net_ret"]) * 100, 4), "recalc_80%": round(re_80 * 100, 4),
            "stored_120%": round(float(r["net_ret_120"]) * 100, 4), "recalc_120%": round(re_120 * 100, 4),
            "max_err": max(err80, err120, err_op),
        })
    return pd.DataFrame(rows)
