#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_sensitivity_diag.py — Targeted sensitivity & root-cause check for P01..P05."""
from __future__ import annotations

import os
import sys
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _pb_data import ERAS, IGNORE_PLATES, KPL_JSONL, load_csi300, load_sfc_packed  # noqa: E402
from _pb_eval import eval_d15_horizon, sim_trade_exits  # noqa: E402


def main() -> None:
    c3_px, d2prev, _ = load_csi300()
    packed, cal_all = load_sfc_packed()

    # Load real_free_mcap_yi and intraday_ret from SFC for P01/P05a sensitivity
    extra = pd.read_parquet(
        Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"),
        columns=["date", "code6", "real_free_mcap_yi", "intraday_ret"],
    )
    extra["date"] = extra["date"].astype(str).str[:10]
    extra["code6"] = extra["code6"].astype(str).str.zfill(6)
    ex_lu = {(d, c): (float(m), float(ir)) for d, c, m, ir in zip(extra["date"], extra["code6"], extra["real_free_mcap_yi"].fillna(0.0), extra["intraday_ret"].fillna(0.0))}

    # 1. P01 sensitivity: (a) 20cm h60brk ranking by amt/amt20 vs ret_t1 vs open_ret; (b) capacity dragon amt>=20 & mcap>=60 & vol>=1.5x; (c) D5 horizon
    p01_rows = []
    for c6, d in packed.items():
        dts, n = d["dts"], len(d["dts"])
        if n < 65:
            continue
        for i in range(60, n - 5):
            bd = dts[i]
            if bd < "2021-02-01" or bd > "2026-12-03":
                continue
            s = i - 1
            if d["is_st"][s] or d["is_st"][i] or d["ldays"][s] <= 60:
                continue
            if not (d["amt"][s] >= 10.0 and d["zt20"][s] >= 1 and d["stk"][s] <= 1):
                continue
            c_h60 = np.isfinite(d["prior_ah59"][s]) and (d["ac"][s] > d["prior_ah59"][s])
            c_c20 = np.isfinite(d["max_ac20"][s]) and (d["ac"][s] >= d["max_ac20"][s] - 1e-9)
            if not (c_h60 or c_c20):
                continue
            if not (-0.03 <= d["op_r"][i] <= 0.05):
                continue
            tr = sim_trade_exits(d, i)
            if tr is None:
                continue
            mcap, _ = ex_lu.get((dts[s], c6), (0.0, 0.0))
            vr20 = d["amt"][s] / max(d["amt20"][s], 0.05)
            # D5 close with is_dt defer
            ep5 = min(i + 4, n - 1)
            if d["is_dt"][ep5] and ep5 < n - 1:
                kd = ep5 + 1
                while kd < n - 1 and (d["is_yz"][kd] and d["is_dt"][kd]):
                    kd += 1
                e5_adj = float(d["ao"][kd]) if d["ao"][kd] > 0 else float(d["ac"][kd])
            else:
                e5_adj = float(d["ac"][ep5])
            r80_5 = (e5_adj / float(d["ao"][i])) * (1.0 - 0.0080) - 1.0
            tr.update({
                "c_h60": int(c_h60), "mcap": mcap, "vr20": vr20, "dma20": float(d["dma20"][s]),
                "r80_d5": float(r80_5), "r30_d5": float((e5_adj / float(d["ao"][i])) * 0.997 - 1.0),
                "ed_d5": dts[ep5], "eh_d5": 1500, "neg_op": -float(d["op_r"][i]),
            })
            p01_rows.append(tr)
    df1 = pd.DataFrame(p01_rows)
    sens_rows = []
    for lbl, filt, h, rk in [
        ("P01_20cm_h60_rankAmt", (df1["is_20"] == 1) & (df1["c_h60"] == 1), "zt", "t1_amt_yi"),
        ("P01_20cm_h60_rankVR20", (df1["is_20"] == 1) & (df1["c_h60"] == 1), "zt", "vr20"),
        ("P01_20cm_h60_rankRetT1", (df1["is_20"] == 1) & (df1["c_h60"] == 1), "zt", "t1_ret"),
        ("P01_20cm_h60_D5", (df1["is_20"] == 1) & (df1["c_h60"] == 1), "d5", "t1_amt_yi"),
        ("P01_CAP20_mcap60_vr15_D2", (df1["t1_amt_yi"] >= 20) & (df1["mcap"] >= 60) & (df1["vr20"] >= 1.5), "d2", "t1_amt_yi"),
        ("P01_CAP20_mcap60_vr15_D5", (df1["t1_amt_yi"] >= 20) & (df1["mcap"] >= 60) & (df1["vr20"] >= 1.5), "d5", "t1_amt_yi"),
    ]:
        for r in eval_d15_horizon(df1[filt], h, cal_all, c3_px, d2prev, rank_col=rk):
            if r["era"] != "5Y_ALL":
                sens_rows.append({"test": lbl, **r})

    # 2. P05b sensitivity: ds_last == 1 vs ds_last in [2,5]; op in [-7,-3) vs [-3,+3]
    p05b_rows = []
    for c6, d in packed.items():
        dts, n = d["dts"], len(d["dts"])
        if not d["is_20"] or n < 25:
            continue
        for i in range(21, n - 1):
            bd = dts[i]
            if bd < "2021-02-01" or bd > "2026-12-03":
                continue
            s = i - 1
            if d["is_st"][s] or d["is_st"][i] or d["ldays"][s] <= 20:
                continue
            if d["zt20"][s] >= 2 and (not d["is_zt"][s]) and (1 <= d["ds_last"][s] <= 5) and (-0.07 <= d["op_r"][i] <= 0.03):
                tr = sim_trade_exits(d, i)
                if tr is not None:
                    tr["ds"] = int(d["ds_last"][s])
                    p05b_rows.append(tr)
    df5b = pd.DataFrame(p05b_rows)
    for lbl, filt in [
        ("P05b_ds1_only_op[-7,+3]", df5b["ds"] == 1),
        ("P05b_ds2_5_op[-7,+3]", df5b["ds"] >= 2),
        ("P05b_ds1_5_op[-7,-3)", df5b["open_ret"] < -0.03),
        ("P05b_ds1_5_op[-3,+3]", df5b["open_ret"] >= -0.03),
    ]:
        for r in eval_d15_horizon(df5b[filt], "d2", cal_all, c3_px, d2prev):
            if r["era"] != "5Y_ALL":
                sens_rows.append({"test": lbl, **r})

    # 3. P03 W5 tight recent KPL link (<=5d) & first day leader==4B
    kpl_rec = []
    with KPL_JSONL.open() as f:
        for ln in f:
            if not ln.strip(): continue
            o = json.loads(ln)
            d = str(o["date"])[:10]
            if d > "2026-12-03": continue
            m = defaultdict(set)
            for pl in o.get("plates", []):
                pn = str(pl.get("plate","")).strip()
                if pn in IGNORE_PLATES or "," in pn: continue
                for st in pl.get("stocks", []):
                    m[pn].add(str(st[0])[:6].zfill(6))
            kpl_rec.append((d, m))
    kpl_rec.sort(key=lambda x: x[0])
    w5 = deque()
    c5 = defaultdict(lambda: defaultdict(int))
    prev_map = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    by_dt_l4 = defaultdict(set)
    for c6, d in packed.items():
        for j, dt in enumerate(d["dts"]):
            if d["is_zt"][j] and (not d["is_st"][j]) and d["ldays"][j] > 20 and d["stk"][j] >= 4:
                by_dt_l4[dt].add(c6)
    p03_w5_sig = {}
    for d, m in kpl_rec:
        w5.append(m)
        for th, cs in m.items():
            for c in cs: c5[th][c] += 1
        if len(w5) > 5:
            old = w5.popleft()
            for th, cs in old.items():
                for c in cs:
                    c5[th][c] -= 1
                    if c5[th][c] <= 0: del c5[th][c]
        l4 = by_dt_l4.get(d, set())
        if l4 and "2021-01-25" <= d <= "2026-12-03":
            foll = set()
            for th, cs in m.items():
                if cs & l4:
                    foll.update(k for k in c5[th] if k not in l4)
            if foll: p03_w5_sig[d] = foll
    r3a, r3b = [], []
    for bd in cal_all:
        if bd < "2021-02-01" or bd > "2026-12-03": continue
        foll = p03_w5_sig.get(prev_map.get(bd, ""))
        if not foll: continue
        for c6 in foll:
            d = packed.get(c6)
            if d is None or bd not in d["d2i"]: continue
            i = d["d2i"][bd]; s = i - 1
            if i <= 0 or d["is_st"][s] or d["is_st"][i] or d["ldays"][s] <= 20: continue
            if (not d["is_20"]) and d["amt"][s] >= 10.0 and d["stk"][s] == 0 and (-0.05 <= d["ret"][s] <= 0.05) and (-0.05 <= d["op_r"][i] <= 0.03):
                tr = sim_trade_exits(d, i)
                if tr: r3a.append(tr)
            if d["is_20"] and d["amt"][s] >= 3.0 and d["stk"][s] <= 1 and (-0.05 <= d["op_r"][i] <= 0.03):
                tr = sim_trade_exits(d, i)
                if tr: r3b.append(tr)
    for lbl, dfx in [("P03a_10cm_W5_dip", pd.DataFrame(r3a)), ("P03b_20cm_W5_dip", pd.DataFrame(r3b))]:
        for r in eval_d15_horizon(dfx, "d2", cal_all, c3_px, d2prev):
            if r["era"] != "5Y_ALL":
                sens_rows.append({"test": lbl, **r})

    out = pd.DataFrame(sens_rows)
    out.to_csv(CUR / "sensitivity_diag.csv", index=False)
    cols = ["test", "horizon", "era", "n_raw", "days", "wr%", "raw_avg%", "dew_avg%", "plr", "bl7%", "n_slot", "nav80x", "ex3_80x", "mdd80%"]
    print(out[cols].to_string(index=False))


if __name__ == "__main__":
    main()
