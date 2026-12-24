#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""t3_tox_exempt_5y.py — Blind Spot 3: TOX_EXEMPT_RE unification across 1to2 / 2to3 / s_high."""
from __future__ import annotations

import datetime as dt_mod
import pickle
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_w1 as cw  # noqa: E402

TOX_1TO2_RAW = re.compile(r"(?:减持计划|股东减持|减持股份|立案调查|收到立案|立案告知书|退市风险|违法违规|业绩预亏|预亏)")
TOX_23_HIGH_RAW = re.compile(r"(?:减持计划|股东减持|减持股份|立案调查|收到立案|立案告知书|退市风险|违法违规|终止上市)")
STRICT_JC_EXEMPT_RE = re.compile(r"(?:不减持|承诺不减持|不再减持|终止减持|提前终止减持|终止.*减持|减持.*(?:完成|结果|完毕|届满)|实施完毕|期满)")
NARROW_EXEMPT_RE = re.compile(r"(?:不减持|承诺不减持|终止减持|提前终止减持|终止.*减持|不再减持|减持.*(?:完成|结果|完毕|届满|终止)|实施完毕|取消|撤销|解除|不予|回复|回函|期满)")
FULL_EXEMPT_RE = re.compile(r"(?:不减持|承诺不减持|终止减持|提前终止减持|减持.*(?:完成|结果|完毕)|实施完毕|回复|回函|取消|撤销|解除|不予|股票交易风险提示|业绩预告|资产减值|商誉减值|计提减值)")
P12_PQ = cw.SIM / "backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base/pool_1to2_master_pit.parquet"


def load_notices(codes: set[str], min_dt: str, max_dt: str) -> dict[str, list[tuple[str, str]]]:
    by_c: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()
    lo_s, hi_s = f"{min_dt} 00:00:00", f"{max_dt} 09:25:00"
    if cw.TOX_PQ.exists():
        tb = pq.read_table(cw.TOX_PQ, columns=["sec_code", "pub_datetime_cst", "title"]).to_pandas()
        tb["c6"] = tb["sec_code"].astype(str).str[:6].str.zfill(6)
        tb = tb[tb["c6"].isin(codes)]
        tb["pdt"] = tb["pub_datetime_cst"].astype(str).str[:19]
        tb = tb[(tb["pdt"] >= lo_s) & (tb["pdt"] <= hi_s)]
        for r in tb.itertuples(index=False):
            ti = str(r.title or "").strip()
            k = (r.c6, r.pdt[:10], ti[:60])
            if k not in seen:
                seen.add(k)
                by_c[r.c6].append((r.pdt, ti))
    if cw.CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{cw.CNINFO_DB}?mode=ro", uri=True)
        try:
            cl = sorted(codes)
            for i in range(0, len(cl), 500):
                ch = cl[i : i + 500]
                ph = ",".join("?" for _ in ch)
                for sc, pdt, ti in con.execute(
                    f"SELECT sec_code, pub_datetime_cst, title FROM notices WHERE sec_code IN ({ph}) AND pub_datetime_cst >= ? AND pub_datetime_cst <= ?",
                    (*ch, lo_s, hi_s),
                ).fetchall():
                    c6, ps, ts = str(sc).strip()[:6].zfill(6), str(pdt or "")[:19], str(ti or "").strip()
                    k = (c6, ps[:10], ts[:60])
                    if k not in seen:
                        seen.add(k)
                        by_c[c6].append((ps, ts))
        finally:
            con.close()
    for c6 in by_c:
        by_c[c6].sort()
    return by_c


def classify(c6: str, bd_s: str, rx: re.Pattern[str], by_c: dict[str, list[tuple[str, str]]]) -> dict[str, Any]:
    bd = dt_mod.date.fromisoformat(bd_s[:10])
    lo90 = f"{(bd - dt_mod.timedelta(days=90)).isoformat()} 00:00:00"
    hi = f"{bd_s[:10]} 09:25:00"
    hits = [(p, t) for p, t in by_c.get(c6, ()) if lo90 <= p < hi and rx.search(t)]
    if not hits:
        return {"raw_hit": 0, "res_jc": 0, "res_nar": 0, "res_full": 0, "rem_full": 0, "titles": ""}
    r_jc = [t for _, t in hits if not STRICT_JC_EXEMPT_RE.search(t)]
    r_nar = [t for _, t in hits if not NARROW_EXEMPT_RE.search(t)]
    r_fl = [t for _, t in hits if not FULL_EXEMPT_RE.search(t)]
    return {
        "raw_hit": 1, "res_jc": int(not r_jc), "res_nar": int(not r_nar), "res_full": int(not r_fl),
        "rem_full": int(bool(r_fl)), "titles": " || ".join(f"[{p[:10]}]{t[:35]}" for p, t in hits[:3]),
    }


def main() -> None:
    ssot = cw.load_ssot()
    hs300 = ssot["hs300_map"]
    p12 = pd.read_parquet(P12_PQ, columns=["buy_date", "exit_date", "code", "name", "net_ret"])
    p12["code6"] = p12["code"].astype(str).str[:6].str.zfill(6)
    p12["buy_date"] = p12["buy_date"].astype(str).str[:10]
    p12["strat"] = "1to2_master703"

    w5_23 = pickle.load(open(cw.SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w5_hard_gates_10cm_low_global/_cache/w5_2to3_pref_cache.pkl", "rb"))
    hc = w5_23["hist_cand"].copy()
    hc["code6"] = hc["code"].astype(str).str.zfill(6)
    r23 = pd.to_numeric(hc["ret_opn_f30"], errors="coerce")
    if r23.abs().median() > 0.5:
        r23 = r23 / 100.0
    sm = w5_23.get("sim_map", {})
    nr23 = [float(sm[(str(r.buy_date)[:10], r.code6)]["net_ret_080"]) if isinstance(sm.get((str(r.buy_date)[:10], r.code6)), dict) and "net_ret_080" in sm[(str(r.buy_date)[:10], r.code6)] else (float(r23.iloc[i]) - 0.008 if pd.notna(r23.iloc[i]) else np.nan) for i, r in enumerate(hc.itertuples(index=False))]
    df23h = pd.DataFrame({"strat": "2to3_all", "buy_date": hc["buy_date"].astype(str).str[:10], "code6": hc["code6"], "name": hc["name"].astype(str), "net_ret": nr23, "stored_tox": hc["has_tox_90d"].fillna(False).astype(int)})
    tf23 = w5_23["df_tf"].copy()
    tf23["code6"] = tf23["c6"].astype(str).str.zfill(6)
    df23t = pd.DataFrame({"strat": "2to3_all", "buy_date": tf23["dt"].astype(str).str[:10], "code6": tf23["code6"], "name": tf23["name"].astype(str), "net_ret": pd.to_numeric(tf23["net_ret_080"], errors="coerce"), "stored_tox": 0})
    df23 = pd.concat([df23h, df23t], ignore_index=True).drop_duplicates(["buy_date", "code6"])

    w4_h = pickle.load(open(cw.SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w4_hard_gates_10cm_midhigh/_cache/w4_shigh_full_pool.pkl", "rb"))
    df_h = pd.DataFrame({"strat": "s_high", "buy_date": w4_h["buy_date"].astype(str).str[:10], "code6": w4_h["code"].astype(str).str.zfill(6), "name": w4_h["name"].astype(str), "net_ret": pd.to_numeric(w4_h["net_ret_080"], errors="coerce"), "stored_tox": w4_h["tox"].fillna(False).astype(int)})

    # Also include ALL SSOT 1to2 + 2to3 + high trades? Good sanity check!
    all_df = pd.concat([p12[["strat", "buy_date", "code6", "name", "net_ret"]].assign(stored_tox=0), df23, df_h], ignore_index=True)
    lo_q = (dt_mod.date.fromisoformat(all_df["buy_date"].min()) - dt_mod.timedelta(days=95)).isoformat()
    by_c = load_notices(set(all_df["code6"]), lo_q, all_df["buy_date"].max())

    det, srows = [], []
    for sn, rx in [("1to2_master703", TOX_1TO2_RAW), ("2to3_all", TOX_23_HIGH_RAW), ("s_high", TOX_23_HIGH_RAW)]:
        ds = all_df[all_df["strat"] == sn].copy()
        res = [classify(r.code6, r.buy_date, rx, by_c) for r in ds.itertuples(index=False)]
        ds = pd.concat([ds.reset_index(drop=True), pd.DataFrame(res)], axis=1)
        det.append(ds)
        print(f"{sn}: n={len(ds)} raw_hit={ds['raw_hit'].sum()} stored_tox={ds['stored_tox'].sum()} res_jc={ds['res_jc'].sum()} res_nar={ds['res_nar'].sum()} res_full={ds['res_full'].sum()}")
        for tag, mk in [("RAW", ds["raw_hit"] == 1), ("RES_JC", ds["res_jc"] == 1), ("RES_NAR", ds["res_nar"] == 1), ("RES_FULL", ds["res_full"] == 1), ("STILL_FULL", ds["rem_full"] == 1)]:
            sub = ds[mk]
            for wn, lo, hi in cw.WINDOWS:
                m = cw.calc_d15_metrics(sub, hs300, score_col=None, win_lo=lo, win_hi=hi)
                if m["n"] > 0:
                    srows.append({"strat": sn, "bucket": tag, "window": wn, **m})

    df_det = pd.concat(det, ignore_index=True)
    df_sum = pd.DataFrame(srows)
    df_det.to_csv(cw.OUT_DIR / "t3_tox_exempt_detail.csv", index=False)
    df_sum.to_csv(cw.OUT_DIR / "t3_tox_exempt_d15.csv", index=False)
    print(df_sum[df_sum["bucket"].isin(["RAW", "RES_JC", "RES_NAR", "RES_FULL", "STILL_FULL"])][["strat", "bucket", "window", "n", "wr_pct", "mean_pct", "med_pct", "ss_comp_pct", "ss_excess_hs300_pct"]].to_string(index=False))

    # Show ALL rescued strict_jc cases (pure 不减持/终止/完成)
    rj = df_det[df_det["res_jc"] == 1]
    print(f"\nALL RESCUED_JC ({len(rj)}):")
    if len(rj):
        print(rj[["strat", "buy_date", "code6", "name", "net_ret", "stored_tox", "titles"]].to_string(index=False))
    # Cross-check w5 global_tox_90d_dissection.csv summary
    wt = cw.SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w5_hard_gates_10cm_low_global/global_tox_90d_dissection.csv"
    if wt.exists():
        gt = pd.read_csv(wt)
        print("W5_GLOBAL_TOX_REF:")
        print(gt[(gt["window"] == "5Y") & (gt["strategy"].isin(["s_2to3_core_tox", "s_high_tox", "MOTHER_10cm_zt_tox"])) & (gt["tox_bucket"].isin(["ALL_TOX", "A_True_Toxic", "NON_EVIL_ALL"]))][["strategy", "tox_bucket", "n", "wr80%", "avg80%"]].to_string(index=False))


if __name__ == "__main__":
    main()
