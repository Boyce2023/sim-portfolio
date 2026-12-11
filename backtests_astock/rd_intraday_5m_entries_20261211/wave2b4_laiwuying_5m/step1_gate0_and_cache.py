#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_gate0_and_cache.py — Gate 0 hygiene, full S4.5 overlap & causal 5m two-way scan."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w2b4_data as wd  # noqa: E402
import _w2b4_signals as ws  # noqa: E402
import _w2b4_exits_and_eval as we  # noqa: E402


def _compute_s45_full_overlap(m: pd.DataFrame) -> dict[str, Any]:
    if str(wd.JW_DIR) not in sys.path:
        sys.path.insert(0, str(wd.JW_DIR))
    import _jw_assembler as jwa  # noqa: E402
    base = jwa.load_joint_base()
    c5 = {"G_A4_18", "L4_F05_sr", "L4_F08_yz20", "L2_rk_slope", "S34_pos20_50"}
    b2, b3 = jwa.assemble_joint_dfs(base, c5, set(), sh_cb_mode="CB_thresh5_preW1")
    s45 = pd.concat([b2, b3], ignore_index=True)
    eo0_k = set(zip(m.loc[m["is_exit_only"] == 0, "c6"], m.loc[m["is_exit_only"] == 0, "date"]))
    c0_k = set(zip(m.loc[m["C0_AllQueue"], "c6"], m.loc[m["C0_AllQueue"], "date"]))
    all_k = set(zip(m["c6"], m["date"]))
    ov: dict[str, Any] = {}
    for sid, sub in s45.groupby("sid", sort=True):
        sk = set(zip(sub["code6"].astype(str).str.zfill(6), sub["buy_date"].astype(str).str[:10]))
        ov[str(sid)] = {
            "s45_n": len(sk),
            "ov_eo0_raw": len(sk & eo0_k), "ov_eo0_raw%": round(len(sk & eo0_k) / max(1, len(sk)) * 100.0, 2),
            "ov_c0_clean": len(sk & c0_k), "ov_c0_clean%": round(len(sk & c0_k) / max(1, len(sk)) * 100.0, 2),
            "ov_all_queue": len(sk & all_k), "ov_all_queue%": round(len(sk & all_k) / max(1, len(sk)) * 100.0, 2),
        }
    all_sk = set(zip(s45["code6"].astype(str).str.zfill(6), s45["buy_date"].astype(str).str[:10]))
    ov["ALL_S45_UNIQUE"] = {
        "s45_n": len(all_sk),
        "ov_eo0_raw": len(all_sk & eo0_k), "ov_eo0_raw%": round(len(all_sk & eo0_k) / max(1, len(all_sk)) * 100.0, 2),
        "ov_c0_clean": len(all_sk & c0_k), "ov_c0_clean%": round(len(all_sk & c0_k) / max(1, len(all_sk)) * 100.0, 2),
        "ov_all_queue": len(all_sk & all_k), "ov_all_queue%": round(len(all_sk & all_k) / max(1, len(all_sk)) * 100.0, 2),
    }
    return ov


def main() -> None:
    t0 = time.time()
    print("[Step 1] Loading HS300, Breadth, Queue, SFC & 5m bars...", flush=True)
    hs300_map, cal_all, mb = wd.load_hs300_cal_breadth()
    qd = wd.load_queue_laiwuying()
    q_c6 = set(qd["c6"])
    sfc, stk, px_maps = wd.load_sfc_pit_for_codes(q_c6)
    bars, audit_5m = wd.load_clean_laiwuying_5m(px_maps)

    m = qd.merge(sfc, on=["c6", "date"], how="left").merge(mb, on="date", how="left")
    m["has_5m_clean"] = [(c, d) in bars for c, d in zip(m["c6"], m["date"])]
    pools = ws.build_subpool_masks(m)
    for k, mask in pools.items():
        m[k] = mask.to_numpy(bool)

    c0_m = m["C0_AllQueue"]
    m["t1_comp_score"] = (
        m["t1_ret_20d"].where(c0_m).groupby(m["date"]).rank(pct=True).fillna(0.0)
        + m["t1_amt_ratio_20d"].where(c0_m).groupby(m["date"]).rank(pct=True).fillna(0.0)
    )

    max_dt_by_c = sfc.groupby("c6")["date"].max()
    delist_c6 = set(max_dt_by_c[max_dt_by_c < "2026-12-01"].index)
    b_c6 = {k[0] for k in bars}
    s45_ov = _compute_s45_full_overlap(m)

    yr_df = m.groupby(m["date"].str[:4]).agg(
        q_tot=("c6", "count"),
        q_eo0=("is_exit_only", lambda s: int((s == 0).sum())),
        q_eo1=("is_exit_only", lambda s: int((s == 1).sum())),
        clean_5m=("has_5m_clean", "sum"),
        c0_clean=("C0_AllQueue", "sum"),
        c1_nonzt10=("C1_NonZT_10cm", "sum"),
        c2_nonzt20=("C2_NonZT_20cm", "sum"),
        c3_priorzt10=("C3_PriorZT_10cm", "sum"),
        c4_youzi=("C4_LHB_Youzi", "sum"),
        c5_top1=("C5_Strict_Top1", "sum"),
        c6_flatdip=("C6_FlatDipOpen", "sum"),
        c7_lt35=("C7a_Breadth_lt35", "sum"),
    ).reset_index().rename(columns={"date": "year"})
    yr_df.to_csv(wd.OUT_DIR / "gate0_yearly_coverage.csv", index=False)

    scan_df = m[m["C0_AllQueue"]].copy().reset_index(drop=True)
    pool_cols = list(pools.keys())
    fill_rows: list[dict[str, Any]] = []
    miss_rows: list[dict[str, Any]] = []

    for r in scan_df.itertuples(index=False):
        c6, bd, mkt = str(r.c6), str(r.date), str(r.mkt)
        arr = bars.get((c6, bd))
        sc_c = stk.get(c6)
        if arr is None or sc_c is None:
            continue
        hits = ws.eval_laiwuying_nodes_causal(
            arr, float(r.pre_close), float(r.open), mkt,
            float(r.t1_adj_close), float(r.t1_ma5_adj), float(r.today_adj_mult_pit),
        )
        b0_info = hits["B0_0925_OpenDirect"]
        b0_ex = we.sim_6_exits(sc_c, c6, bd, float(b0_info["buy_px"]), bars) if b0_info["status"] == "FILL" else None
        p_flags = {pc: bool(getattr(r, pc)) for pc in pool_cols}
        score_v = float(r.t1_comp_score) if pd.notna(r.t1_comp_score) else 0.0
        amt_v = float(r.t1_amt_yi) if pd.notna(r.t1_amt_yi) else 0.0
        sd, op0 = str(r.t1_date)[:10], float(r.open)

        for nr, info in hits.items():
            if info["status"] == "MISS_ZT":
                miss_rows.append({"c6": c6, "buy_date": bd, "node_rule": nr, **p_flags})
                continue
            ex_map = b0_ex if nr == "B0_0925_OpenDirect" else we.sim_6_exits(sc_c, c6, bd, float(info["buy_px"]), bars)
            if ex_map is None:
                continue
            cost_vs_op = float(info["buy_px"]) / op0 - 1.0 if op0 > 0 else 0.0
            for xr, ex in ex_map.items():
                b0_r = b0_ex[xr]["net_ret_080"] if (b0_ex is not None and xr in b0_ex) else np.nan
                fill_rows.append({
                    "c6": c6, "name": str(r.name), "mkt": mkt, "buy_date": bd, "sig_date": sd,
                    "node_rule": nr, "exit_rule": xr,
                    "sig_hhmm": int(info["sig_hhmm"]), "buy_hhmm": int(info["buy_hhmm"]), "buy_px": float(info["buy_px"]),
                    "dt_touch": bool(info["dt_touch"]), "dt_locked": bool(info["dt_locked"]),
                    "cost_vs_open": cost_vs_op,
                    "exit_date": ex["exit_date"], "exit_hhmm": int(ex["exit_hhmm"]),
                    "dt_carry": ex["dt_carry"], "t0_zt": ex["t0_zt"], "hold_days": ex["hold_days"],
                    "used_5m_exit": ex["used_5m_exit"],
                    "net_ret_080": ex["net_ret_080"], "net_ret_120": ex["net_ret_120"],
                    "paired_d80": (ex["net_ret_080"] - b0_r) if np.isfinite(b0_r) else np.nan,
                    "t0_c_to_ex80": ex["t0_c_to_ex80"], "score": score_v, "t1_amt_yi": amt_v,
                    **p_flags,
                })

    fills_df = pd.DataFrame(fill_rows)
    miss_df = pd.DataFrame(miss_rows)
    x2_b0 = fills_df[(fills_df["node_rule"] == "B0_0925_OpenDirect") & (fills_df["exit_rule"] == "X2_T1_1030")]
    eo0_df = m[m["is_exit_only"] == 0]
    c0_df = m[m["C0_AllQueue"]]
    is_10_c0 = c0_df["mkt"].isin(["SH10", "SZ10"]).sum()
    is_20_c0 = (c0_df["mkt"] == "20cm").sum()
    prior_zt_c0 = (c0_df["t1_is_zt"].fillna(False) | ((c0_df["mkt"].isin(["SH10", "SZ10"])) & (c0_df["t1_ret"].fillna(-9) >= 0.095)) | ((c0_df["mkt"] == "20cm") & (c0_df["t1_ret"].fillna(-9) >= 0.195))).sum()
    gate0 = {
        "queue_total_rows": int(len(qd)),
        "queue_eo0_rows": int((qd["is_exit_only"] == 0).sum()),
        "queue_eo1_rows": int((qd["is_exit_only"] == 1).sum()),
        "queue_5m_clean_hit": int(m["has_5m_clean"].sum()),
        "queue_5m_clean_rate%": round(float(m["has_5m_clean"].mean() * 100.0), 2),
        "eo0_5m_clean_hit": int(eo0_df["has_5m_clean"].sum()),
        "eo0_5m_clean_rate%": round(float(eo0_df["has_5m_clean"].mean() * 100.0), 2),
        "x2_t1_1030_5m_cov%": round(float(x2_b0["used_5m_exit"].mean() * 100.0), 2) if len(x2_b0) else 0.0,
        "audit_5m": audit_5m,
        "delisted_total_c6": len(q_c6 & delist_c6),
        "delisted_in_5m_c6": len(b_c6 & delist_c6),
        "excl_subnew_lt30_in_eo0": int(((m["is_exit_only"] == 0) & (m["listed_days"].fillna(0) < 30)).sum()),
        "c0_10cm_cnt": int(is_10_c0),
        "c0_10cm_pct": round(float(is_10_c0 / max(1, len(c0_df)) * 100.0), 2),
        "c0_20cm_cnt": int(is_20_c0),
        "c0_20cm_pct": round(float(is_20_c0 / max(1, len(c0_df)) * 100.0), 2),
        "c0_prior_zt_cnt": int(prior_zt_c0),
        "c0_prior_zt_pct": round(float(prior_zt_c0 / max(1, len(c0_df)) * 100.0), 2),
        "c0_non_zt_cnt": int(len(c0_df) - prior_zt_c0),
        "c0_non_zt_pct": round(float((len(c0_df) - prior_zt_c0) / max(1, len(c0_df)) * 100.0), 2),
        "pool_counts": {k: int(v.sum()) for k, v in pools.items()},
        "eo0_mkt_counts": eo0_df["mkt"].value_counts().to_dict(),
        "s45_full_overlap": s45_ov,
    }
    (wd.OUT_DIR / "gate0_audit.json").write_text(json.dumps(gate0, ensure_ascii=False, indent=2), encoding="utf-8")
    pickle.dump({
        "fills_df": fills_df, "miss_df": miss_df, "panel_m": m, "stk": stk,
        "cal_all": cal_all, "hs300_map": hs300_map, "gate0": gate0,
    }, open(wd.OUT_DIR / "step1_cache.pkl", "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step 1 DONE in {time.time()-t0:.1f}s] fills={len(fills_df):,}, miss={len(miss_df):,}", flush=True)
    print(json.dumps(gate0, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
