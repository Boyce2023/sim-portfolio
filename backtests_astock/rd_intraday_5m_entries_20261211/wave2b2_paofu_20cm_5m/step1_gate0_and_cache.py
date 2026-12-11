#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_gate0_and_cache.py — Gate 0 hygiene, S4.5 20cm overlap & full 5m causal scan."""
from __future__ import annotations

import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w2b2_data as wd  # noqa: E402
import _w2b2_signals as ws  # noqa: E402
import _w2b2_exits_and_eval as we  # noqa: E402


def _compute_s45_overlap(m: pd.DataFrame) -> dict[str, Any]:
    if str(wd.JW_DIR) not in sys.path:
        sys.path.insert(0, str(wd.JW_DIR))
    import _jw_assembler as jwa  # noqa: E402
    import _jw_builders_t3 as jb3  # noqa: E402
    base = jwa.load_joint_base()
    c5 = {"G_A4_18", "L4_F05_sr", "L4_F08_yz20", "L2_rk_slope", "S34_pos20_50"}
    c20 = pd.concat([
        jb3.build_20cm_joint(base, False, c5, set(), 0.0, 18.0),
        jb3.build_20cm_joint(base, True, c5, set(), 0.0, 18.0),
    ], ignore_index=True)
    eo0_k = set(zip(m.loc[m["is_exit_only"] == 0, "c6"], m.loc[m["is_exit_only"] == 0, "date"]))
    eo0_cln_k = set(zip(m.loc[m["U0_AllQueue"], "c6"], m.loc[m["U0_AllQueue"], "date"]))
    all_k = set(zip(m["c6"], m["date"]))
    ov = {}
    for sid in ("s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11"):
        sub = c20[c20["sid"] == sid]
        sk = set(zip(sub["code6"].astype(str).str.zfill(6), sub["buy_date"].astype(str).str[:10]))
        ov[sid] = {
            "s45_n": len(sk),
            "ov_eo0_raw": len(sk & eo0_k), "ov_eo0_raw%": round(len(sk & eo0_k) / max(1, len(sk)) * 100.0, 2),
            "ov_eo0_clean": len(sk & eo0_cln_k), "ov_eo0_clean%": round(len(sk & eo0_cln_k) / max(1, len(sk)) * 100.0, 2),
            "ov_all_queue": len(sk & all_k), "ov_all_queue%": round(len(sk & all_k) / max(1, len(sk)) * 100.0, 2),
        }
    return ov


def main() -> None:
    t0 = time.time()
    print("[Step 1] Loading HS300, SFC 20cm, Queue & 5m bars...", flush=True)
    hs300_map, cal_all = wd.load_hs300_and_cal()
    sfc, stk, px_maps = wd.load_sfc_20cm_pit()
    p20 = wd.load_queue_paofu()
    bars, audit_5m = wd.load_clean_paofu_5m(px_maps)

    sfc_sub = sfc[sfc["c6"].isin(set(p20["c6"]))].copy()
    m = p20.merge(sfc_sub, on=["c6", "date"], how="left")
    m = wd.attach_sw2_t1_ranks(m)
    m["has_5m_clean"] = [(c, d) in bars for c, d in zip(m["c6"], m["date"])]

    pools = ws.build_subpool_masks(m)
    for k, mask in pools.items():
        m[k] = mask.to_numpy(bool)

    max_dt_by_c = sfc.groupby("c6")["date"].max()
    delist_c6 = set(max_dt_by_c[max_dt_by_c < "2026-12-01"].index)
    q_c6 = set(p20["c6"])
    b_c6 = {k[0] for k in bars}
    s45_ov = _compute_s45_overlap(m)
    yr_df = m.groupby(m["date"].str[:4]).agg(
        q_tot=("c6", "count"), q_eo0=("is_exit_only", lambda s: int((s == 0).sum())),
        clean_5m=("has_5m_clean", "sum"), u0_clean=("U0_AllQueue", "sum"),
        u1=("U1_InstTrend_5E", "sum"), u2=("U2_InstTrend_10E_Core", "sum"),
        u3=("U3_TrendPullback", "sum"), u4=("U4_SectorLeader", "sum"),
    ).reset_index().rename(columns={"date": "year"})
    yr_df.to_csv(wd.OUT_DIR / "gate0_yearly_coverage.csv", index=False)

    eo0_clean_k = set(zip(m.loc[m["U0_AllQueue"], "c6"], m.loc[m["U0_AllQueue"], "date"]))
    is_curve = ws.compute_is_vol_curve(bars, eo0_clean_k)

    # Scan all clean stock-days in U0_All46k_IncEO1 once
    scan_df = m[m["U0_All46k_IncEO1"]].copy().reset_index(drop=True)
    pool_cols = list(pools.keys())
    fill_rows: list[dict[str, Any]] = []
    miss_rows: list[dict[str, Any]] = []

    for r in scan_df.itertuples(index=False):
        c6, bd = str(r.c6), str(r.date)
        arr = bars.get((c6, bd))
        sc_c = stk.get(c6)
        if arr is None or sc_c is None:
            continue
        t1_avm = float(r.t1_amt_20d_mean) * 1e8 if pd.notna(r.t1_amt_20d_mean) else float(np.sum(arr[:, 6]))
        hits = ws.eval_10nodes_causal(arr, float(r.pre_close), float(r.open), t1_avm, is_curve)
        b0_info = hits["B0_0925_OpenDirect"]
        b0_ex = we.sim_5_exits(sc_c, bd, float(b0_info["buy_px"])) if b0_info["status"] == "FILL" else None
        p_flags = {pc: bool(getattr(r, pc)) for pc in pool_cols}
        score_v = float(r.t1_amt_yi) if pd.notna(r.t1_amt_yi) else 0.0
        sd = str(r.t1_date)[:10]

        for nr, info in hits.items():
            if info["status"] == "MISS_ZT":
                miss_rows.append({"c6": c6, "buy_date": bd, "node_rule": nr, **p_flags})
                continue
            ex_map = b0_ex if nr == "B0_0925_OpenDirect" else we.sim_5_exits(sc_c, bd, float(info["buy_px"]))
            if ex_map is None:
                continue
            for xr, ex in ex_map.items():
                b0_r = b0_ex[xr]["net_ret_080"] if (b0_ex is not None and xr in b0_ex) else np.nan
                fill_rows.append({
                    "c6": c6, "name": str(r.name), "buy_date": bd, "sig_date": sd,
                    "node_rule": nr, "exit_rule": xr,
                    "sig_hhmm": int(info["sig_hhmm"]), "buy_hhmm": int(info["buy_hhmm"]), "buy_px": float(info["buy_px"]),
                    "exit_date": ex["exit_date"], "exit_hhmm": int(ex["exit_hhmm"]),
                    "dt_carry": ex["dt_carry"], "t0_zt": ex["t0_zt"], "hold_days": ex["hold_days"],
                    "net_ret_080": ex["net_ret_080"], "net_ret_120": ex["net_ret_120"],
                    "paired_d80": (ex["net_ret_080"] - b0_r) if np.isfinite(b0_r) else np.nan,
                    "t0_c_to_ex80": ex["t0_c_to_ex80"], "score": score_v, "t1_amt_yi": score_v,
                    **p_flags,
                })

    gate0 = {
        "queue_total_rows": int(len(p20)),
        "queue_eo0_rows": int((p20["is_exit_only"] == 0).sum()),
        "queue_eo1_rows": int((p20["is_exit_only"] == 1).sum()),
        "queue_5m_clean_hit": int(m["has_5m_clean"].sum()),
        "queue_5m_clean_rate%": round(float(m["has_5m_clean"].mean() * 100.0), 2),
        "eo0_5m_clean_hit": int(m.loc[m["is_exit_only"] == 0, "has_5m_clean"].sum()),
        "eo0_5m_clean_rate%": round(float(m.loc[m["is_exit_only"] == 0, "has_5m_clean"].mean() * 100.0), 2),
        "audit_5m": audit_5m,
        "delisted_total_c6": len(q_c6 & delist_c6),
        "delisted_in_5m_c6": len(b_c6 & delist_c6),
        "excl_subnew_lt30_in_eo0": int(((m["is_exit_only"] == 0) & (m["listed_days"] < 30)).sum()),
        "excl_t1zt_in_eo0": int(((m["is_exit_only"] == 0) & (m["t1_is_zt"].fillna(False) | (m["t1_ret"] >= 0.195))).sum()),
        "pool_counts": {k: int(v.sum()) for k, v in pools.items()},
        "s45_20cm_overlap": s45_ov,
        "is_vol_curve_key": {"935": round(float(is_curve[0]), 4), "1040": round(float(is_curve[13]), 4), "1345": round(float(is_curve[32]), 4)},
    }
    (wd.OUT_DIR / "gate0_audit.json").write_text(json.dumps(gate0, ensure_ascii=False, indent=2), encoding="utf-8")
    fills_df = pd.DataFrame(fill_rows)
    miss_df = pd.DataFrame(miss_rows)
    stk_sub = {c: stk[c] for c in q_c6 if c in stk}
    pickle.dump({
        "fills_df": fills_df, "miss_df": miss_df, "panel_m": m, "stk": stk_sub,
        "cal_all": cal_all, "hs300_map": hs300_map, "is_curve": is_curve, "gate0": gate0,
    }, open(wd.OUT_DIR / "step1_cache.pkl", "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step 1 DONE in {time.time()-t0:.1f}s] fills={len(fills_df):,}, miss={len(miss_df):,}", flush=True)
    print(json.dumps(gate0, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
