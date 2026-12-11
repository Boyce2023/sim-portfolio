#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_deep_audit.py — Coverage-bias check, monthly/L1M/L2M audit, plateau & raw 0.0 verification."""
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

import _tr_common as tc  # noqa: E402
import _tr_eval as te  # noqa: E402
from step1_track3_paofu_transient import build_paofu_pools  # noqa: E402
from step2_track4_core30_transient import build_core30_pools  # noqa: E402


def audit_backfill_bias(
    cand: pd.DataFrame, df_daily_fills: pd.DataFrame, pools: dict[str, pd.Series],
    srcs_5m: dict[tuple[str, str], str], pool_names: list[str], exit_rule: str = "X5_T3Close",
) -> list[dict[str, Any]]:
    rows = []
    h2 = cand[cand["date"] >= "2026-07-01"].copy()
    fh2 = df_daily_fills[(df_daily_fills["buy_date"] >= "2026-07-01") & (df_daily_fills["exit_rule"] == exit_rule)].copy()
    has_map = dict(zip(zip(h2["c6"], h2["date"]), h2["has_5m"]))
    for pc in pool_names:
        sub = h2[pools[pc].loc[h2.index]]
        cov = float(sub["has_5m"].mean() * 100.0) if len(sub) else 0.0
        src_cnt: dict[str, int] = {}
        for c, d, hm in zip(sub["c6"], sub["date"], sub["has_5m"]):
            if hm:
                s = srcs_5m.get((c, d), "?")
                src_cnt[s] = src_cnt.get(s, 0) + 1
        fsub = fh2[fh2[pc]] if pc in fh2.columns else pd.DataFrame()
        if not fsub.empty:
            hm_f = [has_map.get((c, d), False) for c, d in zip(fsub["c6"], fsub["buy_date"])]
            r_in = fsub.loc[hm_f, "net_ret_080"].mean() * 100.0 if any(hm_f) else np.nan
            r_out = fsub.loc[[not x for x in hm_f], "net_ret_080"].mean() * 100.0 if any(not x for x in hm_f) else np.nan
        else:
            r_in, r_out = np.nan, np.nan
        rows.append({
            "pool": pc, "h2_total": len(sub), "h2_5m_cov%": round(cov, 1),
            "b0_has5m_avg80%": round(float(r_in), 2) if np.isfinite(r_in) else None,
            "b0_no5m_avg80%": round(float(r_out), 2) if np.isfinite(r_out) else None,
            "sources": src_cnt,
        })
    return rows


def full_monthly_profile(
    sub_df: pd.DataFrame, stk: dict[str, Any], cal_win: list[str], hs300_map: dict[str, float],
) -> dict[str, Any]:
    recs = sub_df.to_dict("records") if not sub_df.empty else []
    for rec in recs:
        sc_c = stk[rec["c6"]]
        rec["_m80"] = te.build_trade_mtm_map(sc_c, rec["buy_date"], rec["buy_px"], rec["exit_date"], rec["net_ret_080"])
        rec["_m120"] = te.build_trade_mtm_map(sc_c, rec["buy_date"], rec["buy_px"], rec["exit_date"], rec["net_ret_120"])
    by_dt: dict[str, list[dict[str, Any]]] = {}
    for rec in recs:
        by_dt.setdefault(rec["buy_date"], []).append(rec)
    for dt in by_dt:
        by_dt[dt].sort(key=lambda x: (int(x["buy_hhmm"]), -float(x["score"]), str(x["c6"])))
    wins_all = te.TRANSIENT_WINDOWS + te.MONTH_WINDOWS
    prof = {}
    for wn, lo, hi in wins_all:
        csp = [d for d in cal_win if lo <= d <= hi]
        hsx = float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in csp])) if csp else 1.0
        met = te.eval_window(sub_df, by_dt, [], csp, hsx, stk, lo, hi, compute_strips=True)
        prof[wn] = met
    return prof


def verify_top5_bot5_raw(
    sub_df: pd.DataFrame, stk: dict[str, Any], bars_5m: dict[tuple[str, str], np.ndarray],
    cal_sp: list[str], hsx: float, label: str,
) -> list[dict[str, Any]]:
    by_dt = {dt: g.sort_values(["buy_hhmm", "score", "c6"], ascending=[True, False, True]).to_dict("records") for dt, g in sub_df.groupby("buy_date")} if not sub_df.empty else {}
    s1 = te.sim_fast_kslot(by_dt, cal_sp, hsx, stk, 1)
    tk = pd.DataFrame(s1["taken"])
    if tk.empty:
        return []
    out = []
    for kind, df_k in [("TOP5_WIN", tk.sort_values("net_ret_080", ascending=False).head(5)), ("BOT5_LOSS", tk.sort_values("net_ret_080", ascending=True).head(5))]:
        for r in df_k.itertuples(index=False):
            c6, bd, bh = str(r.c6), str(r.buy_date), int(r.buy_hhmm)
            sc_c = stk[c6]
            i0, ed_i = sc_c["d2i"][bd], sc_c["d2i"][str(r.exit_date)]
            if bh == 925:
                raw_buy = float(sc_c["open"][i0])
            else:
                arr = bars_5m[(c6, bd)]
                idx_b = int(np.flatnonzero(arr[:, 0] == bh)[0])
                raw_buy = float(arr[idx_b, 1])
            eh = int(r.exit_hhmm)
            if eh == 1030:
                arr_e = bars_5m[(c6, str(r.exit_date))]
                raw_ex = float(arr_e[int(np.flatnonzero(arr_e[:, 0] == 1035)[0]), 1])
            elif eh == 925:
                raw_ex = float(sc_c["open"][ed_i])
            else:
                raw_ex = float(sc_c["close"][ed_i])
            rec80 = (raw_ex * float(sc_c["adj_mult"][ed_i])) / (raw_buy * float(sc_c["adj_mult"][i0])) * (1.0 - 0.0080) - 1.0
            out.append({
                "label": label, "kind": kind, "c6": c6, "name": str(r.name),
                "buy_date": bd, "buy_hhmm": bh, "raw_buy": round(raw_buy, 4),
                "exit_date": str(r.exit_date), "exit_hhmm": eh, "raw_ex": round(raw_ex, 4),
                "net_ret_080%": round(float(r.net_ret_080) * 100.0, 2),
                "raw_diff": round(abs(rec80 - float(r.net_ret_080)), 10),
            })
    return out


def load_s45_h2_sets() -> tuple[set[tuple[str, str]], set[str]]:
    if str(tc.JW_DIR) not in sys.path:
        sys.path.insert(0, str(tc.JW_DIR))
    import _jw_assembler as jwa  # noqa: E402
    base = jwa.load_joint_base()
    c5 = {"G_A4_18", "L4_F05_sr", "L4_F08_yz20", "L2_rk_slope", "S34_pos20_50"}
    _, b3 = jwa.assemble_joint_dfs(base, c5, set(), sh_cb_mode="CB_thresh5_preW1")
    s45_h2 = b3[b3["buy_date"].astype(str).str[:10] >= "2026-07-01"].copy()
    s45_keys = set(zip(s45_h2["code6"].astype(str).str.zfill(6), s45_h2["buy_date"].astype(str).str[:10]))
    s45_dates = set(s45_h2["buy_date"].astype(str).str[:10])
    return s45_keys, s45_dates


def check_s45_overlap_h2(taken: list[dict[str, Any]], s45_keys: set[tuple[str, str]], s45_dates: set[str]) -> dict[str, Any]:
    tk_keys = {(str(t["c6"]).zfill(6), str(t["buy_date"])[:10]) for t in taken}
    tk_dates = {str(t["buy_date"])[:10] for t in taken}
    return {
        "s45_h2_signals": len(s45_keys),
        "cand_taken_n": len(tk_keys),
        "exact_trade_overlap": len(tk_keys & s45_keys),
        "same_buy_date_overlap": len(tk_dates & s45_dates),
        "cand_on_s45_empty_dates": len(tk_dates - s45_dates),
    }


def main() -> None:
    t0 = time.time()
    pkg = pickle.load(open(tc.OUT_DIR / "base_cache.pkl", "rb"))
    cand, stk, bars_5m, srcs_5m = pkg["cand"], pkg["stk"], pkg["bars_5m"], pkg["srcs_5m"]
    cal_win, hs300_map = pkg["cal_win"], pkg["hs300_map"]

    df20 = cand[cand["mkt"] == "20cm"].copy().reset_index(drop=True)
    p3 = build_paofu_pools(df20)
    f3_d = pickle.load(open(tc.OUT_DIR / "track3_daily_fills.pkl", "rb"))
    f3_5m = pickle.load(open(tc.OUT_DIR / "track3_5m_fills_h2.pkl", "rb"))

    p4 = build_core30_pools(cand)
    f4_d = pickle.load(open(tc.OUT_DIR / "track4_daily_fills.pkl", "rb"))
    f4_5m = pickle.load(open(tc.OUT_DIR / "track4_5m_fills_h2.pkl", "rb"))

    print("=== 1. BACKFILL SELECTION BIAS AUDIT (2026H2) ===", flush=True)
    b3 = audit_backfill_bias(df20, f3_d, p3, srcs_5m, ["PF00_QueueAll", "PF01_MarginFund5_Amt5", "PF03_AboveMA20_MildVol", "PF06_Top50PM", "PF07_MainlineTop20", "PF10_BullAlign_5E", "PF13_NearMA20_ML_PM", "PF16_Pullback_Red"], "X5_T3Close")
    b4 = audit_backfill_bias(cand, f4_d, p4, srcs_5m, ["Q_D0_AllQueue", "Q_D4c_Ge35", "Q_D4d_Amt30_Lt35", "Q_D3_BullTrend", "F_C30_All", "F_C30_BullTrend", "F_C30_Bull_20cm", "F_C30_FirstDip_Lt35"], "X4_T2Close")
    print("Track 3 bias check:\n", pd.DataFrame(b3).to_string(index=False))
    print("Track 4 bias check:\n", pd.DataFrame(b4).to_string(index=False))

    # 2. Deep monthly & regime profile on key candidates
    cands = [
        ("T3|PF00_QueueAll|M2_DipVWAP_Turn|X12_Asym_T1Cut_MA10", "t3_5m", "PF00_QueueAll", "M2_DipVWAP_Turn", "X12_Asym_T1Cut_MA10", "2026-09-01"),
        ("T3|PF13_NearMA20_ML_PM|L4b_Touch_PIT_MA10|X5_T3Close", "t3_5m", "PF13_NearMA20_ML_PM", "L4b_Touch_PIT_MA10", "X5_T3Close", "2026-09-01"),
        ("T3|PF10_BullAlign_5E|L4b_Touch_PIT_MA10|X4_T2Close", "t3_5m", "PF10_BullAlign_5E", "L4b_Touch_PIT_MA10", "X4_T2Close", "2026-11-01"),
        ("T3|PF16_Pullback_Red|L8_DeepGreen_ReclaimVWAP|X5_T3Close", "t3_5m", "PF16_Pullback_Red", "L8_DeepGreen_ReclaimVWAP", "X5_T3Close", "2026-07-01"),
        ("T4|Q_D4c_Ge35|L2_DropFromOpen_5pct|X4_T2Close", "t4_5m", "Q_D4c_Ge35", "L2_DropFromOpen_5pct", "X4_T2Close", "2026-09-01"),
        ("T4|Q_D4d_Amt30_Lt35|L4a_Touch_PIT_MA5|X9_Asym_T1Cut_T3", "t4_5m", "Q_D4d_Amt30_Lt35", "L4a_Touch_PIT_MA5", "X9_Asym_T1Cut_T3", "2026-11-01"),
        ("T4|Q_D4d_Amt30_Lt35|D_AM_DipMA5|X9_Asym_T1Cut_T3", "t4_5m", "Q_D4d_Amt30_Lt35", "D_AM_DipMA5", "X9_Asym_T1Cut_T3", "2026-11-01"),
        ("T4|Q_D3_BullTrend|L4a_Touch_PIT_MA5|X9_Asym_T1Cut_T3", "t4_5m", "Q_D3_BullTrend", "L4a_Touch_PIT_MA5", "X9_Asym_T1Cut_T3", "2026-11-01"),
        ("T4|Q_D3_BullTrend|B0_0925_OpenDirect|X11_Asym_T1Cut_MA5", "t4_d", "Q_D3_BullTrend", "B0_0925_OpenDirect", "X11_Asym_T1Cut_MA5", "2026-10-01"),
        ("T4|F_C30_FirstDip_Lt35|B0_0925_OpenDirect|X2_T1_1030", "t4_d", "F_C30_FirstDip_Lt35", "B0_0925_OpenDirect", "X2_T1_1030", "2026-09-01"),
        ("T4|Q_D5b_20cm|B0_0925_OpenDirect|X5_T3Close", "t4_d", "Q_D5b_20cm", "B0_0925_OpenDirect", "X5_T3Close", "2026-10-01"),
        ("T4|F_C30_Bull_20cm|L2_DropFromOpen_5pct|X4_T2Close", "t4_5m", "F_C30_Bull_20cm", "L2_DropFromOpen_5pct", "X4_T2Close", "2026-10-01"),
    ]

    s45_keys, s45_dates = load_s45_h2_sets()
    profiles, raw_checks, s45_ovs = {}, [], {}
    for lbl, src, pl, nr, xr, wlo in cands:
        if src == "t3_5m":
            sub = f3_5m[f3_5m[pl] & (f3_5m["node_rule"] == nr) & (f3_5m["exit_rule"] == xr)].copy()
        elif src == "t4_5m":
            sub = f4_5m[f4_5m[pl] & (f4_5m["node_rule"] == nr) & (f4_5m["exit_rule"] == xr)].copy()
        else:
            sub = f4_d[f4_d[pl] & (f4_d["exit_rule"] == xr)].copy()
        prof = full_monthly_profile(sub, stk, cal_win, hs300_map)
        profiles[lbl] = prof
        csp_w = [d for d in cal_win if wlo <= d <= "2026-12-10"]
        hsx_w = float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in csp_w]))
        sub_w = sub[sub["buy_date"] >= wlo]
        raw_checks.extend(verify_top5_bot5_raw(sub_w, stk, bars_5m, csp_w, hsx_w, lbl))
        by_dt_w = {dt: g.sort_values(["buy_hhmm", "score", "c6"], ascending=[True, False, True]).to_dict("records") for dt, g in sub_w.groupby("buy_date")} if not sub_w.empty else {}
        s1_w = te.sim_fast_kslot(by_dt_w, csp_w, hsx_w, stk, 1)
        s45_ovs[lbl] = check_s45_overlap_h2(s1_w["taken"], s45_keys, s45_dates)

    pd.DataFrame(raw_checks).to_csv(tc.OUT_DIR / "raw_top5_bot5_verify.csv", index=False)
    (tc.OUT_DIR / "deep_audit_profiles.json").write_text(json.dumps({"bias3": b3, "bias4": b4, "profiles": profiles, "s45_overlaps": s45_ovs}, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 2. MONTHLY & L1M/L2M/26H1/Y25 PROFILES ===", flush=True)
    for lbl, prof in profiles.items():
        print(f"\n[{lbl}]", flush=True)
        for wn in ["Y25", "26H1", "2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12", "L2M", "L1M", "W_07", "W_09", "W_10", "W_11"]:
            m = prof[wn]
            if m["n"] == 0 and wn in ("Y25", "26H1"):
                continue
            print(f"  {wn:7s}: n={m['n']:3d} s1_n={m['s1_n']:2d} wr={str(m['wr%']):>5s} avg80={str(m['avg80%']):>6s} s1_80={m['s1_80x']:.4f} s1_120={m['s1_120x']:.4f} st1={str(m['s1_st1']):>6s} st3={str(m['s1_st3']):>6s} (HS={m['hs300_x']:.3f})", flush=True)
    rc_df = pd.DataFrame(raw_checks)
    print("\n=== 3. RAW PRICE 0.0 DIFF MAX ===", rc_df["raw_diff"].max(), "rows:", len(rc_df))
    print("=== 4. S4.5 OVERLAPS ===", json.dumps(s45_ovs, ensure_ascii=False, indent=2))
    print(f"[Step 3 DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
