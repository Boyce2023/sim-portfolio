#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_mine_y9_y10.py — Comprehensive 5Y mining of Y9 (N-shape re-pack ZT) & Y10 (pure 20cm)."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
from typing import Any
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True
import numpy as np, pandas as pd

W6_DIR = Path(__file__).resolve().parent
if str(W6_DIR) not in sys.path:
    sys.path.insert(0, str(W6_DIR))
import _y9_common as y9c
import _y_common as yc
import _w2c_common as w2c


def pre_sim(df: pd.DataFrame, panel: dict[str, dict[str, Any]], exm: str) -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        stk = panel.get(r.code6)
        if not stk:
            continue
        res = yc.sim_trade_y(stk, r.date, float(r.open), exm, 0.0080)
        if not res["ok"]:
            continue
        rows.append({
            "code6": r.code6, "name": r.name, "mkt": r.mkt, "signal_date": r.t1_date,
            "buy_date": r.date, "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
            "buy_px": res["buy_px"], "sell_px": res["sell_px"], "exit_reason": res["exit_reason"],
            "gross_ret": res["gross_ret"], "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"],
            "score": float(r.t1_amt_yi if np.isfinite(r.t1_amt_yi) else 0.0),
            "t1_amt_yi": float(r.t1_amt_yi or 0.0), "t1_amt_vs_ma5": float(r.t1_amt_vs_ma5 or 1.0),
            "t1_real_turn": float(r.t1_real_turn or 0.0), "t1_ret": float(r.t1_ret or 0.0),
            "t1_high_gap": float((r.t1_high_ret or 0.0) - (r.t1_ret or 0.0)),
            "t1_hit_zt": bool(r.t1_hit_zt_intra), "t1_is_zt": bool(r.t1_is_zt_b),
            "t1_ds_zt": int(r.t1_ds_zt or 999), "t1_max_stk20": int(r.t1_max_stk_20d or 0),
            "t1_n_gap": int(r.t1_n_gap or 0), "t1_n_prev_stk": int(r.t1_n_prev_stk or 0),
            "t1_n_brk_min_ret": float(r.t1_n_brk_min_ret) if np.isfinite(r.t1_n_brk_min_ret) else 0.0,
            "t1_n_brk_shrink": bool(r.t1_n_brk_shrink), "t1_n_brk_peak": bool(r.t1_n_brk_peak),
            "t0_open_ret": float(r.open_ret), "a14_pass": bool(r.a14_pass), "has_5m": bool(r.has_5m),
            "t1_mkt_t": float(r.t1_mkt_t or 0.0), "t1_lb_promo": float(r.t1_lb_promo if np.isfinite(r.t1_lb_promo) else -99.0),
            "t1_yz": bool(r.t1_yz_anchor_15d),
            "ov_s5": bool(r.ov_S5_0), "ov_s12": bool(r.ov_s_1to2), "ov_s20": bool(r.ov_s_20cm),
            "ov_d20": bool(r.ov_duli20cm_full), "ov_rc1": bool(r.ov_R_C1_DeepDip),
            "ov_y5": bool(r.ov_Y5), "ov_c30": bool(r.ov_Core30_full), "ov_l52": bool(r.ov_L5_2),
            "ov_abn": bool(r.ov_abn12 or r.ov_c3_a14 or r.ov_m5b_a14),
        })
    return pd.DataFrame(rows)


def run_specs(specs: list[tuple[str, str, int, Any, Any]], cal: list[str], c3_ret: dict[str, float]) -> pd.DataFrame:
    out = []
    for sid, exm, ns, sdf, mfn in specs:
        sub = sdf[mfn(sdf)].copy()
        n_s = max(len(sub), 1)
        rec: dict[str, Any] = {
            "strat_id": sid, "exit": exm, "ns": ns,
            "ov_s5%": round(float(sub["ov_s5"].sum() / n_s * 100), 1),
            "ov_s12%": round(float(sub["ov_s12"].sum() / n_s * 100), 1),
            "ov_d20%": round(float(sub["ov_d20"].sum() / n_s * 100), 1),
            "ov_rc1%": round(float(sub["ov_rc1"].sum() / n_s * 100), 1),
        }
        for wnm, lo, hi in [("5Y", "2021-11-01", "2026-12-11"), ("P1a", "2021-11-01", "2024-09-23"), ("P1b", "2024-09-24", "2024-10-31"), ("P2", "2025-01-01", "2025-12-31"), ("P3", "2026-01-01", "2026-12-11"), ("P4", "2026-07-01", "2026-12-11"), ("E25_26", "2025-01-01", "2026-12-11")]:
            st = yc.eval_window_y(sub, cal, c3_ret, lo, hi, n_slots=ns, run_rand=False)
            rec[f"{wnm}_n"] = st["pool_n"]; rec[f"{wnm}_wr"] = st["wr%"]; rec[f"{wnm}_120x"] = st["nav_120x"]; rec[f"{wnm}_mdd"] = st["mdd_120%"]; rec[f"{wnm}_ex3"] = st["exTop3_120x"]
        out.append(rec)
    return pd.DataFrame(out)


def main() -> None:
    t0 = time.time()
    cal, _, c3_ret = w2c.load_cal_and_idx()
    panel = yc.load_panel_y(W6_DIR / "_cache_y9_y10_daily_panel.parquet")
    y9_raw = pd.read_parquet(W6_DIR / "_cache_y9_panel.parquet")
    y10_raw = pd.read_parquet(W6_DIR / "_cache_y10_panel.parquet")

    y9_e = {exm: pre_sim(y9_raw, panel, exm) for exm in ("E1_ZT", "E_T1C", "E_T2C", "E4_T3C")}
    y10_e = {exm: pre_sim(y10_raw, panel, exm) for exm in ("E1_ZT", "E_T1C", "E_T2C", "E4_T3C")}

    sp9 = []
    for pstk in (2, 3, 4):
        for g_hi in (2, 3):
            for amt_m in (5.0, 10.0):
                for olo, ohi, ot in [(-0.01, 0.04, "m1_4"), (0.01, 0.06, "1_6"), (0.02, 0.07, "2_7")]:
                    for exm in ("E1_ZT", "E_T1C"):
                        sp9.append((f"Y9_10cm_P{pstk}_g1_{g_hi}_A{int(amt_m)}_Op{ot}_{exm}_2s", exm, 2, y9_e[exm], lambda d, ps=pstk, gh=g_hi, am=amt_m, ol=olo, oh=ohi: d["a14_pass"] & (d["mkt"] != "20cm") & (d["t1_n_prev_stk"] >= ps) & d["t1_n_gap"].between(1, gh) & (d["t1_amt_yi"] >= am) & d["t0_open_ret"].between(ol, oh)))
    # Extra Y9 shape, 1-slot, Pure_ExS5, negative control
    y9_c = lambda d: d["a14_pass"] & (d["mkt"] != "20cm") & (d["t1_n_prev_stk"] >= 3) & d["t1_n_gap"].between(1, 3) & (d["t1_amt_yi"] >= 5.0) & d["t0_open_ret"].between(0.01, 0.06)
    sp9.extend([
        ("Y9_10cm_P3_g1_3_A5_Op1_6_1s", "E1_ZT", 1, y9_e["E1_ZT"], y9_c),
        ("Y9_10cm_P3_g1_3_NegBrk_2s", "E1_ZT", 2, y9_e["E1_ZT"], lambda d: y9_c(d) & (d["t1_n_brk_min_ret"] < 0.0)),
        ("Y9_10cm_P3_g1_3_Deep3Brk_2s", "E1_ZT", 2, y9_e["E1_ZT"], lambda d: y9_c(d) & (d["t1_n_brk_min_ret"] <= -0.03)),
        ("Y9_10cm_P3_g1_3_ShrkBrk_2s", "E1_ZT", 2, y9_e["E1_ZT"], lambda d: y9_c(d) & d["t1_n_brk_shrink"]),
        ("Y9_10cm_P3_g1_3_BrkPeak_2s", "E1_ZT", 2, y9_e["E1_ZT"], lambda d: y9_c(d) & d["t1_n_brk_peak"]),
        ("Y9_10cm_P3_g1_3_Pr20_2s", "E1_ZT", 2, y9_e["E1_ZT"], lambda d: y9_c(d) & (d["t1_lb_promo"] >= 20.0)),
        ("Y9_10cm_P3_g1_3_PureExS5_2s", "E1_ZT", 2, y9_e["E1_ZT"], lambda d: y9_c(d) & (~d["ov_s5"])),
        ("Y9_10cm_P2_g1_3_A10_PureExS5_2s", "E1_ZT", 2, y9_e["E1_ZT"], lambda d: d["a14_pass"] & (d["mkt"] != "20cm") & (d["t1_n_prev_stk"] >= 2) & d["t1_n_gap"].between(1, 3) & (d["t1_amt_yi"] >= 10.0) & d["t0_open_ret"].between(0.01, 0.06) & (~d["ov_s5"])),
        ("Y9_10cm_P3_g1_3_NegCtrl_OpNeg7_m2", "E1_ZT", 2, y9_e["E1_ZT"], lambda d: d["a14_pass"] & (d["mkt"] != "20cm") & (d["t1_n_prev_stk"] >= 3) & d["t1_n_gap"].between(1, 3) & (d["t1_amt_yi"] >= 5.0) & d["t0_open_ret"].between(-0.07, -0.02)),
    ])
    df9 = run_specs(sp9, cal, c3_ret)
    df9.to_csv(W6_DIR / "_cache_y9_scan.csv", index=False)

    sp10 = []
    # Y10a: 20cm ZB-Green / Spike Fade
    for amt_m in (5.0, 10.0):
        for olo, ohi, ot in [(0.01, 0.08, "1_8"), (0.01, 0.06, "1_6"), (0.005, 0.06, "05_6"), (-0.01, 0.04, "m1_4")]:
            for exm in ("E1_ZT", "E_T1C"):
                sp10.append((f"Y10a_ZBG_A{int(amt_m)}_Op{ot}_{exm}_2s", exm, 2, y10_e[exm], lambda d, am=amt_m, ol=olo, oh=ohi: d["a14_pass"] & d["t1_hit_zt"] & (~d["t1_is_zt"]) & (d["t1_ret"] < 0.0) & (d["t1_amt_yi"] >= am) & d["t0_open_ret"].between(ol, oh)))
                sp10.append((f"Y10a_Fade10_A{int(amt_m)}_Op{ot}_{exm}_2s", exm, 2, y10_e[exm], lambda d, am=amt_m, ol=olo, oh=ohi: d["a14_pass"] & (d["t1_high_gap"] >= 0.10) & (d["t1_ret"] < 0.0) & (d["t1_amt_yi"] >= am) & d["t0_open_ret"].between(ol, oh)))
    # Y10b: 20cm post-ZT 1..5d big washout shrink
    for ds_lo, ds_hi in [(1, 3), (1, 5), (2, 5)]:
        for sh_max, sht in [(1.0, "Sh10"), (0.85, "Sh085"), (99.0, "NoSh")]:
            for amt_m in (5.0, 10.0):
                for olo, ohi, ot in [(0.005, 0.06, "05_6"), (-0.01, 0.04, "m1_4")]:
                    sp10.append((f"Y10b_ds{ds_lo}_{ds_hi}_{sht}_A{int(amt_m)}_Op{ot}_E1_2s", "E1_ZT", 2, y10_e["E1_ZT"], lambda d, dl=ds_lo, dh=ds_hi, sm=sh_max, am=amt_m, ol=olo, oh=ohi: d["a14_pass"] & d["t1_ds_zt"].between(dl, dh) & (d["t1_ret"] <= -0.03) & (d["t1_amt_vs_ma5"] <= sm) & (d["t1_amt_yi"] >= am) & d["t0_open_ret"].between(ol, oh)))
                    sp10.append((f"Y10b_ds{ds_lo}_{ds_hi}_{sht}_A{int(amt_m)}_Op{ot}_T1C_2s", "E_T1C", 2, y10_e["E_T1C"], lambda d, dl=ds_lo, dh=ds_hi, sm=sh_max, am=amt_m, ol=olo, oh=ohi: d["a14_pass"] & d["t1_ds_zt"].between(dl, dh) & (d["t1_ret"] <= -0.03) & (d["t1_amt_vs_ma5"] <= sm) & (d["t1_amt_yi"] >= am) & d["t0_open_ret"].between(ol, oh)))
    df10 = run_specs(sp10, cal, c3_ret)
    df10.to_csv(W6_DIR / "_cache_y10_scan.csv", index=False)

    show = ["strat_id", "5Y_n", "5Y_wr", "5Y_120x", "P1a_120x", "P2_120x", "P3_120x", "P4_120x", "E25_26_n", "E25_26_120x", "E25_26_mdd", "E25_26_ex3", "ov_s5%"]
    print("=== Y9 TOP 15 BY 5Y_120x (5Y_n>=20) ===")
    print(df9[df9["5Y_n"] >= 20].sort_values("5Y_120x", ascending=False).head(15)[show].to_string(index=False))
    print("\n=== Y9 TOP 12 BY E25_26_120x (E25_26_n>=15) ===")
    print(df9[df9["E25_26_n"] >= 15].sort_values("E25_26_120x", ascending=False).head(12)[show].to_string(index=False))
    print("\n=== Y10 TOP 15 BY 5Y_120x (5Y_n>=20) ===")
    print(df10[df10["5Y_n"] >= 20].sort_values("5Y_120x", ascending=False).head(15)[show + ["ov_d20%", "ov_rc1%"]].to_string(index=False))
    print("\n=== Y10 TOP 15 BY E25_26_120x (E25_26_n>=15) ===")
    print(df10[df10["E25_26_n"] >= 15].sort_values("E25_26_120x", ascending=False).head(15)[show + ["ov_d20%", "ov_rc1%"]].to_string(index=False))
    print(f"[02_mine_y9_y10 DONE in {time.time()-t0:.1f}s]")

if __name__ == "__main__":
    main()
