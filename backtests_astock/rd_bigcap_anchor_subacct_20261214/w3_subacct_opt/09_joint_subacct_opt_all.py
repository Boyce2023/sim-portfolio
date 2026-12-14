#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""09_joint_subacct_opt_all.py — Unified evaluation, overlap/correlation matrix, and portfolio allocation for all Round 2 subaccounts."""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt"
W2_DIR = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor"
RD1_W2 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w2_patterns"
sys.path.insert(0, str(OUT_DIR))

import _opt_lib as ol  # noqa: E402
import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402


def calc_mdd_sharpe_calmar(dr: np.ndarray) -> dict[str, float]:
    if len(dr) == 0:
        return {"nav": 1.0, "mdd%": 0.0, "ann_ret%": 0.0, "sharpe": 0.0, "calmar": 0.0}
    eq = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    nav = float(eq[-1])
    yrs = max(len(dr) / 242.0, 1e-6)
    cagr = (nav ** (1.0 / yrs) - 1.0) * 100.0
    sd = float(np.std(dr, ddof=1)) if len(dr) > 1 else 0.0
    sharpe = float((np.mean(dr) / sd) * np.sqrt(242.0)) if sd > 1e-12 else 0.0
    calmar = float(cagr / abs(mdd)) if mdd < -1e-6 else 99.0
    return {"nav": round(nav, 4), "mdd%": round(mdd, 2), "ann_ret%": round(cagr, 1), "sharpe": round(sharpe, 2), "calmar": round(calmar, 2)}


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]

    # 1. Load cached A/B/C/R_C1 ledgers + W2 Subaccount D candidates
    abc = pd.read_parquet(OUT_DIR / "_cache_abc_ledgers.parquet")
    w2_tr = pd.read_parquet(W2_DIR / "bigcap_anchor_trades.parquet")
    d1_m5b = ol.norm_ledger(w2_tr[w2_tr["strategy_id"] == "M5b_AbnCtrl_Expand_exS4_A14_T1"].copy())
    d2_m2 = ol.norm_ledger(w2_tr[w2_tr["strategy_id"] == "M2_Anc3_MA20_Shrink80_Adv45_T5"].copy())
    d1_m5b["picked_1slot"] = d1_m5b["slot_1_picked"].astype(bool)
    d1_m5b["picked_2slot"] = d1_m5b["slot_2_picked"].astype(bool)
    d2_m2["picked_1slot"] = d2_m2["slot_1_picked"].astype(bool)
    d2_m2["picked_2slot"] = d2_m2["slot_2_picked"].astype(bool)
    for df_d in (d1_m5b, d2_m2):
        if "hs_hold_ret" not in df_d.columns:
            df_d["hs_hold_ret"] = [c26.calc_hs_hold_ret(s, e, ctx["idx_maps"]["sh000300"]) for s, e in zip(df_d["sig_date"], df_d["exit_date"])]

    keep_cols = list(abc.columns)
    d1_m5b["subacct_id"] = "D1_M5b_exS4_A14_T1"
    d2_m2["subacct_id"] = "D2_M2_Anc3_MA20_T5"

    # Build A_Triple (A1 + A2 + D1_M5b)
    a1_df = abc[abc["subacct_id"] == "A1_S4Pure_b35"].copy()
    a2_df = abc[abc["subacct_id"] == "A2_C3_AbnCtrl_A14"].copy()
    a_triple_raw = pd.concat([a1_df, a2_df, d1_m5b[keep_cols]], ignore_index=True)
    # Deduplicate same-day same-stock if any (keep first)
    a_triple_raw = a_triple_raw.sort_values(["buy_date", "code6", "score"], ascending=[True, True, False]).drop_duplicates(["buy_date", "code6"], keep="first").reset_index(drop=True)
    p1_t = w3s.pick_nslot_fifo(a_triple_raw, n_slots=1, lock_same_stock=True)
    p2_t = w3s.pick_nslot_fifo(a_triple_raw, n_slots=2, lock_same_stock=True)
    k1_t = set(zip(p1_t["buy_date"], p1_t["code6"])) if not p1_t.empty else set()
    k2_t = set(zip(p2_t["buy_date"], p2_t["code6"])) if not p2_t.empty else set()
    a_triple_raw["picked_1slot"] = [(bd, c6) in k1_t for bd, c6 in zip(a_triple_raw["buy_date"], a_triple_raw["code6"])]
    a_triple_raw["picked_2slot"] = [(bd, c6) in k2_t for bd, c6 in zip(a_triple_raw["buy_date"], a_triple_raw["code6"])]
    a_triple_raw["subacct_id"] = "A_Triple_b35_C3A14_M5b"

    unified = pd.concat([abc, d1_m5b[keep_cols], d2_m2[keep_cols], a_triple_raw[keep_cols]], ignore_index=True)
    unified.to_parquet(OUT_DIR / "subacct_unified_ledger.parquet", index=False)

    # 2. Load reference overlap sets (S5.0 main, Core30 MA5, F064)
    with open(ol.RD1_W3 / "s5_p13_baseline_cache.pkl", "rb") as f:
        s5c = pickle.load(f)
    s5_tdf = s5c["r3_clean"]["tdf"].copy()
    s5_tdf["buy_date"] = s5_tdf["buy_date"].astype(str).str[:10]
    s5_tdf["code6"] = s5_tdf["code6"].astype(str).str.zfill(6)
    s5_pairs = set(zip(s5_tdf["buy_date"], s5_tdf["code6"]))
    s5_cal_dates = [str(d)[:10] for d in s5c["r3_clean"]["cal"]]
    s5_dr = np.asarray(s5c["r3_clean"]["dr"], dtype=float)
    s5_dr_map = dict(zip(s5_cal_dates, s5_dr))

    c30 = pd.read_parquet(ol.TRANS_DIR / "core30_ma5_trades.parquet")
    c30_pairs = set(zip(c30["buy_date"].astype(str).str[:10], c30["code6"].astype(str).str.zfill(6)))

    u_f064 = pd.read_parquet(RD1_W2 / "_cache/univ_full_pit.parquet", columns=["date", "code6", "is_f064_pool"])
    u_f064 = u_f064[u_f064["is_f064_pool"].fillna(False)]
    f064_pairs = set(zip(u_f064["date"].astype(str).str[:10], u_f064["code6"].astype(str).str.zfill(6)))

    # 3. Evaluate all subaccount variants across 5 regimes + E25_26 (1-slot & 2-slot)
    eval_specs = [
        ("A1_S4Pure_b35", 1),
        ("A2_C3_AbnCtrl_A14", 1),
        ("A_Combo_b35_C3A14", 1),
        ("A_Combo_b35_C3A14", 2),
        ("A_Triple_b35_C3A14_M5b", 1),
        ("A_Triple_b35_C3A14_M5b", 2),
        ("B_duli20cm_Base", 2),
        ("B_duli20cm_TR8D3C", 2),
        ("B_duli20cm_Cap2_TR8D3C", 2),
        ("B_duli20cm_Cap2_TR8D3C", 1),
        ("B_duli20cm_Amt12Cap2_TR8D3C", 2),
        ("C_duli4b_Base", 1),
        ("C_duli4b_Opt_13_185_R115", 1),
        ("D1_M5b_exS4_A14_T1", 1),
        ("D1_M5b_exS4_A14_T1", 2),
        ("D2_M2_Anc3_MA20_T5", 1),
        ("D2_M2_Anc3_MA20_T5", 2),
        ("R_C1_DeepDip_GE13T", 2),
    ]

    mat_rows = []
    daily_curves_2526: dict[str, np.ndarray] = {}
    cal_2526 = [d for d in cal if "2025-01-01" <= d <= "2026-12-11"]

    for sid, ns in eval_specs:
        sub_df = unified[unified["subacct_id"] == sid].copy()
        pairs = set(zip(sub_df["buy_date"], sub_df["code6"]))
        pairs_25 = {(bd, c6) for bd, c6 in pairs if bd >= "2025-02-13"}
        ov_s5 = round(100.0 * len(pairs_25 & s5_pairs) / max(len(pairs_25), 1), 1)
        ov_c30 = round(100.0 * len(pairs_25 & c30_pairs) / max(len(pairs_25), 1), 1)
        ov_f64 = round(100.0 * len(pairs & f064_pairs) / max(len(pairs), 1), 1)

        for wname, lo, hi in ol.WINDOWS_5R:
            run_r = (wname == "E25_26") or (sid.startswith("B_") and wname == "P4_26H2")
            m, dr = ol.eval_full_window(sub_df, cal, c3_ret, lo, hi, n_slots=ns, run_rand=run_r)
            m.update({
                "subacct_id": sid, "window": wname,
                "ov_s5_2526%": ov_s5, "ov_core30_2526%": ov_c30, "ov_f064_all%": ov_f64,
            })
            mat_rows.append(m)
            if wname == "E25_26":
                _, dr_ex = ol.eval_full_window(sub_df, cal_2526, c3_ret, "2025-01-01", "2026-12-11", n_slots=ns, run_rand=False)
                daily_curves_2526[f"{sid}_{ns}s"] = dr_ex

    mat_df = pd.DataFrame(mat_rows)
    mat_df.to_csv(OUT_DIR / "subacct_opt_matrix.csv", index=False)

    # Print E25_26 & P4_26H2 summary
    print("=== SUBACCOUNT MATRIX: E25_26 & P4_26H2 ===")
    for w in ["P1a_Pre924", "P2_2025", "P3_2026", "P4_26H2", "E25_26"]:
        sub_m = mat_df[mat_df["window"] == w]
        print(f"\n--- {w} ---")
        cols_p = ["subacct_id", "n_slots", "pool_n", "exec_n", "wr%", "avg80%", "nav_80x", "nav_120x", "nav_150x", "nav_200x", "mdd_80%", "ex300_120x", "exTop1_80x", "exTop1_stock_80x", "pos_months", "util%", "ov_s5_2526%"]
        print(sub_m[cols_p].to_string(index=False))

    # 4. Pairwise overlap & Daily MTM return correlation matrix (E25_26 & 26H2)
    daily_curves_2526["S5_Main"] = np.array([s5_dr_map.get(d, 0.0) for d in cal_2526])
    daily_curves_2526["CSI300"] = np.array([c3_ret.get(d, 0.0) for d in cal_2526])

    # For B_duli20cm, enforce honest active window (2026-07-01+) in portfolio & 26H2 correlation
    idx_26h2 = np.array([d >= "2026-07-01" for d in cal_2526])
    idx_s5 = np.array([d >= "2025-02-13" for d in cal_2526])

    corr_keys = [
        "S5_Main", "A_Combo_b35_C3A14_1s", "A_Triple_b35_C3A14_M5b_2s",
        "B_duli20cm_Cap2_TR8D3C_2s", "C_duli4b_Opt_13_185_R115_1s",
        "D1_M5b_exS4_A14_T1_2s", "D2_M2_Anc3_MA20_T5_2s", "R_C1_DeepDip_GE13T_2s", "CSI300",
    ]
    df_dr_25 = pd.DataFrame({k: daily_curves_2526[k] for k in corr_keys})
    corr_25 = df_dr_25.loc[idx_s5].corr().round(3)
    corr_h2 = df_dr_25.loc[idx_26h2].corr().round(3)
    print("\n=== CORRELATION MATRIX (2025.02-2026.12) ===")
    print(corr_25.to_string())
    print("\n=== CORRELATION MATRIX (2026H2) ===")
    print(corr_h2.to_string())

    # 5. Simulate Unified Subaccount Portfolio Allocations (with honest active-period gating!)
    # Note: B_duli20cm only active 2026-07-01+; C_duli4b_Opt active across 25-26 (its own 1.3-1.85T & rat<=1.15 switch gates it!)
    def build_dr_fee(sid: str, ns: int, fee: float, active_from: str = "2025-01-01") -> np.ndarray:
        sub_df = unified[(unified["subacct_id"] == sid) & (unified["buy_date"] >= active_from)].copy()
        picked = w3s.pick_nslot_fifo(sub_df, n_slots=ns, lock_same_stock=True)
        _, _, dr = w3s._daily_mtm_nav_mdd(picked, cal_2526, ns, fee)
        return dr

    port_defs = {
        "Port1_Core3_DualA_Bopt_Copt": [
            ("A_Combo_b35_C3A14", 1, 0.45, "2025-01-01"),
            ("B_duli20cm_Cap2_TR8D3C", 2, 0.30, "2026-07-01"),
            ("C_duli4b_Opt_13_185_R115", 1, 0.25, "2025-01-01"),
        ],
        "Port2_Core4_DualA_Bopt_Copt_D1M5b": [
            ("A_Combo_b35_C3A14", 1, 0.35, "2025-01-01"),
            ("B_duli20cm_Cap2_TR8D3C", 2, 0.25, "2026-07-01"),
            ("C_duli4b_Opt_13_185_R115", 1, 0.20, "2025-01-01"),
            ("D1_M5b_exS4_A14_T1", 2, 0.20, "2025-01-01"),
        ],
        "Port3_TripleA_Bopt_Copt": [
            ("A_Triple_b35_C3A14_M5b", 2, 0.50, "2025-01-01"),
            ("B_duli20cm_Cap2_TR8D3C", 2, 0.25, "2026-07-01"),
            ("C_duli4b_Opt_13_185_R115", 1, 0.25, "2025-01-01"),
        ],
        "Port4_Full5_Plus_C1": [
            ("A_Combo_b35_C3A14", 1, 0.30, "2025-01-01"),
            ("B_duli20cm_Cap2_TR8D3C", 2, 0.20, "2026-07-01"),
            ("C_duli4b_Opt_13_185_R115", 1, 0.15, "2025-01-01"),
            ("D1_M5b_exS4_A14_T1", 2, 0.20, "2025-01-01"),
            ("R_C1_DeepDip_GE13T", 2, 0.15, "2025-01-01"),
        ],
        "Port5_Full6_Incl_D2Watch": [
            ("A_Combo_b35_C3A14", 1, 0.25, "2025-01-01"),
            ("B_duli20cm_Cap2_TR8D3C", 2, 0.20, "2026-07-01"),
            ("C_duli4b_Opt_13_185_R115", 1, 0.15, "2025-01-01"),
            ("D1_M5b_exS4_A14_T1", 2, 0.15, "2025-01-01"),
            ("R_C1_DeepDip_GE13T", 2, 0.15, "2025-01-01"),
            ("D2_M2_Anc3_MA20_T5", 2, 0.10, "2026-01-01"),
        ],
    }

    port_stats = {}
    print("\n=== UNIFIED SUBACCOUNT PORTFOLIO SIMULATIONS (Static Weights, Idle Cash=0%) ===")
    ym_arr = np.array([d[:7] for d in cal_2526])
    idx_25 = np.array([d < "2026-01-01" for d in cal_2526])
    idx_26 = np.array([d >= "2026-01-01" for d in cal_2526])

    for pnm, legs in port_defs.items():
        p_res = {}
        for fee in (80.0, 120.0, 150.0, 200.0):
            tot_dr = np.zeros(len(cal_2526))
            for sid, ns, w, af in legs:
                tot_dr += w * build_dr_fee(sid, ns, fee, af)
            s_all = calc_mdd_sharpe_calmar(tot_dr)
            s_25 = calc_mdd_sharpe_calmar(tot_dr[idx_25])
            s_26 = calc_mdd_sharpe_calmar(tot_dr[idx_26])
            s_h2 = calc_mdd_sharpe_calmar(tot_dr[idx_26h2])
            if fee == 80.0:
                df_m = pd.DataFrame({"ym": ym_arr, "r": tot_dr})
                m_ret = df_m.groupby("ym")["r"].apply(lambda s: float(np.prod(1.0 + s) - 1.0))
                pos_m = f"{int((m_ret > 0).sum())}/{len(m_ret)}"
                corr_s5 = float(np.corrcoef(tot_dr[idx_s5], daily_curves_2526["S5_Main"][idx_s5])[0, 1])
                corr_300 = float(np.corrcoef(tot_dr, daily_curves_2526["CSI300"])[0, 1])
                p_res["pos_months"] = pos_m
                p_res["corr_s5"] = round(corr_s5, 3)
                p_res["corr_300"] = round(corr_300, 3)
            p_res[f"fee{int(fee)}"] = {"E25_26": s_all, "P2_2025": s_25, "P3_2026": s_26, "P4_26H2": s_h2}
        port_stats[pnm] = p_res
        f80, f120, f150 = p_res["fee80"]["E25_26"], p_res["fee120"]["E25_26"], p_res["fee150"]["E25_26"]
        print(f"  {pnm:34s} | 80x={f80['nav']:.3f} (MDD={f80['mdd%']}%, Shp={f80['sharpe']}, Cal={f80['calmar']}) | 120x={f120['nav']:.3f} 150x={f150['nav']:.3f} | 26={p_res['fee80']['P3_2026']['nav']:.3f} H2={p_res['fee80']['P4_26H2']['nav']:.3f} | pos_m={p_res['pos_months']} corrS5={p_res['corr_s5']}")

    with open(OUT_DIR / "_cache_portfolio_stats.json", "w", encoding="utf-8") as f:
        json.dump({"corr_25": corr_25.to_dict(), "corr_h2": corr_h2.to_dict(), "port_stats": port_stats}, f, ensure_ascii=False, indent=2)
    print(f"\n[09_joint_subacct_opt_all DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
