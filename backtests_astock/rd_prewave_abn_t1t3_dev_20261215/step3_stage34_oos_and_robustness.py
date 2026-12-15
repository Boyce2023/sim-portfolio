#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_stage34_oos_and_robustness.py — Stage 3 & 4: One-time 2026 OOS Blind Referee, Orthogonality, 50x Perturbations & Ablation."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
import _lib_prewave as lp  # noqa: E402
import _lib_sim as ls  # noqa: E402


def _build_trades(
    pool: pd.DataFrame, stk_map: dict, imaps: dict, is_close: bool, cfg: dict[str, Any], mask: pd.Series,
) -> pd.DataFrame:
    recs: list[dict[str, Any]] = []
    for r in pool[mask].itertuples(index=False):
        stk = stk_map.get(r.code6)
        if not stk or r.t1_date not in stk["d2i"] or not r.t1_is_next_td:
            continue
        ok_e = (not r.t1_is_st and not r.t1_is_zt and not r.t1_is_dt and r.a14_t1_ok) if is_close else (not r.t1_is_st and not (r.t1_is_yizi and r.t1_is_zt) and r.t1_open_ret < 0.095)
        if not ok_e:
            continue
        ex = ls.sim_trade_daily(stk, stk["d2i"][r.t1_date], is_close, imaps[r.code6[:2]], cfg)
        if ex.get("ok"):
            recs.append({
                **ex,
                "sig_date": r.t1_date if is_close else r.sig_date,
                "orig_sig_date": r.sig_date,
                "code6": r.code6, "name": r.name,
                "streak": int(r.streak), "pre_stk": int(r.pre_stk), "gap_days": int(r.gap_days),
                "sp10_t": float(r.sp10_t), "mkt_t": float(r.mkt_t),
                "t_amt_yi": float(r.t1_amt_yi if is_close else r.t_amt_yi),
                "t1_open_ret": float(r.t1_open_ret), "t1_ret": float(r.t1_ret),
            })
    if not recs:
        return pd.DataFrame()
    return pd.DataFrame(recs).drop_duplicates(["buy_date", "code6"]).sort_values(["buy_date", "code6"]).reset_index(drop=True)


def _eval_all_windows(
    df_t: pd.DataFrame, cal: list[str], c3_px: dict, c3_ret: dict, d2prev: dict, name: str,
) -> list[dict[str, Any]]:
    wins = [
        ("P1_21_24", "2021-02-01", "2024-12-31"),
        ("P2_2025", "2025-01-01", "2025-12-31"),
        ("P3_2026_OOS", "2026-01-01", "2026-12-14"),
        ("P4_2026H2", "2026-07-01", "2026-12-14"),
        ("P5_2610_Plus", "2026-10-01", "2026-12-14"),
        ("M3_25_26", "2025-01-01", "2026-12-14"),
        ("ALL_21_26", "2021-02-01", "2026-12-14"),
    ]
    out = []
    for wn, lo, hi in wins:
        m80 = ls.eval_d15(df_t, cal, c3_px, c3_ret, d2prev, lo, hi, 1, 80)
        m120 = ls.eval_d15(df_t, cal, c3_px, c3_ret, d2prev, lo, hi, 1, 120)
        m80_s2 = ls.eval_d15(df_t, cal, c3_px, c3_ret, d2prev, lo, hi, 2, 80)
        out.append({
            "candidate": name, "window": wn, "n_raw": m80["n_raw"], "days": m80["days"],
            "wr80%": m80["wr%"], "avg80%": m80["avg%"], "med80%": m80["med%"], "dew80%": m80["dew%"],
            "dew_ex300_pp": m80["dew_ex300_pp"], "plr80": m80["plr"], "bl7%": m80["bl7%"],
            "n_slot": m80["n_slot"], "nav80x": m80["nav"], "ex1_80x": m80["ex1_nav"], "ex3_80x": m80["ex3_nav"],
            "mdd80%": m80["mdd%"], "nav120x": m120["nav"], "ex1_120x": m120["ex1_nav"], "ex3_120x": m120["ex3_nav"],
            "mdd120%": m120["mdd%"], "s2_nav80x": m80_s2["nav"], "c300x": m80["c300x"],
            "ex300_80pp": m80["ex300_pp"], "ex300_120pp": m120["ex300_pp"],
        })
    return out


def _load_s6_overlap_sets() -> dict[str, set[tuple[str, str]]]:
    sim = lp.SIM
    s5c = pickle.load(open(sim / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl", "rb"))
    w4d = pickle.load(open(sim / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation/w4d_s5_plus_cache.pkl", "rb"))
    m_all = pd.concat([w4d["v2_plus_a"], w4d["v3_plus_a"]], ignore_index=True)
    m_all = m_all[~m_all["is_untrig"].fillna(False)].copy()
    m_all["bd"] = m_all["buy_date"].astype(str).str[:10]
    m_all["c6"] = m_all["code6"].astype(str).str.zfill(6)

    sets: dict[str, set[tuple[str, str]]] = {
        "s_5ban": set(zip(m_all.loc[m_all["sid"] == "s_5ban", "bd"], m_all.loc[m_all["sid"] == "s_5ban", "c6"])),
        "s_high": set(zip(m_all.loc[m_all["sid"] == "s_high", "bd"], m_all.loc[m_all["sid"] == "s_high", "c6"])),
        "s6_main_all10": set(zip(m_all["bd"], m_all["c6"])),
    }
    rd_v3 = sim / "backtests_astock/rd_subacct_v3_opt_20261214"
    for snm, rel in [
        ("s_abn12", "track2_abn_m5b/abn_combo/opt_trades.parquet"),
        ("s_duli_4b", "track3_20cm_4b/duli4b/opt_trades.parquet"),
        ("v3_y4a", "track1_y4a_y5/y4a/opt_trades.parquet"),
        ("v3_y5", "track1_y4a_y5/y5/opt_trades.parquet"),
        ("v3_m5b", "track2_abn_m5b/m5b/opt_trades.parquet"),
        ("v3_c1", "track3_20cm_4b/c1_deepdip/opt_trades.parquet"),
    ]:
        d = pd.read_parquet(rd_v3 / rel)
        sets[snm] = set(zip(d["buy_date"].astype(str).str[:10], d["code6"].astype(str).str.zfill(6)))
    sets["v3_sub5_union"] = sets["s_abn12"] | sets["v3_y4a"] | sets["v3_y5"] | sets["v3_m5b"] | sets["v3_c1"]
    return sets


def _run_ortho_audit(cands: dict[str, pd.DataFrame], cal: list[str]) -> pd.DataFrame:
    ref_sets = _load_s6_overlap_sets()
    d2i = {d: i for i, d in enumerate(cal)}
    rows = []
    for cname, cdf in cands.items():
        if cdf.empty:
            continue
        c_bd = set(zip(cdf["buy_date"], cdf["code6"]))
        c_sd = set(zip(cdf["orig_sig_date"], cdf["code6"]))
        for rname, rset in ref_sets.items():
            ov_bd = len(c_bd & rset)
            ov_sd = len(c_sd & rset)
            jac_bd = ov_bd / max(len(c_bd | rset), 1)
            # Also +-2 trading day window overlap on same stock
            ov_2d = 0
            for bd, c6 in c_bd:
                ib = d2i.get(bd, -99)
                if any((cal[j], c6) in rset for j in range(max(0, ib - 2), min(len(cal), ib + 3))):
                    ov_2d += 1
            rows.append({
                "candidate": cname, "n_cand": len(c_bd), "ref_strat": rname, "n_ref": len(rset),
                "overlap_buydate": ov_bd, "jaccard_pct": round(jac_bd * 100.0, 2),
                "overlap_sigdate": ov_sd, "overlap_pm2d": ov_2d, "pm2d_pct": round(ov_2d / max(len(c_bd), 1) * 100.0, 1),
            })
    return pd.DataFrame(rows)


def _run_50_perturbations(
    pool: pd.DataFrame, stk_map: dict, imaps: dict, cal: list[str], c3_px: dict, c3_ret: dict, d2prev: dict,
) -> pd.DataFrame:
    # 50+ systematic parameter perturbations around Route B & Route A frozen plateau
    grid: list[tuple[str, bool, tuple[int, ...], int, int, tuple[int, int], float, float, float | None, int]] = []
    # 1) sp10 threshold sweep (8%..15%)
    for sp in (8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0):
        grid.append((f"RB_sp10<={sp:g}", True, (1, 2), 8, 3, (3, 5), sp, 1.3, -0.05, 2))
        grid.append((f"RA_sp10<={sp:g}", False, (1, 2), 8, 3, (3, 5), sp, 1.3, -0.05, 2))
    # 2) mkt_t threshold sweep (0.0..1.6T)
    for mt in (0.0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6):
        grid.append((f"RB_Mkt>={mt:.1f}T", True, (1, 2), 8, 3, (3, 5), 12.0, mt, -0.05, 2))
        grid.append((f"RA_Mkt>={mt:.1f}T", False, (1, 2), 8, 3, (3, 5), 12.0, mt, -0.05, 2))
    # 3) height, pre_stk, gap_days, weak_cut, hold_cap, amt
    for pst_lbl, pst in [("PW1", (1,)), ("PW12", (1, 2)), ("PW123", (1, 2, 3)), ("PWAll", (1, 2, 3, 4, 5, 6, 7))]:
        grid.append((f"RB_{pst_lbl}", True, pst, 8, 3, (3, 5), 12.0, 1.3, -0.05, 2))
        grid.append((f"RA_{pst_lbl}", False, pst, 8, 3, (3, 5), 12.0, 1.3, -0.05, 2))
    for gd in (4, 5, 6, 8, 10):
        grid.append((f"RB_gap<={gd}", True, (1, 2), gd, 3, (3, 5), 12.0, 1.3, -0.05, 2))
    for h_lbl, (h0, h1) in [("3_4B", (3, 4)), ("3_5B", (3, 5)), ("2_5B", (2, 5)), ("4_5B", (4, 5)), ("3_6B", (3, 6))]:
        grid.append((f"RB_H{h_lbl}", True, (1, 2), 8, 3, (h0, h1), 12.0, 1.3, -0.05, 2))
        grid.append((f"RA_H{h_lbl}", False, (1, 2), 8, 3, (h0, h1), 12.0, 1.3, -0.05, 2))
    for wc in (None, -0.03, -0.04, -0.05, -0.06, -0.07):
        grid.append((f"RB_wc={wc}", True, (1, 2), 8, 3, (3, 5), 12.0, 1.3, wc, 2))
    for hc in (1, 2, 3):
        grid.append((f"RB_hold={hc}", True, (1, 2), 8, 3, (3, 5), 12.0, 1.3, -0.05, hc))
    for amt_min in (0.0, 3.0, 5.0, 8.0):
        grid.append((f"RB_amt>={amt_min:g}", True, (1, 2), 8, 3, (3, 5), 12.0, 1.3, -0.05, 2))
        # filter applied below
    rows = []
    for lbl, is_cl, pst, gd, _, (h0, h1), sp_hi, mt_lo, wc, hc in grid:
        amt_thr = float(lbl.split(">=")[1]) if lbl.startswith("RB_amt>=") else 0.0
        msk = (
            pool["a14_t_ok"] & (pool["wave_class"] == "PreWave_1_8d") & pool["pre_stk"].isin(list(pst))
            & (pool["gap_days"] <= gd) & pool["streak"].between(h0, h1)
            & (pool["sp10_t"] > 0.0) & (pool["sp10_t"] <= sp_hi)
            & (pool["mkt_t"] >= mt_lo) & (pool["t_amt_yi"] >= amt_thr)
        )
        tdf = _build_trades(pool, stk_map, imaps, is_cl, {"hold_cap": hc, "zt_ride": False, "weak_open_cut": wc}, msk)
        m25 = ls.eval_d15(tdf, cal, c3_px, c3_ret, d2prev, "2025-01-01", "2026-12-14", 1, 80)
        m26 = ls.eval_d15(tdf, cal, c3_px, c3_ret, d2prev, "2026-01-01", "2026-12-14", 1, 80)
        m25_120 = ls.eval_d15(tdf, cal, c3_px, c3_ret, d2prev, "2025-01-01", "2026-12-14", 1, 120)
        rows.append({
            "pert_id": lbl, "is_close": is_cl, "n_25_26": m25["n_raw"], "wr_25_26%": m25["wr%"],
            "avg80_25_26%": m25["avg%"], "nav80_25_26": m25["nav"], "nav120_25_26": m25_120["nav"],
            "ex1_80_25_26": m25["ex1_nav"], "n_26": m26["n_raw"], "avg80_26%": m26["avg%"], "nav80_26": m26["nav"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    bms, c3_px, c3_ret, d2prev = lp.load_indices()
    cal = sorted(c3_px.keys())
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in cal], dtype=np.float64) for k in ("60", "00")}
    pool = pd.read_parquet(lp.CACHE_DIR / "prewave_mother_pool.parquet")
    ohlc = pd.read_parquet(lp.CACHE_DIR / "prewave_cand_ohlc.parquet")
    stk_map = ls.build_stk_dict(ohlc, cal)
    del ohlc

    a14 = pool["a14_t_ok"] & (pool["sp10_t"] > 0.0) & (pool["sp10_t"] <= 12.0)
    pw12 = (pool["wave_class"] == "PreWave_1_8d") & pool["pre_stk"].isin([1, 2])
    pwall = pool["wave_class"] == "PreWave_1_8d"
    fb = pool["wave_class"] == "Clean_FlatBase"
    cfg_opt = {"hold_cap": 2, "zt_ride": False, "weak_open_cut": -0.05}
    cfg_pure = {"hold_cap": 2, "zt_ride": False, "weak_open_cut": None}

    specs = [
        ("RB_Core_PW12_3_5B_1.3T_WC5", True, cfg_opt, a14 & pw12 & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
        ("RB_Core_PW12_3_5B_1.3T_Fix", True, cfg_pure, a14 & pw12 & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
        ("RB_Core_PW12_3_5B_AllMkt_WC5", True, cfg_opt, a14 & pw12 & pool["streak"].between(3, 5)),
        ("RB_Wide_PWAll_3_5B_1.3T_WC5", True, cfg_opt, a14 & pwall & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
        ("RB_Wide_PWAll_2_5B_1.3T_WC5", True, cfg_opt, a14 & pwall & pool["streak"].between(2, 5) & (pool["mkt_t"] >= 1.3)),
        ("RB_Wide_PWAll_2_5B_1.3T_Fix", True, cfg_pure, a14 & pwall & pool["streak"].between(2, 5) & (pool["mkt_t"] >= 1.3)),
        ("RA_Core_PW12_3_5B_1.3T_WC5", False, cfg_opt, a14 & pw12 & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
        ("RA_Wide_PWAll_3_5B_1.3T_WC5", False, cfg_opt, a14 & pwall & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
        ("RAW_10cm_Near12_RouteB", True, cfg_pure, a14),
        ("RAW_FlatBase_Near12_RouteB", True, cfg_pure, a14 & fb),
        ("RAW_10cm_Near12_RouteA", False, cfg_pure, a14),
    ]
    all_rows, cands_dict = [], {}
    for nm, is_cl, cfg, msk in specs:
        tdf = _build_trades(pool, stk_map, imaps, is_cl, cfg, msk)
        cands_dict[nm] = tdf
        tdf.to_parquet(lp.CACHE_DIR / f"trades_{nm}.parquet", index=False)
        all_rows.extend(_eval_all_windows(tdf, cal, c3_px, c3_ret, d2prev, nm))

    d15_df = pd.DataFrame(all_rows)
    d15_df.to_csv(lp.OUT_DIR / "stage3_oos_d15_matrix.csv", index=False)
    ortho_df = _run_ortho_audit({k: v for k, v in cands_dict.items() if not k.startswith("RAW_")}, cal)
    ortho_df.to_csv(lp.OUT_DIR / "stage3_orthogonality.csv", index=False)
    pert_df = _run_50_perturbations(pool, stk_map, imaps, cal, c3_px, c3_ret, d2prev)
    pert_df.to_csv(lp.OUT_DIR / "stage4_50_perturbations.csv", index=False)

    # Leave-One-Out Ablation on RB_Core & RA_Core
    abl_specs = [
        ("RB_FULL_PW12_3_5B_1.3T_WC5", True, cfg_opt, a14 & pw12 & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
        ("ABL_Drop_PreWave(IncludeFlat)", True, cfg_opt, a14 & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
        ("ABL_Drop_Streak<=5(Include>=6B)", True, cfg_opt, a14 & pw12 & (pool["streak"] >= 3) & (pool["mkt_t"] >= 1.3)),
        ("ABL_Drop_Sp10<=12(ToSp<=20%)", True, cfg_opt, pool["a14_t_ok"] & (pool["sp10_t"] > 0) & (pool["sp10_t"] <= 20.0) & pw12 & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
        ("ABL_Drop_Mkt>=1.3T", True, cfg_opt, a14 & pw12 & pool["streak"].between(3, 5)),
        ("ABL_Drop_WC5(Pure_H2_Fix)", True, cfg_pure, a14 & pw12 & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
        ("ABL_Drop_H2Fix(Use_H1_ZT)", True, {"hold_cap": 1, "zt_ride": True, "weak_open_cut": -0.05}, a14 & pw12 & pool["streak"].between(3, 5) & (pool["mkt_t"] >= 1.3)),
    ]
    abl_rows = []
    for nm, is_cl, cfg, msk in abl_specs:
        tdf = _build_trades(pool, stk_map, imaps, is_cl, cfg, msk)
        abl_rows.extend(_eval_all_windows(tdf, cal, c3_px, c3_ret, d2prev, nm))
    pd.DataFrame(abl_rows).to_csv(lp.OUT_DIR / "stage4_ablation.csv", index=False)

    print(f"[step3 DONE in {time.time()-t0:.1f}s] pert_rows={len(pert_df)}")
    print("\n=== STAGE 3 BLIND 2026 OOS & M3 (2025-2026) D15 ===")
    show = d15_df[d15_df["window"].isin(["P1_21_24", "P2_2025", "P3_2026_OOS", "P4_2026H2", "P5_2610_Plus", "M3_25_26"])]
    print(show[["candidate", "window", "n_raw", "wr80%", "avg80%", "dew80%", "nav80x", "ex1_80x", "ex3_80x", "nav120x", "mdd80%", "c300x", "ex300_80pp"]].to_string(index=False))
    print("\n=== 2026 TRADES DETAIL (RB_Wide_PWAll_2_5B_1.3T_WC5 & RA_Wide_PWAll_3_5B_1.3T_WC5) ===")
    for k in ("RB_Core_PW12_3_5B_1.3T_WC5", "RB_Wide_PWAll_2_5B_1.3T_WC5", "RA_Core_PW12_3_5B_1.3T_WC5", "RA_Wide_PWAll_3_5B_1.3T_WC5"):
        t26 = cands_dict[k][cands_dict[k]["buy_date"] >= "2026-01-01"]
        print(f"-- {k} (n={len(t26)}) --")
        if not t26.empty:
            print(t26[["orig_sig_date", "buy_date", "exit_date", "code6", "name", "streak", "pre_stk", "sp10_t", "mkt_t", "exit_reason", "net_ret_080", "net_ret_120"]].to_string(index=False))


if __name__ == "__main__":
    main()
