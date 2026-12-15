#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_2026_sensitivity_and_trades.py — Task 1: 2026-only sensitivity & complete 2026-07+ trade list."""
from __future__ import annotations

import json, os, sys, time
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
import _lib_transient as lt  # noqa: E402
import _lib_prewave as lp  # noqa: E402
import _lib_sim as ls  # noqa: E402


def _build_trades_2026(
    pool_26: pd.DataFrame, stk_map: dict, imaps: dict,
    entry_close: bool, exit_cfg: dict[str, Any], mask: pd.Series,
) -> pd.DataFrame:
    sub = pool_26[mask].copy()
    if sub.empty:
        return pd.DataFrame()
    recs: list[dict[str, Any]] = []
    for r in sub.itertuples(index=False):
        if not r.t1_is_next_td:
            continue
        if not entry_close:
            if r.t1_is_st or (r.t1_is_yizi and r.t1_is_zt) or r.t1_open_ret >= 0.095:
                continue
            rank_amt, orig_sd, mkt_use = float(r.t_amt_yi), r.sig_date, float(r.mkt_t)
        else:
            if r.t1_is_st or r.t1_is_zt or r.t1_is_dt or (not r.a14_t1_ok):
                continue
            rank_amt, orig_sd, mkt_use = float(r.t1_amt_yi), r.t1_date, float(r.mkt_t)
        stk = stk_map.get(r.code6)
        if not stk or r.t1_date not in stk["d2i"]:
            continue
        bi = stk["d2i"][r.t1_date]
        ex = ls.sim_trade_daily(stk, bi, entry_close, imaps[r.code6[:2]], exit_cfg)
        if not ex.get("ok"):
            continue
        recs.append({
            **ex, "sig_date": orig_sd, "orig_sig_date": r.sig_date,
            "code6": r.code6, "name": r.name, "streak": int(r.streak),
            "pre_stk": int(r.pre_stk), "gap_days": int(r.gap_days),
            "sp10_t": float(r.sp10_t), "sp30_t": float(r.sp30_t),
            "mkt_t": mkt_use, "t_amt_yi": rank_amt,
            "t1_open_ret": float(r.t1_open_ret), "t1_ret": float(r.t1_ret),
            "t1_c_gt_o": bool(r.t1_c_gt_o), "t1_is_zt": bool(r.t1_is_zt),
        })
    if not recs:
        return pd.DataFrame()
    return pd.DataFrame(recs).sort_values(["buy_date", "t_amt_yi", "code6"], ascending=[True, False, True]).drop_duplicates(["buy_date", "code6"]).reset_index(drop=True)


def _eval_3win(df: pd.DataFrame, cal_26: list[str], c3_px: dict, c3_ret: dict, d2prev: dict, label: str, group: str) -> list[dict[str, Any]]:
    rows = []
    for wn, lo, hi in lt.WINDOWS_2026:
        m80 = ls.eval_d15(df, cal_26, c3_px, c3_ret, d2prev, lo, hi, 1, 80)
        m120 = ls.eval_d15(df, cal_26, c3_px, c3_ret, d2prev, lo, hi, 1, 120)
        geo_ex80 = round(m80["nav"] / max(m80["c300x"], 1e-9), 4)
        geo_ex120 = round(m120["nav"] / max(m120["c300x"], 1e-9), 4)
        rows.append({
            "group": group, "variant": label, "window": wn, "lo": lo, "hi": hi,
            "n_raw": m80["n_raw"], "n_slot": m80["n_slot"], "wr80%": m80["wr%"], "wr120%": m120["wr%"],
            "avg80%": m80["avg%"], "avg120%": m120["avg%"], "med80%": m80["med%"],
            "dew80%": m80["dew%"], "dew120%": m120["dew%"], "dew_ex300_pp": m80["dew_ex300_pp"],
            "plr80": m80["plr"], "nav80x": m80["nav"], "nav120x": m120["nav"],
            "mdd80%": m80["mdd%"], "mdd120%": m120["mdd%"],
            "c300x": m80["c300x"], "geo_ex300_80x": geo_ex80, "geo_ex300_120x": geo_ex120,
            "ex300_80_pp": m80["ex300_pp"], "ex300_120_pp": m120["ex300_pp"],
        })
    return rows


def main() -> None:
    t0 = time.time()
    pkg = lt.load_or_build_2026_s6_ext(force=False)
    cal_full, cal_26 = pkg["cal_full"], pkg["cal_2026"]
    bms, c3_px, c3_ret, d2prev = lp.load_indices()
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in cal_full], dtype=np.float64) for k in ("60", "00")}

    pool = pd.read_parquet(lt.PREV_PW / "_cache/prewave_mother_pool.parquet")
    pool_26 = pool[pool["t1_date"] >= "2026-01-01"].copy().reset_index(drop=True)
    oh = pd.read_parquet(lt.PREV_PW / "_cache/prewave_cand_ohlc.parquet")
    oh_26 = oh[oh["date"] >= "2025-12-01"].copy().reset_index(drop=True)
    stk_map = ls.build_stk_dict(oh_26, cal_full)

    base_a14 = pool_26["a14_t_ok"] & (pool_26["sp10_t"] > 0.0)
    pw_all = pool_26["wave_class"] == "PreWave_1_8d"
    pw_12 = pw_all & pool_26["pre_stk"].isin([1, 2])
    m_13t = pool_26["mkt_t"] >= 1.3

    sens_rows: list[dict[str, Any]] = []
    # 1. Streak x sp10 x PWAll/PW12 x Mkt1.3T/AllMkt (Route A, T+2 close + WC5)
    base_ex = {"hold_cap": 2, "zt_ride": False, "weak_open_cut": -0.05}
    for pw_tag, pw_m in [("PWAll", pw_all), ("PW12", pw_12)]:
        for mkt_tag, mm in [("1.3T", m_13t), ("AllMkt", pd.Series(True, index=pool_26.index))]:
            for h_tag, hm in [("3_5B", pool_26["streak"].between(3, 5)), ("3_6B", pool_26["streak"].between(3, 6)), ("4_6B", pool_26["streak"].between(4, 6))]:
                for sp in (10.0, 12.0, 15.0):
                    lbl = f"RA_{pw_tag}_{h_tag}_sp{int(sp)}_{mkt_tag}_T2_WC5"
                    df = _build_trades_2026(pool_26, stk_map, imaps, False, base_ex, base_a14 & pw_m & hm & (pool_26["sp10_t"] <= sp) & mm)
                    sens_rows.extend(_eval_3win(df, cal_26, c3_px, c3_ret, d2prev, lbl, "1_Entry_Streak_Sp10"))

    # 2. Entry mode comparison: 09:25 vs 14:55 (AllNoZT vs Green->Red->Yang c_gt_o)
    for pw_tag, pw_m in [("PWAll", pw_all), ("PW12", pw_12)]:
        for h_tag, hm in [("3_5B", pool_26["streak"].between(3, 5)), ("3_6B", pool_26["streak"].between(3, 6))]:
            for sp in (12.0, 15.0):
                m_c = base_a14 & pw_m & hm & (pool_26["sp10_t"] <= sp) & m_13t
                df_rb_zt = _build_trades_2026(pool_26, stk_map, imaps, True, {"hold_cap": 2, "zt_ride": True}, m_c & pool_26["t1_c_gt_o"])
                df_rb_all = _build_trades_2026(pool_26, stk_map, imaps, True, {"hold_cap": 2, "zt_ride": True}, m_c)
                sens_rows.extend(_eval_3win(df_rb_zt, cal_26, c3_px, c3_ret, d2prev, f"RB_CgtO_{pw_tag}_{h_tag}_sp{int(sp)}_1.3T_T2ZT", "2_Entry_0925_vs_1455"))
                sens_rows.extend(_eval_3win(df_rb_all, cal_26, c3_px, c3_ret, d2prev, f"RB_AllBreak_{pw_tag}_{h_tag}_sp{int(sp)}_1.3T_T2ZT", "2_Entry_0925_vs_1455"))

    # 3. Exit matrix on RA_PWAll_3_5B_sp12_1.3T & RA_PW12_3_5B_sp12_1.3T & RA_PWAll_3_6B_sp12_1.3T
    ex_specs = [
        ("T1_Fix", {"hold_cap": 1, "zt_ride": False}),
        ("T1_ZTRide", {"hold_cap": 1, "zt_ride": True}),
        ("T1_Fix_WC5", {"hold_cap": 1, "zt_ride": False, "weak_open_cut": -0.05}),
        ("T2_Fix", {"hold_cap": 2, "zt_ride": False}),
        ("T2_ZTRide", {"hold_cap": 2, "zt_ride": True}),
        ("T2_Fix_WC5", {"hold_cap": 2, "zt_ride": False, "weak_open_cut": -0.05}),
        ("T2_ZTRide_WC5", {"hold_cap": 2, "zt_ride": True, "weak_open_cut": -0.05}),
        ("T3_Fix", {"hold_cap": 3, "zt_ride": False}),
        ("T3_ZTRide", {"hold_cap": 3, "zt_ride": True}),
        ("T3_Fix_WC5", {"hold_cap": 3, "zt_ride": False, "weak_open_cut": -0.05}),
        ("T2_Abn95", {"hold_cap": 2, "zt_ride": False, "abn_dev": 0.95}),
        ("T2_Abn95_WC5", {"hold_cap": 2, "zt_ride": False, "abn_dev": 0.95, "weak_open_cut": -0.05}),
        ("T2_Abn99", {"hold_cap": 2, "zt_ride": False, "abn_dev": 0.99}),
        ("T2_Abn99_WC5", {"hold_cap": 2, "zt_ride": False, "abn_dev": 0.99, "weak_open_cut": -0.05}),
    ]
    for p_lbl, m_sub in [
        ("PWAll_3_5B_sp12_1.3T", base_a14 & pw_all & pool_26["streak"].between(3, 5) & (pool_26["sp10_t"] <= 12.0) & m_13t),
        ("PW12_3_5B_sp12_1.3T", base_a14 & pw_12 & pool_26["streak"].between(3, 5) & (pool_26["sp10_t"] <= 12.0) & m_13t),
        ("PWAll_3_6B_sp12_1.3T", base_a14 & pw_all & pool_26["streak"].between(3, 6) & (pool_26["sp10_t"] <= 12.0) & m_13t),
    ]:
        for ex_lbl, ex_cfg in ex_specs:
            df_ex = _build_trades_2026(pool_26, stk_map, imaps, False, ex_cfg, m_sub)
            sens_rows.extend(_eval_3win(df_ex, cal_26, c3_px, c3_ret, d2prev, f"RA_{p_lbl}__{ex_lbl}", "3_Exit_Matrix"))

    # Save sensitivity table & full 2026 trade ledgers for key variants
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(CUR / "step1_2026_sensitivity.csv", index=False)

    # Save exact trade ledgers for primary RA_Wide, RA_Core, RA_3_6B_sp15, RB_Wide
    key_variants = {
        "RA_Wide_PWAll_3_5B_sp12_1.3T_WC5": (False, base_ex, base_a14 & pw_all & pool_26["streak"].between(3, 5) & (pool_26["sp10_t"] <= 12.0) & m_13t),
        "RA_Core_PW12_3_5B_sp12_1.3T_WC5": (False, base_ex, base_a14 & pw_12 & pool_26["streak"].between(3, 5) & (pool_26["sp10_t"] <= 12.0) & m_13t),
        "RA_Wide_3_6B_sp15_1.3T_WC5": (False, base_ex, base_a14 & pw_all & pool_26["streak"].between(3, 6) & (pool_26["sp10_t"] <= 15.0) & m_13t),
        "RA_Wide_PWAll_3_5B_sp12_1.3T_T3_WC5": (False, {"hold_cap": 3, "zt_ride": False, "weak_open_cut": -0.05}, base_a14 & pw_all & pool_26["streak"].between(3, 5) & (pool_26["sp10_t"] <= 12.0) & m_13t),
        "RB_Wide_3_6B_sp15_1.3T": (True, {"hold_cap": 2, "zt_ride": True}, base_a14 & pw_all & pool_26["streak"].between(3, 6) & (pool_26["sp10_t"] <= 15.0) & m_13t),
    }
    all_tr_rows = []
    for vname, (ec, cfg, mm) in key_variants.items():
        d_tr = _build_trades_2026(pool_26, stk_map, imaps, ec, cfg, mm)
        if not d_tr.empty:
            d_tr.to_parquet(lt.CACHE_DIR / f"tr26_{vname}.parquet", index=False)
            d_copy = d_tr.copy()
            d_copy.insert(0, "variant", vname)
            all_tr_rows.append(d_copy)
    df_all_tr = pd.concat(all_tr_rows, ignore_index=True) if all_tr_rows else pd.DataFrame()
    df_all_tr.to_csv(CUR / "step1_2026_key_trades.csv", index=False)

    # Print concise summary for W1_2610_Plus, W2_2607_Plus, W3_2026_Full
    print(f"[step1 DONE in {time.time()-t0:.1f}s] sens_rows={len(df_sens)}")
    print("\n=== Key Entry Sensitivity (2026-10+ & 2026-07+ & 2026Full, 80bps/120bps) ===")
    show = df_sens[df_sens["variant"].isin([
        "RA_PWAll_3_5B_sp12_1.3T_T2_WC5", "RA_PW12_3_5B_sp12_1.3T_T2_WC5",
        "RA_PWAll_3_5B_sp10_1.3T_T2_WC5", "RA_PWAll_3_5B_sp15_1.3T_T2_WC5",
        "RA_PWAll_3_6B_sp12_1.3T_T2_WC5", "RA_PWAll_3_6B_sp15_1.3T_T2_WC5",
        "RA_PWAll_4_6B_sp12_1.3T_T2_WC5", "RA_PWAll_4_6B_sp15_1.3T_T2_WC5",
        "RA_PWAll_3_5B_sp12_AllMkt_T2_WC5",
        "RB_CgtO_PWAll_3_5B_sp12_1.3T_T2ZT", "RB_AllBreak_PWAll_3_5B_sp12_1.3T_T2ZT",
        "RB_AllBreak_PWAll_3_6B_sp15_1.3T_T2ZT",
    ])]
    print(show[["variant","window","n_raw","n_slot","wr80%","avg80%","avg120%","dew80%","nav80x","nav120x","mdd80%","c300x","ex300_80_pp","ex300_120_pp"]].to_string(index=False))

    print("\n=== Exit Matrix (RA_PWAll_3_5B_sp12_1.3T, W1_2610_Plus & W3_2026_Full) ===")
    ex_show = df_sens[(df_sens["group"]=="3_Exit_Matrix") & df_sens["variant"].str.startswith("RA_PWAll_3_5B_sp12_1.3T__") & df_sens["window"].isin(["W1_2610_Plus","W3_2026_Full"])]
    print(ex_show[["variant","window","n_raw","wr80%","avg80%","avg120%","nav80x","nav120x","mdd80%","ex300_80_pp"]].to_string(index=False))

    print("\n=== ALL 2026-07-01..2026-12-14 trades across key variants ===")
    h2_tr = df_all_tr[df_all_tr["buy_date"] >= "2026-07-01"]
    print(h2_tr[["variant","sig_date","buy_date","exit_date","code6","name","streak","pre_stk","gap_days","sp10_t","t1_open_ret","exit_reason","net_ret_080","net_ret_120"]].to_string(index=False))


if __name__ == "__main__":
    main()
