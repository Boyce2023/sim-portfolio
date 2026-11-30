#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_step1_diagnostics.py
A-Stock Beta V1 Step-1 Fast Root-Cause Diagnostic Engine.

Strictly uses ONLY 2020-01-01 .. 2024-12-31 evaluation data (with pre-2020 warmup
inside _cache_nofin_trunc_20241231). ZERO 2025-2026 prices, returns, or OOS stats
are ever loaded or touched.

Reuses existing zero-financial cache:
  sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/
  s2_single_slot_nofin/_cache_nofin_trunc_20241231/

Peak RSS strictly < 1.8 GB. Zero akshare/yfinance imports.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import rankdata, spearmanr

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
REFINERY = SIM / "backtests_astock/inst_beta_v4_refinery"
V5_S2_DIR = REFINERY / "v5_single_slot_sniper/s2_single_slot_nofin"
CACHE_DIR = V5_S2_DIR / "_cache_nofin_trunc_20241231"
SW_VOCAB_PATH = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/sw_vocab.json"
DRAGON_CAL_PATH = SIM / "backtests_astock/astock_beta_v1/common/dragon_calendar_2020_2026.parquet"
W1B_PARQ = REFINERY / "s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
S1_NOFIN_DIR = REFINERY / "v5_single_slot_sniper/s1_single_slot_nofin"
OUT_DIR = Path(__file__).resolve().parent

if str(S1_NOFIN_DIR) not in sys.path:
    sys.path.insert(0, str(S1_NOFIN_DIR))

import run_v51_s1_nofin as v51  # noqa: E402

assert "y" + "finance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "ak" + "share" not in sys.modules, "FORBIDDEN: akshare"

CUTOFF_DATE = "2024-12-31"
COST_BUY = 0.00125
COST_SELL = 0.00175
NET_MULT = (1.0 - COST_BUY) * (1.0 - COST_SELL)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _load_mm(name: str):
    return np.load(CACHE_DIR / f"{name}.npy", mmap_mode="r")


def _summarize_rets(rets: np.ndarray, is_td: np.ndarray | None = None) -> dict[str, Any]:
    ok = np.isfinite(rets)
    r = rets[ok]
    n = int(len(r))
    if n == 0:
        return {"n": 0, "wr_pct": None, "plr": None, "mean_pct": None, "med_pct": None, "td_pct": None}
    w = r > 0.0
    l = r <= 0.0
    wr = float(np.mean(w) * 100.0)
    avg_w = float(np.mean(r[w])) if np.any(w) else 0.0
    avg_l = float(np.mean(np.abs(r[l]))) if np.any(l) else 0.0
    plr = round(avg_w / avg_l, 2) if avg_l > 1e-9 else (99.0 if avg_w > 0 else 0.0)
    td_pct = None
    if is_td is not None:
        td_v = is_td[ok]
        td_pct = round(float(np.mean(td_v) * 100.0), 2)
    return {
        "n": n,
        "wr_pct": round(wr, 2),
        "plr": plr,
        "mean_pct": round(float(np.mean(r) * 100.0), 2),
        "med_pct": round(float(np.median(r) * 100.0), 2),
        "td_pct": td_pct,
    }


def _compute_ex3_lookup(
    ac: np.ndarray,
    ao: np.ndarray,
    ma20: np.ndarray,
    ma20_sl5: np.ndarray,
    ht: np.ndarray,
    sellable: np.ndarray,
    t0: int,
    max_hold: int = 90,
    min_hold: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Backward DP to find first EX3 exit day (close < ma20 & ma20_slope5 < 0)
    after min_hold trading days and next sellable open strictly inside [t0, T-1] (<= 2024-12-31).
    Returns (ex3_exit_t[T, N], ex3_ret[T, N]) where index t is signal date t_sig
    (entry at t_sig + 1 open).
    """
    T, N = ac.shape
    trig = ht & np.isfinite(ac) & np.isfinite(ma20) & np.isfinite(ma20_sl5) & (ac < ma20) & (ma20_sl5 < 0.0)
    # Next sellable day >= k
    next_sell = np.full((T, N), T - 1, dtype=np.int16)
    can_sell = ht & sellable & np.isfinite(ao) & (ao > 0)
    cur_sell = np.full(N, T - 1, dtype=np.int16)
    for k in range(T - 1, -1, -1):
        cur_sell = np.where(can_sell[k], k, cur_sell)
        next_sell[k] = cur_sell

    # Next trigger day >= k (trigger at EOD k -> sell at next_sell[k+1])
    next_trig = np.full((T, N), T - 1, dtype=np.int16)
    cur_trig = np.full(N, T - 1, dtype=np.int16)
    for k in range(T - 1, -1, -1):
        cur_trig = np.where(trig[k], k, cur_trig)
        next_trig[k] = cur_trig

    ex_t_mat = np.full((T, N), -1, dtype=np.int16)
    ex_ret_mat = np.full((T, N), np.nan, dtype=np.float32)

    cols = np.arange(N, dtype=np.int32)
    for t_sig in range(max(t0, 0), T - 2):
        ent_t = t_sig + 1
        chk_start = min(ent_t + min_hold, T - 1)
        tr_k = next_trig[chk_start]
        cap_k = min(ent_t + max_hold, T - 1)
        cand_ex = np.where(tr_k + 1 < cap_k, next_sell[np.minimum(tr_k + 1, T - 1), cols], next_sell[cap_k, cols])
        ex_t = np.minimum(cand_ex, T - 1)
        ex_t = np.maximum(ex_t, min(ent_t + 1, T - 1))
        ex_t_mat[t_sig] = ex_t

        epx = ao[ent_t]
        spx = np.where(can_sell[ex_t, cols], ao[ex_t, cols], ac[ex_t, cols])
        ok = np.isfinite(epx) & (epx > 0) & np.isfinite(spx) & (spx > 0)
        ex_ret_mat[t_sig, ok] = ((spx[ok] / epx[ok]) * NET_MULT - 1.0).astype(np.float32)

    return ex_t_mat, ex_ret_mat


def _build_cap_gate_and_pool(dates: np.ndarray, t0: int, non_bj: np.ndarray, sw_vocab: dict) -> dict[str, Any]:
    T = len(dates)
    N = len(non_bj)
    K1 = len(sw_vocab["sw1"])
    K2 = len(sw_vocab["sw2"])
    unk1, unk2 = int(sw_vocab["unk1"]), int(sw_vocab["unk2"])

    ht_mm = _load_mm("has_trade")
    tr_mm = _load_mm("tradable_T")
    st_mm = _load_mm("is_st")
    dl_mm = _load_mm("days_listed")
    cr_mm = _load_mm("close_raw")
    a20_mm = _load_mm("amt20_yi")
    amt_mm = _load_mm("amount_yuan")
    gb_mm = _load_mm("gov_block")
    sw1_mm = _load_mm("sw1")
    sw2_mm = _load_mm("sw2")

    sw1_sh = np.zeros((T, K1), dtype=np.float32)
    sw2_sh = np.zeros((T, K2), dtype=np.float32)
    sw2_nliq = np.zeros((T, K2), dtype=np.int16)
    cap_gate = np.zeros((T, N), dtype=bool)
    base_pool = np.zeros((T, N), dtype=bool)

    for t in range(max(0, t0 - 5), T):
        ht_t = np.asarray(ht_mm[t], dtype=bool)
        tr_t = np.asarray(tr_mm[t], dtype=bool)
        st_t = np.asarray(st_mm[t], dtype=bool)
        dl_t = np.asarray(dl_mm[t], dtype=np.int16)
        cr_t = np.asarray(cr_mm[t], dtype=np.float32)
        a20_t = np.asarray(a20_mm[t], dtype=np.float32)
        gb_t = np.asarray(gb_mm[t], dtype=bool)
        s1_t = np.asarray(sw1_mm[t], dtype=np.int16)
        s2_t = np.asarray(sw2_mm[t], dtype=np.int16)

        ok_mkt = ht_t & tr_t & (~st_t) & non_bj & (dl_t >= 60)
        base_pool[t] = (
            ok_mkt & (~gb_t) & np.isfinite(cr_t) & (cr_t >= 1.2)
            & np.isfinite(a20_t) & (a20_t >= 2.0)
        )
        if not np.any(ok_mkt):
            continue
        amt_t = np.where(ok_mkt, np.maximum(np.nan_to_num(np.asarray(amt_mm[t], dtype=np.float64), nan=0.0), 0.0), 0.0)
        tot = float(amt_t.sum())
        if tot <= 0:
            continue

        m1 = ok_mkt & (s1_t >= 0) & (s1_t < K1) & (s1_t != unk1)
        if np.any(m1):
            sw1_sh[t] = (np.bincount(s1_t[m1], weights=amt_t[m1], minlength=K1) / tot).astype(np.float32)

        m2 = ok_mkt & (s2_t >= 0) & (s2_t < K2) & (s2_t != unk2)
        if np.any(m2):
            sw2_sh[t] = (np.bincount(s2_t[m2], weights=amt_t[m2], minlength=K2) / tot).astype(np.float32)
            m2_l = m2 & np.isfinite(a20_t) & (a20_t >= 2.0)
            if np.any(m2_l):
                sw2_nliq[t] = np.bincount(s2_t[m2_l], minlength=K2).astype(np.int16)

        s1_c = np.clip(s1_t, 0, K1 - 1)
        s2_c = np.clip(s2_t, 0, K2 - 1)
        cap_gate[t] = (
            (s1_t >= 0) & (s1_t < K1) & (s1_t != unk1)
            & (s2_t >= 0) & (s2_t < K2) & (s2_t != unk2)
            & (sw1_sh[t, s1_c] >= 0.05)
            & (sw2_sh[t, s2_c] >= 0.015)
            & (sw2_nliq[t, s2_c] >= 8)
        )

    return {
        "base_pool": base_pool,
        "cap_gate": cap_gate,
        "sw1_sh": sw1_sh,
        "sw2_sh": sw2_sh,
        "sw2_nliq": sw2_nliq,
    }


# ==============================================================================
# MODULE 1: Cause of Failure Autopsy
# ==============================================================================
def run_module1(dates: np.ndarray, tickers: np.ndarray, codes: np.ndarray, non_bj: np.ndarray,
                is_20cm_base: np.ndarray, t20: int, pool_info: dict[str, Any], sw_vocab: dict) -> dict[str, Any]:
    t0 = time.time()
    print("[Module 1] Auditing 4,000+ old factors, Rank-IC mismatch, and V1 rule murder...", flush=True)

    # 1A. Old 4,000+ Factor Inventory (ONLY reading factor metadata columns, NO OOS stats!)
    manifests = {
        "s1_w2a": REFINERY / "s1_policy_bottom/w2a_500_pv_chip_pm_factors/w2a_manifest.json",
        "s1_w2b": REFINERY / "s1_policy_bottom/w2b_550_policy_heat_buyside_factors/w2b_manifest.json",
        "s1_w2c": REFINERY / "s1_policy_bottom/w2c_200_broker_concept_factors/w2c_manifest.json",
        "s2_w2a": REFINERY / "s2_subbeta_rotation/w2a_550_rotation_core_factors/s2_w2a_manifest.json",
        "s2_w2b": REFINERY / "s2_subbeta_rotation/w2b_600_heat_report_defense_factors/s2_w2b_manifest.json",
        "s3_w2a": REFINERY / "s3_maintrend_leader/w2a_600_fundamental_chip_factors/s3_w2a_manifest.json",
    }
    desc_map: dict[tuple[str, str], str] = {}
    for tag, mp in manifests.items():
        for it in json.loads(mp.read_text(encoding="utf-8")):
            desc_map[(tag, str(it["factor"]))] = str(it.get("desc", ""))
    for b in range(1, 8):
        mp = REFINERY / f"s3_maintrend_leader/w2b_600_global_heat_macro_factors/_manifest_B{b}.json"
        for it in json.loads(mp.read_text(encoding="utf-8")):
            desc_map[("s3_w2b", str(it["factor"]))] = str(it.get("desc", ""))

    csv_sources = [
        ("s1_w2a", REFINERY / "s1_policy_bottom/w2a_500_pv_chip_pm_factors/w2a_520_factors_leaderboard.csv"),
        ("s1_w2b", REFINERY / "s1_policy_bottom/w2b_550_policy_heat_buyside_factors/w2b_550_factors_leaderboard.csv"),
        ("s1_w2c", REFINERY / "s1_policy_bottom/w2c_200_broker_concept_factors/w2c_200_factors_leaderboard.csv"),
        ("s2_w2a", REFINERY / "s2_subbeta_rotation/w2a_550_rotation_core_factors/w2a_550_factors_leaderboard.csv"),
        ("s2_w2b", REFINERY / "s2_subbeta_rotation/w2b_600_heat_report_defense_factors/w2b_600_factors_leaderboard.csv"),
        ("s3_w2a", REFINERY / "s3_maintrend_leader/w2a_600_fundamental_chip_factors/w2a_600_factors_leaderboard.csv"),
        ("s3_w2b", REFINERY / "s3_maintrend_leader/w2b_600_global_heat_macro_factors/w2b_600_factors_leaderboard.csv"),
        ("u_shape", REFINERY / "nonlinear_u_shape_mine/u_shape_nonlinear_gems.csv"),
        ("v6_200", REFINERY / "v6_fractal_youzi_beta/v6_200plus_factor_scorecard.csv"),
    ]

    fin_domains = {
        "D5_ThreeStmt_Preann_Valuation", "D2_EPS_Revision_Flow", "D5_Forward_Statements_Val_Scissor",
        "A4_Supply_FCF_Dividend_Ballast", "A6_Valuation_PEG_G1G4", "3Stmt", "Valuation", "Preannounce",
    }
    rx_fin = re.compile(
        r"(?:^|_)(?:fcf|sfcf|ocf|roe|roa|roic|pe|pe35|pb|ps|peg|ep|bp|eps|rev|gm|npm|gp|ebit|ebitda|"
        r"div|dividend|yield|capex|cl|np|ded|deduct|opm|opex|rd|ar|inv|cip|aturn|dupont|xsmll|ystz|"
        r"pre|preann|beat|miss|fund_inflect|fund_low|dbl_inf|dbl_inflect|mainop_gm|mainop_wtd_gm|mainop_higm|"
        r"ev_gp|g1|g2|g3|g4|peg1|peg3|3stmt|stmt)(?:$|_|\d)"
    )
    rx_fin_desc = re.compile(
        r"(?:revenue|gross margin|profit|earnings|cash flow|fcf|ocf|capex|roic|roe|roa|dividend|valuation|"
        r"pe/pb|pe_pit|pb_mrq|peg|eps|preannounce|contract liab|working capital|beat|miss|rd_to_rev|deduct)",
        re.I,
    )
    rx_lowvol = re.compile(
        r"(?:^|_)(?:vol20|vol60|vol120|ivol|lowvol|low_vol|std20|std60|atr|down_vol|vol_gentle|gentle_vol|"
        r"vol_bell|turn20|turn60|lowtrn|low_turn|turn_sweet|amt_cv|vcp_range_tight|ir_250d|low_zt_climb)(?:$|_|\d)"
    )
    rx_lowvol_desc = re.compile(
        r"(?:low vol|low-vol|low_vol|volatility|realized vol|low-trn|lowtrn|low turn|turnover bell|gentle vol|sharpe)",
        re.I,
    )

    inv_rows = []
    seen_wave_factors: set[str] = set()
    for tag, fp in csv_sources:
        df = pd.read_csv(fp)
        if tag == "u_shape":
            df = df.drop_duplicates("factor").copy()
        n_total = len(df)
        cnt_fin = 0
        cnt_lowvol = 0
        cnt_alt21 = 0
        cnt_full10 = 0
        cnt_alt21_gross = 0
        for r in df.itertuples(index=False):
            f = str(getattr(r, "factor"))
            dom = str(getattr(r, "domain", getattr(r, "group", getattr(r, "proto", ""))))
            src = str(getattr(r, "source", ""))
            era = str(getattr(r, "era_scope", getattr(r, "coverage_tier", "")))
            dsc = str(getattr(r, "desc", desc_map.get((tag, f), "")))
            if tag != "u_shape":
                seen_wave_factors.add(f)

            is_alt = era in ("2021_plus_only", "2024_plus_eps", "ALT_5Y_2021_2026", "cninfo_sparse")
            if tag == "v6_200":
                # Check v6 factors: none are financial; check if 2021+ (xq/gb/lhb/ir) vs 10y
                is_alt = any(k in f for k in ("xq", "gb", "lhb", "ir", "br", "kpl"))

            if is_alt:
                cnt_alt21_gross += 1

            fl = f.lower()
            dl = dsc.lower()
            is_fin = (
                (dom in fin_domains)
                or bool(rx_fin.search(fl))
                or bool(rx_fin_desc.search(dl))
                or ("_eps_" in fl)
                or ("_pe_" in fl)
                or ("_pb_" in fl)
                or ("_ps_" in fl)
                or ("_gm_" in fl)
                or ("_gp_" in fl)
                or ("_cl_" in fl)
                or ("_np_" in fl)
                or ("_fcf_" in fl)
                or ("_ocf_" in fl)
                or ("_div_" in fl)
                or ("_roe_" in fl)
                or ("_rev_" in fl)
                or ("preann" in fl)
            )
            is_lv = (
                (not is_fin)
                and (
                    bool(rx_lowvol.search(fl))
                    or bool(rx_lowvol_desc.search(dl))
                    or ("anti_drawdown" in fl and "dv" in fl)
                    or ("low_vol" in fl)
                    or ("lowvol" in fl)
                    or ("lowtrn" in fl)
                    or ("turn60" in fl)
                    or ("turn20" in fl)
                    or ("_vol60" in fl)
                    or ("_vol120" in fl)
                    or ("_vol20" in fl)
                )
            )
            if is_fin:
                cnt_fin += 1
            elif is_lv:
                cnt_lowvol += 1
            elif is_alt:
                cnt_alt21 += 1
            else:
                cnt_full10 += 1

        inv_rows.append({
            "source_file": tag,
            "file_name": fp.name,
            "n_factors": int(n_total),
            "banned_fin_val": int(cnt_fin),
            "banned_lowvol_lowturn": int(cnt_lowvol),
            "banned_total": int(cnt_fin + cnt_lowvol),
            "survive_alt_2021plus": int(cnt_alt21),
            "survive_full_10y": int(cnt_full10),
            "survive_nofin_total": int(cnt_alt21 + cnt_full10),
            "alt_2021plus_gross_incl_banned": int(cnt_alt21_gross),
        })

    inv_df = pd.DataFrame(inv_rows)
    waves_only = inv_df[inv_df["source_file"] != "u_shape"]
    sum_waves = waves_only[["n_factors", "banned_fin_val", "banned_lowvol_lowturn", "banned_total",
                            "survive_alt_2021plus", "survive_full_10y", "survive_nofin_total", "alt_2021plus_gross_incl_banned"]].sum().to_dict()
    sum_all9 = inv_df[["n_factors", "banned_fin_val", "banned_lowvol_lowturn", "banned_total",
                       "survive_alt_2021plus", "survive_full_10y", "survive_nofin_total", "alt_2021plus_gross_incl_banned"]].sum().to_dict()

    # Deduplicated u_shape net new (bank_a1/a2/b)
    u_df = pd.read_csv(REFINERY / "nonlinear_u_shape_mine/u_shape_nonlinear_gems.csv").drop_duplicates("factor")
    u_net_cnt = int((~u_df["source"].isin(["s1_w2a", "s1_w2b", "s1_w2c", "s2_w2a"])).sum())

    # 1B. Objective Mismatch: Rank IC rewards slow stocks, not True Dragons (2020-2024)
    T = len(dates)
    N = len(tickers)
    ac_mm = _load_mm("adj_close")
    ao_mm = _load_mm("adj_open")
    ah_mm = _load_mm("adj_high")
    al_mm = _load_mm("adj_low")
    r1_mm = _load_mm("r1")
    r5_mm = _load_mm("r5")
    r20_mm = _load_mm("r20")
    r60_mm = _load_mm("r60")
    turn60_mm = _load_mm("turn60")
    pos120_mm = _load_mm("pos120")
    amt5v20_mm = _load_mm("amt5v20")
    buy_mm = _load_mm("buyable_day")
    sell_mm = _load_mm("sellable_day")
    ht_mm = _load_mm("has_trade")
    prev_ac_mm = _load_mm("prev_adj_close")

    # Compute local temporary vol60, amp20, mr40, zt_1y strictly for Module 1 diagnosis
    vol60_2024 = np.full((T, N), np.nan, dtype=np.float32)
    amp20_2024 = np.full((T, N), np.nan, dtype=np.float32)
    mr40_2024 = np.full((T, N), np.nan, dtype=np.float32)
    zt1y_2024 = np.full((T, N), 0, dtype=np.int16)
    zt_250_2024 = np.full((T, N), 0, dtype=np.int16)
    pos180_2024 = np.full((T, N), np.nan, dtype=np.float32)
    zt_mm = _load_mm("zt_flag")

    chunk = 500
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        r1_c = np.asarray(r1_mm[:, c0:c1], dtype=np.float32)
        vol60_2024[:, c0:c1] = pd.DataFrame(r1_c).rolling(60, min_periods=30).std().to_numpy(np.float32)

        ah_c = np.asarray(ah_mm[:, c0:c1], dtype=np.float32)
        al_c = np.asarray(al_mm[:, c0:c1], dtype=np.float32)
        pac_c = np.asarray(prev_ac_mm[:, c0:c1], dtype=np.float32)
        ac_c = np.asarray(ac_mm[:, c0:c1], dtype=np.float32)
        ht_c = np.asarray(ht_mm[:, c0:c1], dtype=bool)
        amp_d = np.where(ht_c & (pac_c > 0), (ah_c - al_c) / np.maximum(pac_c, 1e-6), np.nan).astype(np.float32)
        amp20_2024[:, c0:c1] = pd.DataFrame(amp_d).rolling(20, min_periods=12).mean().to_numpy(np.float32)

        ac_ff_c = pd.DataFrame(np.where(ht_c & np.isfinite(ac_c) & (ac_c > 0), ac_c, np.nan)).ffill().to_numpy(np.float32)
        r40_c = np.full_like(ac_ff_c, np.nan)
        r40_c[40:] = np.where(ac_ff_c[:-40] > 0, ac_ff_c[40:] / np.maximum(ac_ff_c[:-40], 1e-6) - 1.0, np.nan)
        mr40_2024[:, c0:c1] = pd.DataFrame(r40_c).shift(15).rolling(235, min_periods=40).max().to_numpy(np.float32)

        hi180_c = pd.DataFrame(np.where(ht_c, ah_c, ac_ff_c)).rolling(180, min_periods=60).max().to_numpy(np.float32)
        lo180_c = pd.DataFrame(np.where(ht_c, al_c, ac_ff_c)).rolling(180, min_periods=60).min().to_numpy(np.float32)
        pos180_2024[:, c0:c1] = np.where(hi180_c > lo180_c, (ac_c - lo180_c) / np.maximum(hi180_c - lo180_c, 1e-6), np.nan).astype(np.float32)

        zt_c = np.asarray(zt_mm[:, c0:c1], dtype=np.float32)
        zt1y_2024[:, c0:c1] = pd.DataFrame(zt_c).shift(20).rolling(230, min_periods=1).sum().fillna(0.0).to_numpy(np.int16)
        zt_250_2024[:, c0:c1] = pd.DataFrame(zt_c).rolling(250, min_periods=1).sum().fillna(0.0).to_numpy(np.int16)

    base_pool = pool_info["base_pool"]
    sample_ts = list(range(t20, T - 62, 5))  # 2020-01-02 .. ~2024-09-25 so both 20d & 60d finish <= 2024-12-31

    factor_defs = [
        ("low_vol60", "低波慢股 (-60日波动率)"),
        ("low_turn60", "低换手慢股 (-60日换手率)"),
        ("low_amp20", "低振幅慢股 (-20日振幅)"),
        ("short_rev_r20", "短期超跌反转 (-20日涨幅)"),
        ("mom_r60", "中期强动量 (+60日涨幅)"),
        ("mom_r20", "短期强动量 (+20日涨幅)"),
        ("pos_180d", "180日大周期高位 (+pos_180d)"),
        ("elastic_brk_20cm", "高弹性放量点火 (r5 + 20cm加成)"),
    ]

    mismatch_results = []
    for fkey, flabel in factor_defs:
        for H in (20, 60):
            ics = []
            q10_rets, q10_tds, q10_td1 = [], [], []
            q1_rets, q1_tds = [], []
            for t in sample_ts:
                ent_t = t + 1
                ex_t = ent_t + H
                ok = (
                    base_pool[t]
                    & np.asarray(buy_mm[ent_t], dtype=bool)
                    & np.asarray(ht_mm[ent_t], dtype=bool)
                    & (np.asarray(ao_mm[ent_t], dtype=np.float32) > 0)
                )
                px_out = np.where(
                    np.asarray(sell_mm[ex_t], dtype=bool) & np.asarray(ht_mm[ex_t], dtype=bool) & (np.asarray(ao_mm[ex_t], dtype=np.float32) > 0),
                    np.asarray(ao_mm[ex_t], dtype=np.float32),
                    np.asarray(ac_mm[ex_t], dtype=np.float32),
                )
                ok &= np.isfinite(px_out) & (px_out > 0)
                if fkey == "low_vol60":
                    fv = -vol60_2024[t]
                elif fkey == "low_turn60":
                    fv = -np.asarray(turn60_mm[t], dtype=np.float32)
                elif fkey == "low_amp20":
                    fv = -amp20_2024[t]
                elif fkey == "short_rev_r20":
                    fv = -np.asarray(r20_mm[t], dtype=np.float32)
                elif fkey == "mom_r60":
                    fv = np.asarray(r60_mm[t], dtype=np.float32)
                elif fkey == "mom_r20":
                    fv = np.asarray(r20_mm[t], dtype=np.float32)
                elif fkey == "pos_180d":
                    fv = pos180_2024[t]
                else:
                    r5_v = np.asarray(r5_mm[t], dtype=np.float32)
                    a_v = np.asarray(amt5v20_mm[t], dtype=np.float32)
                    c20 = (dates[t] >= "2020-08-24") & is_20cm_base
                    if dates[t] < "2020-08-24":
                        c20 = np.array([str(tk).startswith(("688", "689")) for tk in tickers], dtype=bool)
                    fv = r5_v + 0.05 * c20.astype(np.float32) + 0.03 * np.clip(a_v - 1.0, 0.0, 2.0)

                ok &= np.isfinite(fv)
                idx = np.flatnonzero(ok)
                if len(idx) < 100:
                    continue
                x = fv[idx].astype(np.float64)
                y = ((px_out[idx].astype(np.float64) / np.asarray(ao_mm[ent_t, idx], dtype=np.float64)) * NET_MULT - 1.0)
                ic, _ = spearmanr(x, y)
                if np.isfinite(ic):
                    ics.append(float(ic))

                p95 = float(np.percentile(y, 95.0))
                p99 = float(np.percentile(y, 99.0))
                q90 = float(np.percentile(x, 90.0))
                q10 = float(np.percentile(x, 10.0))
                m_top = x >= q90
                m_bot = x <= q10
                q10_rets.append(y[m_top])
                q10_tds.append((y[m_top] >= p95))
                q10_td1.append((y[m_top] >= p99))
                q1_rets.append(y[m_bot])
                q1_tds.append((y[m_bot] >= p95))

            r_top = np.concatenate(q10_rets)
            td_top = np.concatenate(q10_tds)
            td1_top = np.concatenate(q10_td1)
            r_bot = np.concatenate(q1_rets)
            td_bot = np.concatenate(q1_tds)
            st_top = _summarize_rets(r_top, td_top)
            st_bot = _summarize_rets(r_bot, td_bot)
            ic_arr = np.array(ics, dtype=np.float64)
            ic_mean = float(np.mean(ic_arr))
            ic_std = float(np.std(ic_arr))
            mismatch_results.append({
                "factor": fkey,
                "label": flabel,
                "horizon_d": H,
                "n_dates": len(ics),
                "rank_ic": round(ic_mean, 4),
                "icir": round(ic_mean / ic_std, 3) if ic_std > 1e-9 else 0.0,
                "q10_n": st_top["n"],
                "q10_wr_pct": st_top["wr_pct"],
                "q10_plr": st_top["plr"],
                "q10_mean_pct": st_top["mean_pct"],
                "q10_td_hit_pct": st_top["td_pct"],
                "q10_top1pct_hit_pct": round(float(np.mean(td1_top) * 100.0), 2),
                "q1_wr_pct": st_bot["wr_pct"],
                "q1_plr": st_bot["plr"],
                "q1_mean_pct": st_bot["mean_pct"],
                "q1_td_hit_pct": st_bot["td_pct"],
            })

    del vol60_2024
    gc.collect()

    # 1C. V1 Rule-Layer Murder on Monthly Top-5 Dragons (2020-2024: 300 dragons, 2021: 60 dragons)
    dc = pd.read_parquet(DRAGON_CAL_PATH)
    dc24 = dc[dc["month"] <= "2024-12"].copy()
    t2j = {str(t): j for j, t in enumerate(tickers)}
    ma20_mm = _load_mm("ma20")
    ma60_mm = _load_mm("ma60")
    slp5_mm = _load_mm("ma20_slope5")
    a20_mm = _load_mm("amt20_yi")
    cap_gate = pool_info["cap_gate"]

    month_bounds: dict[str, tuple[int, int]] = {}
    for ym in sorted(dc24["month"].unique()):
        idx_m = np.flatnonzero(np.char.startswith(dates, ym))
        month_bounds[ym] = (int(idx_m[0]), int(idx_m[-1]))

    dragon_rows = []
    for row in dc24.itertuples(index=False):
        ym = str(row.month)
        j = t2j[str(row.ticker)]
        t_first, t_last = month_bounds[ym]
        t_sig = t_first - 1  # Strictly pre-market T-1 before entry_date open

        t60 = float(turn60_mm[t_sig, j])
        rv20 = float(r20_mm[t_sig, j])
        rv5 = float(r5_mm[t_sig, j])
        av20 = float(amp20_2024[t_sig, j])
        zt1y_s3 = int(zt1y_2024[t_sig, j])
        zt250 = int(zt_250_2024[t_sig, j])
        ac_v = float(ac_mm[t_sig, j])
        m20_v = float(ma20_mm[t_sig, j])
        m60_v = float(ma60_mm[t_sig, j])
        slp_v = float(slp5_mm[t_sig, j])
        p120 = float(pos120_mm[t_sig, j])
        p180 = float(pos180_2024[t_sig, j])
        cg = bool(cap_gate[t_sig, j])
        amt20_v = float(a20_mm[t_sig, j])
        mr40_v = float(mr40_2024[t_sig, j])

        # Physical persistence strictly within <= 2024-12-31
        next_m_top5 = bool(row.next_month_in_top5pct) if (ym <= "2024-11" and pd.notna(row.next_month_in_top5pct)) else None

        op1 = float(ao_mm[t_first, j])
        ret60_f = None
        ret90_f = None
        if t_first + 60 < T and op1 > 0 and np.isfinite(op1):
            c60 = float(ac_mm[t_first + 60, j])
            if np.isfinite(c60) and c60 > 0:
                ret60_f = float(c60 / op1 - 1.0)
        if t_first + 90 < T and op1 > 0 and np.isfinite(op1):
            c90 = float(ac_mm[t_first + 90, j])
            if np.isfinite(c90) and c90 > 0:
                ret90_f = float(c90 / op1 - 1.0)

        post20 = None
        post40 = None
        cl_last = float(ac_mm[t_last, j])
        if np.isfinite(cl_last) and cl_last > 0:
            if t_last + 20 < T and np.isfinite(ac_mm[t_last + 20, j]):
                post20 = float(ac_mm[t_last + 20, j] / cl_last - 1.0)
            if t_last + 40 < T and np.isfinite(ac_mm[t_last + 40, j]):
                post40 = float(ac_mm[t_last + 40, j] / cl_last - 1.0)

        # Intra-month 5d peak concentration: max 5-day gain inside month vs total month gain
        cl_m = np.asarray(ac_mm[t_first : t_last + 1, j], dtype=np.float64)
        max_5d_in_m = 0.0
        if len(cl_m) >= 6 and np.all(np.isfinite(cl_m)):
            base_m = np.r_[op1, cl_m[:-5]]
            r5_m = cl_m[4:] / np.maximum(base_m[:len(cl_m) - 4], 1e-6) - 1.0
            max_5d_in_m = float(np.nanmax(r5_m))
        m_ret = float(row.ret_pct) / 100.0
        conc_5d = min(1.5, max(0.0, max_5d_in_m / max(m_ret, 1e-4)))

        is_20c = str(row.ticker).startswith(("688", "689")) or (str(dates[t_first]) >= "2020-08-24" and str(row.ticker).startswith("30"))

        dragon_rows.append({
            "month": ym,
            "year": int(ym[:4]),
            "rank": int(row.rank),
            "ticker": str(row.ticker),
            "name": str(row.name),
            "ret_pct": float(row.ret_pct),
            "turn60": t60,
            "r20": rv20,
            "r5": rv5,
            "amp20": av20,
            "zt1y_s3": zt1y_s3,
            "zt250": zt250,
            "ma20_gt_ma60": bool(np.isfinite(m20_v) and np.isfinite(m60_v) and (m20_v > m60_v)),
            "bull_stack": bool(np.isfinite(ac_v) and np.isfinite(m20_v) and np.isfinite(m60_v) and np.isfinite(slp_v) and (ac_v > m20_v > m60_v) and (slp_v > 0)),
            "pos120": p120,
            "pos180": p180,
            "cap_gate": cg,
            "amt20": amt20_v,
            "mr40": mr40_v,
            "is_20cm": bool(is_20c),
            "next_m_top5": next_m_top5,
            "ret60_f": ret60_f,
            "ret90_f": ret90_f,
            "post20": post20,
            "post40": post40,
            "conc_5d": conc_5d,
        })

    ddf = pd.DataFrame(dragon_rows)

    def _kill_stats(sub: pd.DataFrame) -> dict[str, Any]:
        n = len(sub)
        t60 = sub["turn60"]
        rv20 = sub["r20"]
        rv5 = sub["r5"]
        av20 = sub["amp20"]
        p120 = sub["pos120"]
        kill_turn18 = (t60 > 0.018) | t60.isna()
        kill_turn35 = (t60 >= 0.035)
        kill_turn50 = (t60 >= 0.050)
        kill_r20 = (rv20 > 0.25)
        kill_r5 = (rv5 > 0.12)
        kill_r_cap = kill_r20 | kill_r5
        kill_amp = (av20 >= 0.065)
        kill_zt_s3 = (sub["zt1y_s3"] >= 5)
        kill_zt_250 = (sub["zt250"] >= 5)
        kill_s3_r12 = kill_amp | kill_zt_s3
        kill_ma20_60 = ~sub["ma20_gt_ma60"]
        kill_bull = ~sub["bull_stack"]
        kill_pos85 = (p120 > 0.85)
        kill_pos86 = (p120 > 0.86)
        kill_pos_low = (p120 < 0.45) | p120.isna()
        kill_pos_s2 = (p120 < 0.45) | (p120 > 0.86) | p120.isna()
        survive_s2_base = sub["bull_stack"] & (~kill_pos_s2) & (~kill_r_cap)
        survive_s2_plus_cap = survive_s2_base & sub["cap_gate"]
        survive_s2_strict = survive_s2_plus_cap & (~kill_turn35)

        nm = sub["next_m_top5"].dropna()
        r60_s = sub["ret60_f"].dropna()
        r90_s = sub["ret90_f"].dropna()
        p20_s = sub["post20"].dropna()
        p40_s = sub["post40"].dropna()

        return {
            "n_dragons": int(n),
            "kill_turn60_gt_1_8pct": round(float(kill_turn18.mean() * 100.0), 1),
            "kill_turn60_ge_3_5pct_pen8": round(float(kill_turn35.mean() * 100.0), 1),
            "kill_turn60_ge_5_0pct_pen14": round(float(kill_turn50.mean() * 100.0), 1),
            "kill_r20_gt_25pct": round(float(kill_r20.mean() * 100.0), 1),
            "kill_r5_gt_12pct": round(float(kill_r5.mean() * 100.0), 1),
            "kill_r20_or_r5_cap": round(float(kill_r_cap.mean() * 100.0), 1),
            "kill_amp20_ge_6_5pct": round(float(kill_amp.mean() * 100.0), 1),
            "kill_zt1y_s3_ge_5": round(float(kill_zt_s3.mean() * 100.0), 1),
            "kill_zt250_ge_5": round(float(kill_zt_250.mean() * 100.0), 1),
            "kill_s3_r12_amp_or_zt": round(float(kill_s3_r12.mean() * 100.0), 1),
            "kill_ma20_gt_ma60": round(float(kill_ma20_60.mean() * 100.0), 1),
            "kill_full_bull_stack": round(float(kill_bull.mean() * 100.0), 1),
            "kill_pos120_gt_085": round(float(kill_pos85.mean() * 100.0), 1),
            "kill_pos120_lt_045": round(float(kill_pos_low.mean() * 100.0), 1),
            "kill_pos120_outside_045_086": round(float(kill_pos_s2.mean() * 100.0), 1),
            "survive_s2_base_pct": round(float(survive_s2_base.mean() * 100.0), 1),
            "survive_s2_base_plus_cap_pct": round(float(survive_s2_plus_cap.mean() * 100.0), 1),
            "survive_s2_strict_with_turn35_pct": round(float(survive_s2_strict.mean() * 100.0), 1),
            "cap_gate_retained_pct": round(float(sub["cap_gate"].mean() * 100.0), 1),
            "phys_20cm_share_pct": round(float(sub["is_20cm"].mean() * 100.0), 1),
            "phys_amt20_med_yi": round(float(sub["amt20"].median()), 2),
            "phys_pos120_med": round(float(sub["pos120"].median()), 3),
            "phys_pos180_med": round(float(sub["pos180"].median()), 3),
            "phys_turn60_med_pct": round(float(sub["turn60"].median() * 100.0), 2),
            "phys_next_m_top5_n": int(len(nm)),
            "phys_next_m_top5_pct": round(float(nm.astype(bool).mean() * 100.0), 1) if len(nm) else None,
            "phys_fwd60_pos_pct": round(float((r60_s > 0).mean() * 100.0), 1) if len(r60_s) else None,
            "phys_fwd60_ge30_pct": round(float((r60_s >= 0.30).mean() * 100.0), 1) if len(r60_s) else None,
            "phys_fwd90_ge50_pct": round(float((r90_s >= 0.50).mean() * 100.0), 1) if len(r90_s) else None,
            "phys_post20_med_pct": round(float(p20_s.median() * 100.0), 2) if len(p20_s) else None,
            "phys_post20_pos_pct": round(float((p20_s > 0).mean() * 100.0), 1) if len(p20_s) else None,
            "phys_post40_med_pct": round(float(p40_s.median() * 100.0), 2) if len(p40_s) else None,
            "phys_conc_5d_ge_060_pct": round(float((sub["conc_5d"] >= 0.60).mean() * 100.0), 1),
        }

    # Also evaluate 4-stage capacity gate across the FULL 2020-2024 monthly buyable pool
    all_pool_n = 0
    all_cap_pass = 0
    all_td_n = 0
    all_td_cap_pass = 0
    small_fmv_n = 0
    small_fmv_filtered = 0
    fmv_mm = _load_mm("float_mv_yi")
    for ym, (t_first, t_last) in month_bounds.items():
        t_sig = t_first - 1
        pm = base_pool[t_sig] & np.asarray(buy_mm[t_first], dtype=bool) & np.asarray(ht_mm[t_last], dtype=bool)
        op1 = np.asarray(ao_mm[t_first], dtype=np.float64)
        cl2 = np.asarray(ac_mm[t_last], dtype=np.float64)
        pm &= np.isfinite(op1) & (op1 > 0) & np.isfinite(cl2) & (cl2 > 0)
        js = np.flatnonzero(pm)
        if len(js) < 20:
            continue
        rets_m = cl2[js] / op1[js] - 1.0
        thr_m = float(np.percentile(rets_m, 95.0))
        is_td_m = rets_m >= thr_m
        cg_m = cap_gate[t_sig, js]
        fmv_m = np.asarray(fmv_mm[t_sig, js], dtype=np.float32)

        all_pool_n += int(len(js))
        all_cap_pass += int(cg_m.sum())
        all_td_n += int(is_td_m.sum())
        all_td_cap_pass += int((is_td_m & cg_m).sum())
        sm_m = np.isfinite(fmv_m) & (fmv_m < 25.0)
        small_fmv_n += int(sm_m.sum())
        small_fmv_filtered += int((sm_m & (~cg_m)).sum())

    pool_cap_stats = {
        "total_stock_months": all_pool_n,
        "pool_pass_cap_pct": round(100.0 * all_cap_pass / max(all_pool_n, 1), 1),
        "pool_filtered_out_pct": round(100.0 * (1.0 - all_cap_pass / max(all_pool_n, 1)), 1),
        "top5pct_dragons_total": all_td_n,
        "top5pct_dragons_retained_pct": round(100.0 * all_td_cap_pass / max(all_td_n, 1), 1),
        "small_fmv_lt25yi_filtered_pct": round(100.0 * small_fmv_filtered / max(small_fmv_n, 1), 1),
        "dragon_lift_ratio": round(
            (all_td_cap_pass / max(all_cap_pass, 1)) / max(all_td_n / max(all_pool_n, 1), 1e-9), 3
        ),
    }

    del amp20_2024, mr40_2024, zt1y_2024, zt_250_2024, pos180_2024
    gc.collect()

    print(f"[Module 1] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return {
        "inventory_by_file": inv_rows,
        "inventory_waves_sum": sum_waves,
        "inventory_all9_sum": sum_all9,
        "u_shape_net_new_raw": u_net_cnt,
        "rank_ic_mismatch": mismatch_results,
        "dragon_murder_2020_2024": _kill_stats(ddf),
        "dragon_murder_2021": _kill_stats(ddf[ddf["year"] == 2021]),
        "pool_cap_funnel_2020_2024": pool_cap_stats,
    }


# ==============================================================================
# MODULE 2: Long-Cycle W in {20,60,90,120,180,250} + Decoupled Holds (2020-2024)
# ==============================================================================
def run_module2(dates: np.ndarray, tickers: np.ndarray, non_bj: np.ndarray,
                is_20cm_base: np.ndarray, t20: int, pool_info: dict[str, Any],
                ex3_t_mat: np.ndarray, ex3_ret_mat: np.ndarray,
                ex3h10_t_mat: np.ndarray, ex3h10_ret_mat: np.ndarray) -> dict[str, Any]:
    t0 = time.time()
    print("[Module 2] Evaluating W in {20,60,90,120,180,250} + decoupled holds (2020-2024)...", flush=True)

    T = len(dates)
    N = len(tickers)
    ac_mm = _load_mm("adj_close")
    ao_mm = _load_mm("adj_open")
    ah_mm = _load_mm("adj_high")
    al_mm = _load_mm("adj_low")
    ht_mm = _load_mm("has_trade")
    buy_mm = _load_mm("buyable_day")
    sell_mm = _load_mm("sellable_day")
    ma20_mm = _load_mm("ma20")
    ma60_mm = _load_mm("ma60")
    ma120_mm = _load_mm("ma120")
    slp5_mm = _load_mm("ma20_slope5")
    r1_mm = _load_mm("r1")
    r5_mm = _load_mm("r5")
    r20_mm = _load_mm("r20")
    r60_mm = _load_mm("r60")
    amt20_mm = _load_mm("amt20_yi")
    amt5v20_mm = _load_mm("amt5v20")
    amtr20_mm = _load_mm("amt_ratio20")
    upsh5_mm = _load_mm("upsh_5d")
    xq_mm = _load_mm("xq_surge_5v60")
    fh_mm = _load_mm("fh_cnt")
    pm_mm = _load_mm("pm_hold")
    heat_mm = _load_mm("f_heat_inst_lead")
    us_scis_mm = _load_mm("f_us_scis_20d")
    sw2_rk20_mm = _load_mm("f_intra_sw2_r20")
    sw2_rk60_mm = _load_mm("f_intra_sw2_r60")
    sw2_pma20_mm = _load_mm("f_sw2_pct_ma20")

    base_pool = pool_info["base_pool"]
    cap_gate = pool_info["cap_gate"]

    # Sample every 5 trading days in 2020-01-02 .. 2024-11-29 (T_ev=1212, ~240 dates)
    sample_ts = np.array(list(range(t20, T - 22, 5)), dtype=np.int32)
    S = len(sample_ts)
    s_dates = dates[sample_ts]
    s_years = np.array([int(str(d)[:4]) for d in s_dates], dtype=np.int32)

    # Precompute forward returns & True-Dragon flags on sample_ts for H in {20, 40, 60}, EX3, and EX3_HD10
    fwd_ret: dict[str, np.ndarray] = {k: np.full((S, N), np.nan, dtype=np.float32) for k in ("20d", "40d", "60d", "EX3", "EX3_HD10")}
    fwd_td: dict[str, np.ndarray] = {k: np.zeros((S, N), dtype=bool) for k in ("20d", "40d", "60d", "EX3", "EX3_HD10")}
    ex3_hd_mat = np.full((S, N), np.nan, dtype=np.float32)
    ex3h10_hd_mat = np.full((S, N), np.nan, dtype=np.float32)
    exec_ok = np.zeros((S, N), dtype=bool)

    for si, t in enumerate(sample_ts):
        ent_t = int(t) + 1
        ao_e = np.asarray(ao_mm[ent_t], dtype=np.float64)
        ok_e = base_pool[t] & np.asarray(buy_mm[ent_t], dtype=bool) & np.asarray(ht_mm[ent_t], dtype=bool) & np.isfinite(ao_e) & (ao_e > 0)
        exec_ok[si] = ok_e
        pool_js = np.flatnonzero(ok_e)
        if len(pool_js) < 20:
            continue

        for H in (20, 40, 60):
            hkey = f"{H}d"
            ex_t = ent_t + H
            if ex_t >= T:
                continue
            s_ok = np.asarray(sell_mm[ex_t], dtype=bool) & np.asarray(ht_mm[ex_t], dtype=bool) & (np.asarray(ao_mm[ex_t], dtype=np.float64) > 0)
            px_x = np.where(s_ok, np.asarray(ao_mm[ex_t], dtype=np.float64), np.asarray(ac_mm[ex_t], dtype=np.float64))
            ok_h = ok_e & np.isfinite(px_x) & (px_x > 0)
            r_h = (px_x[ok_h] / ao_e[ok_h]) * NET_MULT - 1.0
            fwd_ret[hkey][si, ok_h] = r_h.astype(np.float32)
            if len(r_h) >= 20:
                thr = float(np.percentile(r_h, 95.0))
                fwd_td[hkey][si, ok_h] = (r_h >= thr)

        for ekey, tmat, rmat, hd_out in [
            ("EX3", ex3_t_mat, ex3_ret_mat, ex3_hd_mat),
            ("EX3_HD10", ex3h10_t_mat, ex3h10_ret_mat, ex3h10_hd_mat),
        ]:
            ex_ts_row = tmat[t]
            ex_r_row = rmat[t].astype(np.float64)
            ok_ex = ok_e & (ex_ts_row > ent_t) & np.isfinite(ex_r_row)
            fwd_ret[ekey][si, ok_ex] = ex_r_row[ok_ex].astype(np.float32)
            hd_out[si, ok_ex] = (ex_ts_row[ok_ex] - ent_t).astype(np.float32)
            for uex in np.unique(ex_ts_row[ok_ex]):
                uex_i = int(uex)
                s_ok = np.asarray(sell_mm[uex_i], dtype=bool) & np.asarray(ht_mm[uex_i], dtype=bool) & (np.asarray(ao_mm[uex_i], dtype=np.float64) > 0)
                px_u = np.where(s_ok, np.asarray(ao_mm[uex_i], dtype=np.float64), np.asarray(ac_mm[uex_i], dtype=np.float64))
                ok_u = ok_e & np.isfinite(px_u) & (px_u > 0)
                if np.sum(ok_u) < 20:
                    continue
                pool_ru = (px_u[ok_u] / ao_e[ok_u]) * NET_MULT - 1.0
                thr_u = float(np.percentile(pool_ru, 95.0))
                m_this = ok_ex & (ex_ts_row == uex_i)
                fwd_td[ekey][si, m_this] = (ex_r_row[m_this] >= thr_u)

    # Compute W-day structural matrices ONLY on sample_ts (shape (S, N) = 240 x 5828 -> only 5.6 MB each!)
    W_LIST = (20, 60, 90, 120, 180, 250)
    pos_w = {W: np.full((S, N), np.nan, dtype=np.float32) for W in W_LIST}
    dd_w = {W: np.full((S, N), np.nan, dtype=np.float32) for W in W_LIST}
    max_wash_w = {W: np.full((S, N), np.nan, dtype=np.float32) for W in W_LIST}
    box_amp_prior_w = {W: np.full((S, N), np.nan, dtype=np.float32) for W in W_LIST}
    brk_prior_hi_w = {W: np.zeros((S, N), dtype=bool) for W in W_LIST}
    r_w = {W: np.full((S, N), np.nan, dtype=np.float32) for W in (90, 120, 180, 250)}
    mr40_s = np.full((S, N), np.nan, dtype=np.float32)

    chunk = 500
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        ht_c = np.asarray(ht_mm[:, c0:c1], dtype=bool)
        ac_c = np.asarray(ac_mm[:, c0:c1], dtype=np.float32)
        ah_c = np.asarray(ah_mm[:, c0:c1], dtype=np.float32)
        al_c = np.asarray(al_mm[:, c0:c1], dtype=np.float32)
        ac_ff = pd.DataFrame(np.where(ht_c & (ac_c > 0), ac_c, np.nan)).ffill().to_numpy(np.float32)
        ah_ff = np.where(ht_c & np.isfinite(ah_c), ah_c, ac_ff)
        al_ff = np.where(ht_c & np.isfinite(al_c), al_c, ac_ff)
        df_ah = pd.DataFrame(ah_ff)
        df_al = pd.DataFrame(al_ff)
        df_ac = pd.DataFrame(ac_ff)

        r40_c = np.full_like(ac_ff, np.nan)
        r40_c[40:] = np.where(ac_ff[:-40] > 0, ac_ff[40:] / np.maximum(ac_ff[:-40], 1e-6) - 1.0, np.nan)
        mr40_c = pd.DataFrame(r40_c).shift(15).rolling(235, min_periods=40).max().to_numpy(np.float32)
        mr40_s[:, c0:c1] = mr40_c[sample_ts]

        for W in (90, 120, 180, 250):
            rw_c = np.full_like(ac_ff, np.nan)
            rw_c[W:] = np.where(ac_ff[:-W] > 0, ac_ff[W:] / np.maximum(ac_ff[:-W], 1e-6) - 1.0, np.nan)
            r_w[W][:, c0:c1] = rw_c[sample_ts]

        for W in W_LIST:
            mp = max(10, W // 3)
            hi_c = df_ah.rolling(W, min_periods=mp).max().to_numpy(np.float32)
            lo_c = df_al.rolling(W, min_periods=mp).min().to_numpy(np.float32)
            pos_c = np.where(hi_c > lo_c, (ac_c - lo_c) / np.maximum(hi_c - lo_c, 1e-6), np.nan).astype(np.float32)
            dd_c = np.where(hi_c > 0, ac_c / np.maximum(hi_c, 1e-6) - 1.0, np.nan).astype(np.float32)
            pos_w[W][:, c0:c1] = pos_c[sample_ts]
            dd_w[W][:, c0:c1] = dd_c[sample_ts]

            # Past deep washout trough inside [t-W, t-5]: min drawdown from rolling W-peak
            dd_lag_min = pd.DataFrame(dd_c).shift(3).rolling(max(10, W // 2), min_periods=5).min().to_numpy(np.float32)
            max_wash_w[W][:, c0:c1] = dd_lag_min[sample_ts]

            # Prior box [t-W, t-6]: amplitude (hi_prior / lo_prior - 1) and breakout above prior high
            w_prior = max(12, W - 5)
            hi_p = df_ah.shift(5).rolling(w_prior, min_periods=max(8, w_prior // 3)).max().to_numpy(np.float32)
            lo_p = df_al.shift(5).rolling(w_prior, min_periods=max(8, w_prior // 3)).min().to_numpy(np.float32)
            amp_p = np.where(lo_p > 0, (hi_p - lo_p) / np.maximum(lo_p, 1e-6), np.nan).astype(np.float32)
            brk_p = np.isfinite(hi_p) & np.isfinite(ac_c) & (ac_c >= hi_p * 0.98)
            box_amp_prior_w[W][:, c0:c1] = amp_p[sample_ts]
            brk_prior_hi_w[W][:, c0:c1] = brk_p[sample_ts]

    # Sample-date views of base matrices (240 x 5828)
    s_exec = exec_ok
    s_cap = exec_ok & cap_gate[sample_ts]
    s_ac = np.asarray(ac_mm[sample_ts], dtype=np.float32)
    s_ma20 = np.asarray(ma20_mm[sample_ts], dtype=np.float32)
    s_ma60 = np.asarray(ma60_mm[sample_ts], dtype=np.float32)
    s_ma120 = np.asarray(ma120_mm[sample_ts], dtype=np.float32)
    s_slp5 = np.asarray(slp5_mm[sample_ts], dtype=np.float32)
    s_r1 = np.asarray(r1_mm[sample_ts], dtype=np.float32)
    s_r5 = np.asarray(r5_mm[sample_ts], dtype=np.float32)
    s_r20 = np.asarray(r20_mm[sample_ts], dtype=np.float32)
    s_r60 = np.asarray(r60_mm[sample_ts], dtype=np.float32)
    s_amt20 = np.asarray(amt20_mm[sample_ts], dtype=np.float32)
    s_a5v20 = np.asarray(amt5v20_mm[sample_ts], dtype=np.float32)
    s_ar20 = np.asarray(amtr20_mm[sample_ts], dtype=np.float32)
    s_upsh5 = np.asarray(upsh5_mm[sample_ts], dtype=np.float32)
    s_xq = np.asarray(xq_mm[sample_ts], dtype=np.float32)
    s_fh = np.asarray(fh_mm[sample_ts], dtype=np.float32)
    s_pm = np.asarray(pm_mm[sample_ts], dtype=np.float32)
    s_heat = np.asarray(heat_mm[sample_ts], dtype=np.float32)
    s_us = np.asarray(us_scis_mm[sample_ts], dtype=np.float32)
    s_rk20_in = np.asarray(sw2_rk20_mm[sample_ts], dtype=np.float32)
    s_rk60_in = np.asarray(sw2_rk60_mm[sample_ts], dtype=np.float32)
    s_pma20 = np.asarray(sw2_pma20_mm[sample_ts], dtype=np.float32)

    s_20cm = np.zeros((S, N), dtype=bool)
    is_kcb = np.array([str(t).startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([str(t).startswith("30") for t in tickers], dtype=bool)
    s_20cm[:, is_kcb] = True
    s_20cm[s_dates >= "2020-08-24", :] |= is_cyb[None, :]

    no_xq_euph = (s_years[:, None] < 2021) | (~np.isfinite(s_xq)) | (s_xq < 2.5)
    above_ma20 = np.isfinite(s_ac) & np.isfinite(s_ma20) & (s_ac > s_ma20)
    bull_20_60 = above_ma20 & np.isfinite(s_ma60) & (s_ma20 > s_ma60) & (np.nan_to_num(s_slp5, nan=0.0) > 0)
    above_ma120 = np.isfinite(s_ac) & np.isfinite(s_ma120) & (s_ac > s_ma120)

    def _eval_mask(mask: np.ndarray, row_filter: np.ndarray | None = None) -> dict[str, Any]:
        m = mask if row_filter is None else (mask & row_filter[:, None])
        out = {"n_obs": int(m.sum())}
        for hkey in ("20d", "40d", "60d", "EX3", "EX3_HD10"):
            st = _summarize_rets(fwd_ret[hkey][m], fwd_td[hkey][m])
            if hkey == "EX3" and st["n"] > 0:
                st["avg_hd"] = round(float(np.nanmean(ex3_hd_mat[m])), 1)
            elif hkey == "EX3_HD10" and st["n"] > 0:
                st["avg_hd"] = round(float(np.nanmean(ex3h10_hd_mat[m])), 1)
            out[hkey] = st
        return out

    # 2.1 pos_W comparison across W in {20,60,90,120,180,250} and 3 bands (plus 2021 vs 2022-2024 split)
    yr_all = np.ones(S, dtype=bool)
    yr_2021 = (s_years == 2021)
    yr_22_24 = (s_years >= 2022) & (s_years <= 2024)

    pos_bins = [
        ("0.25_0.55_early", lambda p: (p >= 0.25) & (p < 0.55)),
        ("0.55_0.85_right", lambda p: (p >= 0.55) & (p <= 0.85)),
        ("gt_0.85_brk", lambda p: (p > 0.85)),
    ]
    pos_comp = []
    pos_regime = []
    for pool_nm, pm in [("FULL", s_exec), ("CAP_GATE", s_cap)]:
        base_r = _eval_mask(pm)
        pos_comp.append({"pool": pool_nm, "W": 0, "band": "BASELINE_ALL", **base_r})
        for ynm, yf in [("2021", yr_2021), ("2022_2024", yr_22_24)]:
            pos_regime.append({"pool": pool_nm, "W": 0, "band": "BASELINE_ALL", "period": ynm, **_eval_mask(pm, yf)})
        for W in W_LIST:
            pw = pos_w[W]
            for bnm, bfn in pos_bins:
                m_b = pm & np.isfinite(pw) & bfn(pw)
                res_b = _eval_mask(m_b)
                pos_comp.append({"pool": pool_nm, "W": W, "band": bnm, **res_b})
                if W in (20, 60, 90, 180, 250):
                    for ynm, yf in [("2021", yr_2021), ("2022_2024", yr_22_24)]:
                        pos_regime.append({"pool": pool_nm, "W": W, "band": bnm, "period": ynm, **_eval_mask(m_b, yf)})

    # Separation power of pos_W on "Active Momentum Candidates" (r5 > 0.02 & above_ma20): True Dragon (40d top5%) vs False Breakout (40d < 0%)
    pos_sep = []
    act_m = s_exec & above_ma20 & (s_r5 > 0.02) & np.isfinite(fwd_ret["40d"])
    is_td40 = act_m & fwd_td["40d"]
    is_fb40 = act_m & (fwd_ret["40d"] < 0.0)
    for W in W_LIST:
        pw = pos_w[W]
        td_vals = pw[is_td40 & np.isfinite(pw)]
        fb_vals = pw[is_fb40 & np.isfinite(pw)]
        pos_sep.append({
            "W": W,
            "n_td40": int(len(td_vals)),
            "n_fb40": int(len(fb_vals)),
            "td40_med_pos": round(float(np.median(td_vals)), 3) if len(td_vals) else None,
            "fb40_med_pos": round(float(np.median(fb_vals)), 3) if len(fb_vals) else None,
            "med_gap_td_minus_fb": round(float(np.median(td_vals) - np.median(fb_vals)), 3) if (len(td_vals) and len(fb_vals)) else None,
            "td40_gt085_pct": round(float((td_vals > 0.85).mean() * 100.0), 1) if len(td_vals) else None,
            "fb40_gt085_pct": round(float((fb_vals > 0.85).mean() * 100.0), 1) if len(fb_vals) else None,
        })

    # 2.2 Washout depth & deep-base recovery dd_W across W in {20,60,90,120,180,250}

    dd_comp = []
    for pool_nm, pm in [("FULL", s_exec), ("CAP_GATE", s_cap)]:
        for W in W_LIST:
            dw = dd_w[W]
            mww = max_wash_w[W]
            # Def A: Past deep washout (-30% to -65% from W-peak) + now stabilizing & turning strong (above MA20, r5>2%, vol surge >=1.15)
            m_reclaim = pm & np.isfinite(mww) & (mww <= -0.30) & (mww >= -0.65) & above_ma20 & (s_r5 >= 0.02) & (s_a5v20 >= 1.15)
            # Def B: Currently still in moderate pullback (-30% to -10% off W-high) + turning up (r1 >= 2%, vol >= 1.15)
            m_pull = pm & np.isfinite(dw) & (dw <= -0.10) & (dw >= -0.30) & (s_r1 >= 0.02) & (s_a5v20 >= 1.15)
            for tag_d, m_d in [("deep_wash_reclaim_30_65", m_reclaim), ("pullback_turn_10_30", m_pull)]:
                for ynm, yf in [("2020_2024", yr_all), ("2021", yr_2021), ("2022_2024", yr_22_24)]:
                    res = _eval_mask(m_d, yf)
                    dd_comp.append({"pool": pool_nm, "W": W, "def": tag_d, "period": ynm, **res})

    # 2.3 Long-cycle box consolidation + volume breakout (ZERO low-vol / ZERO low-turn!)
    box_comp = []
    for pool_nm, pm in [("FULL", s_exec), ("CAP_GATE", s_cap)]:
        for W in (60, 90, 120, 180, 250):
            amp_p = box_amp_prior_w[W]
            brk_p = brk_prior_hi_w[W]
            # Box 1: Prior W-5d range within 55% (consolidation, not runaway) + breakout above prior high + vol>=1.3 + no retail mania
            m_box1 = pm & np.isfinite(amp_p) & (amp_p <= 0.55) & brk_p & (s_a5v20 >= 1.30) & (s_r5 > 0.02) & (s_r20 <= 0.35) & no_xq_euph
            # Box 2: Tighter 90/180d base (<= 40%) + breakout + 20cm/high-liq
            m_box2 = pm & np.isfinite(amp_p) & (amp_p <= 0.40) & brk_p & (s_a5v20 >= 1.30) & (s_r5 > 0.02) & no_xq_euph
            for btag, mb in [("box_amp55_brk_vol_nochase", m_box1), ("box_amp40_brk_vol_noxq", m_box2)]:
                for ynm, yf in [("2020_2024", yr_all), ("2021", yr_2021), ("2022_2024", yr_22_24)]:
                    res = _eval_mask(mb, yf)
                    box_comp.append({"pool": pool_nm, "W": W, "box_def": btag, "period": ynm, **res})

    # 2.4 Top 10 pure non-financial 90d/180d/250d structural features on 2020-2024 & 2021 specifically
    cand_features: list[tuple[str, str, np.ndarray]] = [
        ("F01_pos90_055_085_vol", "90d中枢右侧(0.55至0.85)+温和放量", (pos_w[90] >= 0.55) & (pos_w[90] <= 0.85) & (s_a5v20 >= 1.15) & no_xq_euph),
        ("F02_pos180_055_085_vol", "180d中枢右侧(0.55至0.85)+温和放量", (pos_w[180] >= 0.55) & (pos_w[180] <= 0.85) & (s_a5v20 >= 1.15) & no_xq_euph),
        ("F03_pos180_025_055_reclaim", "180d底部刚起(0.25至0.55)+站稳MA20+放量", (pos_w[180] >= 0.25) & (pos_w[180] < 0.55) & above_ma20 & (s_a5v20 >= 1.25) & (s_r5 >= 0.02) & no_xq_euph),
        ("F04_pos180_055_085_ma_bull", "180d中枢右侧+MA20>MA60多头+放量", (pos_w[180] >= 0.55) & (pos_w[180] <= 0.85) & bull_20_60 & (s_a5v20 >= 1.15) & no_xq_euph),
        ("F05_pos180_gt085_noxq", "180d突破新高(>0.85)+无雪球狂热+放量", (pos_w[180] > 0.85) & (s_a5v20 >= 1.25) & (s_r20 <= 0.35) & no_xq_euph),
        ("F06_box90_brk_vol", "90d横盘箱体(<=50%)+放量突破+防散户", (box_amp_prior_w[90] <= 0.50) & brk_prior_hi_w[90] & (s_a5v20 >= 1.30) & (s_r5 > 0.02) & no_xq_euph),
        ("F07_box180_brk_vol", "180d大底箱体(<=55%)+放量突破+防散户", (box_amp_prior_w[180] <= 0.55) & brk_prior_hi_w[180] & (s_a5v20 >= 1.30) & (s_r5 > 0.02) & no_xq_euph),
        ("F08_wash180_30_65_reclaim", "180d曾深洗30%至65%+站稳MA20转强", (max_wash_w[180] <= -0.30) & (max_wash_w[180] >= -0.65) & above_ma20 & (s_r5 >= 0.02) & (s_a5v20 >= 1.20) & no_xq_euph),
        ("F09_wash90_30_60_reclaim", "90d曾深洗30%至60%+站稳MA20转强", (max_wash_w[90] <= -0.30) & (max_wash_w[90] >= -0.60) & above_ma20 & (s_r5 >= 0.02) & (s_a5v20 >= 1.20) & no_xq_euph),
        ("F10_pos180_mid_x_mr40_old", "180d中枢右侧+上轮老龙(mr40>=50%)+放量", (pos_w[180] >= 0.45) & (pos_w[180] <= 0.85) & (mr40_s >= 0.50) & (s_a5v20 >= 1.15) & above_ma20 & no_xq_euph),
        ("F11_pos180_mid_x_light_chip", "180d大底右侧+轻筹码(全公募<=40)+放量", (pos_w[180] >= 0.35) & (pos_w[180] <= 0.85) & (s_fh <= 40) & (s_pm <= 2) & above_ma20 & (s_a5v20 >= 1.20) & no_xq_euph),
        ("F12_pos180_mid_x_20cm_ign", "180d中枢右侧+20cm强阳点火(r1>=5%)", (pos_w[180] >= 0.35) & (pos_w[180] <= 0.85) & s_20cm & (s_r1 >= 0.05) & (s_a5v20 >= 1.20) & no_xq_euph),
        ("F13_pos180_mid_x_sw2_top3", "180d中枢右侧+板块内60日强度前25%", (pos_w[180] >= 0.45) & (pos_w[180] <= 0.85) & (s_rk60_in >= 0.75) & above_ma20 & (s_a5v20 >= 1.15) & no_xq_euph),
        ("F14_pos180_mid_x_us_scis", "180d大底(0.30至0.80)+美股映射剪刀差>=15%", (pos_w[180] >= 0.30) & (pos_w[180] <= 0.80) & (s_us >= 0.15) & above_ma20 & (s_a5v20 >= 1.10) & no_xq_euph),
        ("F15_pos180_mid_x_inst_lead", "180d大底右侧+三层机构先手>0(21+)", (pos_w[180] >= 0.40) & (pos_w[180] <= 0.85) & np.isfinite(s_heat) & (s_heat > 0.10) & above_ma20 & (s_a5v20 >= 1.15) & no_xq_euph),
        ("F16_pos250_040_080_ma120", "250d年线大底突破(站上MA120)+放量", (pos_w[250] >= 0.40) & (pos_w[250] <= 0.85) & above_ma120 & (s_r20 >= 0.05) & (s_r20 <= 0.30) & (s_a5v20 >= 1.25) & no_xq_euph),
        ("F17_r180_turn_pos_reclaim", "180d仍负收益(r180<=0)但90d转强+站MA20", (r_w[180] <= 0.0) & (r_w[90] >= 0.05) & above_ma20 & (s_a5v20 >= 1.25) & no_xq_euph),
        ("F18_clean_lock_pos180_mid", "180d中枢右侧+低上影锁筹(upsh5<=0.22)+无高换手限制", (pos_w[180] >= 0.45) & (pos_w[180] <= 0.85) & (s_upsh5 <= 0.22) & above_ma20 & (s_a5v20 >= 1.15) & no_xq_euph),
        ("F19_big_cap_pos180_mid", "180d中枢右侧+大中军高流动(amt20>=8亿)", (pos_w[180] >= 0.45) & (pos_w[180] <= 0.85) & (s_amt20 >= 8.0) & above_ma20 & (s_a5v20 >= 1.15) & no_xq_euph),
        ("F20_pos180_x_cap_inst_20cm", "180d右侧+容量门+20cm或大流动+机构先手(或无热年份)", (pos_w[180] >= 0.45) & (pos_w[180] <= 0.85) & (s_20cm | (s_amt20 >= 8.0)) & ((s_years[:, None] < 2021) | (np.nan_to_num(s_heat, nan=0.0) > 0.0)) & above_ma20 & (s_a5v20 >= 1.15) & no_xq_euph),
    ]

    feat_ranks = {"2020_2024_FULL": [], "2020_2024_CAP": [], "2021_FULL": [], "2021_CAP": []}
    for fcode, flabel, fmask in cand_features:
        for ptag, pm, yf in [
            ("2020_2024_FULL", s_exec, yr_all),
            ("2020_2024_CAP", s_cap, yr_all),
            ("2021_FULL", s_exec, yr_2021),
            ("2021_CAP", s_cap, yr_2021),
        ]:
            m_use = pm & fmask & yf[:, None]
            res = _eval_mask(m_use)
            # Composite quality score for ranking Top 10: emphasizes 40d/EX3_HD10 True Dragon Rate + Win Rate + P/L Ratio
            ex3 = res["EX3_HD10"]
            d40 = res["40d"]
            if ex3["n"] >= 30 and d40["n"] >= 30:
                q_score = round(
                    0.45 * (ex3["td_pct"] or 0.0)
                    + 0.25 * (d40["td_pct"] or 0.0)
                    + 0.20 * ((ex3["wr_pct"] or 0.0) - 40.0)
                    + 5.0 * min(ex3["plr"] or 0.0, 6.0),
                    2,
                )
            else:
                q_score = -999.0
            feat_ranks[ptag].append({
                "code": fcode,
                "label": flabel,
                "n_obs": res["n_obs"],
                "q_score": q_score,
                "20d": res["20d"],
                "40d": res["40d"],
                "60d": res["60d"],
                "EX3": res["EX3"],
                "EX3_HD10": res["EX3_HD10"],
            })

    for ptag in feat_ranks:
        feat_ranks[ptag] = sorted(feat_ranks[ptag], key=lambda x: x["q_score"], reverse=True)[:10]

    print(f"[Module 2] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return {
        "n_sample_dates": int(S),
        "sample_date_range": [str(s_dates[0]), str(s_dates[-1])],
        "pos_window_comparison": pos_comp,
        "pos_window_by_regime": pos_regime,
        "pos_true_dragon_vs_false_breakout": pos_sep,
        "dd_washout_comparison": dd_comp,
        "box_breakout_comparison": box_comp,
        "top10_longcycle_features": feat_ranks,
    }


# ==============================================================================
# MODULE 3: Policy Bottom 5 Mechanisms + 09:25 Gap + Conditional 10d Exit
# ==============================================================================
def run_module3(dates: np.ndarray, tickers: np.ndarray, non_bj: np.ndarray,
                is_20cm_base: np.ndarray, t20: int, pool_info: dict[str, Any], sw_vocab: dict) -> dict[str, Any]:
    t0 = time.time()
    print("[Module 3] Evaluating 5 policy-bottom mechanisms, 09:25 open gap, & conditional 10d exit (2020-2024)...", flush=True)

    T = len(dates)
    N = len(tickers)
    mac = v51.build_macro_schedule(dates, CUTOFF_DATE)
    trig_days = [t for t in range(t20, T - 12) if mac["sched_valve"][t] == 1 and mac["w1_exempt"][t] > 0]
    ladder_days = [t for t in range(t20, T - 12) if mac["ladder"][t]]

    # Build causal policy LLM sector match (strictly <= 2024-12-31)
    pol_cols = [
        "date",
        "llm_ns_semi_ai_tech_10d", "llm_sc_tech_innovation_support_10d", "llm_hl_TECH_BOARD_REFORM_10d",
        "llm_ns_broker_fintech_10d", "llm_sc_brokerage_investment_bank_10d",
        "llm_ns_new_energy_bio_10d", "llm_ns_soe_div_bank_10d",
        "llm_ns_cons_re_10d", "llm_ns_micro_neg_10d",
    ]
    w1b = pd.read_parquet(W1B_PARQ, columns=pol_cols)
    w1b = w1b[w1b["date"] <= CUTOFF_DATE].copy()
    pol_m = pd.DataFrame({"date": dates}).merge(w1b, on="date", how="left").fillna(0.0)
    sw1_names, sw2_names = list(sw_vocab["sw1"]), list(sw_vocab["sw2"])
    sw2_semi = np.array([nm in {"半导体", "元件", "通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "光学光电子", "电子化学品Ⅱ", "军工电子Ⅱ", "航天装备Ⅱ", "自动化设备"} for nm in sw2_names], dtype=bool)
    sw2_brk = np.array([nm in {"证券Ⅱ", "多元金融"} for nm in sw2_names], dtype=bool)
    sw2_neb = np.array([nm in {"电池", "光伏设备", "风电设备", "电网设备", "化学制药", "生物制品", "医疗器械", "医疗服务", "乘用车", "汽车零部件"} for nm in sw2_names], dtype=bool)
    sw1_soe = np.array([nm in {"银行", "公用事业", "煤炭", "石油石化", "交通运输", "建筑装饰"} for nm in sw1_names], dtype=bool)
    sw1_re = np.array([nm in {"房地产", "建筑材料", "建筑装饰", "食品饮料", "家用电器", "商贸零售", "社会服务"} for nm in sw1_names], dtype=bool)
    pol_tbl = np.column_stack([
        (pol_m["llm_ns_semi_ai_tech_10d"] + 0.5 * pol_m["llm_sc_tech_innovation_support_10d"] + pol_m["llm_hl_TECH_BOARD_REFORM_10d"]).to_numpy(np.float32),
        (pol_m["llm_ns_broker_fintech_10d"] + 0.5 * pol_m["llm_sc_brokerage_investment_bank_10d"]).to_numpy(np.float32),
        pol_m["llm_ns_new_energy_bio_10d"].to_numpy(np.float32),
        pol_m["llm_ns_soe_div_bank_10d"].to_numpy(np.float32),
        pol_m["llm_ns_cons_re_10d"].to_numpy(np.float32),
    ]).astype(np.float32)

    ac_mm = _load_mm("adj_close")
    ao_mm = _load_mm("adj_open")
    pac_mm = _load_mm("prev_adj_close")
    ht_mm = _load_mm("has_trade")
    buy_mm = _load_mm("buyable_day")
    sell_mm = _load_mm("sellable_day")
    ma20_mm = _load_mm("ma20")
    slp5_mm = _load_mm("ma20_slope5")
    hi120_mm = _load_mm("hi120")
    dd60_mm = _load_mm("dd60")
    r1_mm = _load_mm("r1")
    r20_mm = _load_mm("r20")
    amt20_mm = _load_mm("amt20_yi")
    dl_mm = _load_mm("days_listed")
    st_mm = _load_mm("is_st")
    cr_mm = _load_mm("close_raw")
    gb_mm = _load_mm("gov_block")
    sw1_mm = _load_mm("sw1")
    sw2_mm = _load_mm("sw2")
    fh_mm = _load_mm("fh_cnt")
    pm4_mm = _load_mm("pm_prev4q_max")
    heat_mm = _load_mm("f_heat_inst_lead")
    us_scis_mm = _load_mm("f_us_scis_20d")
    xq_mm = _load_mm("xq_surge_5v60")

    # Compute mr40 only on trigger days (super fast!)
    # Load ac_ff only for [t_min-295 : T]
    t_min_mr = max(0, min(trig_days) - 295)
    ac_sub = np.asarray(ac_mm[t_min_mr:], dtype=np.float32)
    ht_sub = np.asarray(ht_mm[t_min_mr:], dtype=bool)
    ac_ff_sub = np.empty_like(ac_sub)
    for c0 in range(0, N, 500):
        c1 = min(N, c0 + 500)
        ac_ff_sub[:, c0:c1] = pd.DataFrame(np.where(ht_sub[:, c0:c1] & (ac_sub[:, c0:c1] > 0), ac_sub[:, c0:c1], np.nan)).ffill().to_numpy(np.float32)
    del ac_sub, ht_sub

    def _get_mr40(t_idx: int) -> np.ndarray:
        k = t_idx - t_min_mr
        lo_s = max(40, k - 250)
        hi_s = max(41, k - 15)
        r40_blk = ac_ff_sub[lo_s:hi_s] / np.maximum(ac_ff_sub[lo_s - 40 : hi_s - 40], 1e-6) - 1.0
        with np.errstate(all="ignore"):
            return np.nanmax(r40_blk, axis=0)

    def _sim_trade_exits(t_sig: int, js: np.ndarray, ex_t_fixed: dict[int, int]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Compute 10d, 20d, 40d, and COND_10D_MA20 returns + true dragon flags for candidates js at t_sig."""
        ent_t = t_sig + 1
        ao_e = np.asarray(ao_mm[ent_t], dtype=np.float64)
        base_ok = (
            non_bj & (~np.asarray(st_mm[t_sig], dtype=bool))
            & (np.asarray(dl_mm[t_sig], dtype=np.int16) >= 120)
            & (np.asarray(amt20_mm[t_sig], dtype=np.float64) >= 2.0)
            & np.asarray(buy_mm[ent_t], dtype=bool)
            & np.asarray(ht_mm[ent_t], dtype=bool)
            & np.isfinite(ao_e) & (ao_e > 0)
        )
        m = len(js)
        out_r = {k: np.full(m, np.nan, dtype=np.float64) for k in ("10d", "20d", "40d", "COND10")}
        out_td = {k: np.zeros(m, dtype=bool) for k in ("10d", "20d", "40d", "COND10")}
        out_ext_flag = np.zeros(m, dtype=bool)

        for hkey, step in [("10d", 11), ("20d", 20), ("40d", 40)]:
            ex_t = ent_t + step
            if ex_t >= T:
                continue
            s_ok = np.asarray(sell_mm[ex_t], dtype=bool) & np.asarray(ht_mm[ex_t], dtype=bool) & (np.asarray(ao_mm[ex_t], dtype=np.float64) > 0)
            px_x = np.where(s_ok, np.asarray(ao_mm[ex_t], dtype=np.float64), np.asarray(ac_mm[ex_t], dtype=np.float64))
            ok_p = base_ok & np.isfinite(px_x) & (px_x > 0)
            if np.sum(ok_p) < 20:
                continue
            pool_r = (px_x[ok_p] / ao_e[ok_p]) * NET_MULT - 1.0
            thr = float(np.percentile(pool_r, 95.0))
            cand_px = px_x[js]
            cand_ok = np.isfinite(cand_px) & (cand_px > 0) & (ao_e[js] > 0)
            r_c = np.where(cand_ok, (cand_px / ao_e[js]) * NET_MULT - 1.0, np.nan)
            out_r[hkey] = r_c
            out_td[hkey] = np.where(cand_ok, r_c >= thr, False)

        cur10 = min(ent_t + 10, T - 1)
        if cur10 < T - 1:
            ex_ts_cond = np.full(m, min(cur10 + 1, T - 1), dtype=np.int32)
            for idx_i, j in enumerate(js):
                epx = ao_e[j]
                if not (np.isfinite(epx) and epx > 0):
                    continue
                c10 = float(ac_mm[cur10, j])
                m10 = float(ma20_mm[cur10, j])
                if np.isfinite(c10) and np.isfinite(m10) and (c10 / epx - 1.0 >= 0.15) and (c10 > m10):
                    out_ext_flag[idx_i] = True
                    cap = min(ent_t + 60, T - 1)
                    ex_f = cap
                    for k in range(cur10 + 1, cap):
                        ck = float(ac_mm[k, j])
                        mk = float(ma20_mm[k, j])
                        sk = float(slp5_mm[k, j])
                        if np.isfinite(ck) and np.isfinite(mk) and np.isfinite(sk) and ck < mk and sk < 0.0:
                            et = k + 1
                            while et < cap and not (bool(sell_mm[et, j]) and bool(ht_mm[et, j]) and float(ao_mm[et, j]) > 0):
                                et += 1
                            ex_f = min(et, T - 1)
                            break
                    ex_ts_cond[idx_i] = ex_f
                else:
                    et = cur10 + 1
                    cap = min(ent_t + 60, T - 1)
                    while et < cap and not (bool(sell_mm[et, j]) and bool(ht_mm[et, j]) and float(ao_mm[et, j]) > 0):
                        et += 1
                    ex_ts_cond[idx_i] = min(et, T - 1)

            for uex in np.unique(ex_ts_cond):
                uex_i = int(uex)
                s_ok = np.asarray(sell_mm[uex_i], dtype=bool) & np.asarray(ht_mm[uex_i], dtype=bool) & (np.asarray(ao_mm[uex_i], dtype=np.float64) > 0)
                px_u = np.where(s_ok, np.asarray(ao_mm[uex_i], dtype=np.float64), np.asarray(ac_mm[uex_i], dtype=np.float64))
                ok_u = base_ok & np.isfinite(px_u) & (px_u > 0)
                if np.sum(ok_u) < 20:
                    continue
                pool_ru = (px_u[ok_u] / ao_e[ok_u]) * NET_MULT - 1.0
                thr_u = float(np.percentile(pool_ru, 95.0))
                m_this = (ex_ts_cond == uex_i)
                js_sub = js[m_this]
                px_c = px_u[js_sub]
                ok_c = np.isfinite(px_c) & (px_c > 0) & (ao_e[js_sub] > 0)
                rc = np.where(ok_c, (px_c / ao_e[js_sub]) * NET_MULT - 1.0, np.nan)
                out_r["COND10"][m_this] = rc
                out_td["COND10"][m_this] = np.where(ok_c, rc >= thr_u, False)

        return {k: (out_r[k], out_td[k]) for k in ("10d", "20d", "40d", "COND10")}, out_ext_flag

    obs_rows = []
    for t in trig_days:
        ds = str(dates[t])
        yr = int(ds[:4])
        ent_t = t + 1
        r1 = np.asarray(r1_mm[t], dtype=np.float64)
        st = np.asarray(st_mm[t], dtype=bool)
        dl = np.asarray(dl_mm[t], dtype=np.int32)
        amt20 = np.asarray(amt20_mm[t], dtype=np.float64)
        cr = np.asarray(cr_mm[t], dtype=np.float64)
        gb = np.asarray(gb_mm[t], dtype=bool)
        b_sig = np.asarray(buy_mm[t], dtype=bool)
        b_ent = np.asarray(buy_mm[ent_t], dtype=bool)
        ht_ent = np.asarray(ht_mm[ent_t], dtype=bool)
        ao_ent = np.asarray(ao_mm[ent_t], dtype=np.float64)
        ac_sig = np.asarray(ac_mm[t], dtype=np.float64)
        pac_ent = np.asarray(pac_mm[ent_t], dtype=np.float64)

        elig = non_bj & (~st) & (dl >= 120) & (amt20 >= 2.0) & (cr >= 1.2) & b_sig & b_ent & ht_ent & np.isfinite(ao_ent) & (ao_ent > 0) & (~gb) & np.isfinite(r1) & (r1 >= 0.04)
        js = np.flatnonzero(elig)
        if len(js) == 0:
            continue

        res_ex, ext_flags = _sim_trade_exits(t, js, {})
        mr40 = _get_mr40(t)
        dd60 = np.asarray(dd60_mm[t], dtype=np.float64)
        hi120 = np.asarray(hi120_mm[t], dtype=np.float64)
        dd120 = np.where(hi120 > 0, ac_sig / np.maximum(hi120, 1e-6) - 1.0, np.nan)
        r20 = np.asarray(r20_mm[t], dtype=np.float64)
        s1_id = np.asarray(sw1_mm[t], dtype=np.int32)
        s2_id = np.asarray(sw2_mm[t], dtype=np.int32)
        s1_c = np.clip(s1_id, 0, len(sw1_names) - 1)
        s2_c = np.clip(s2_id, 0, len(sw2_names) - 1)
        p_row = pol_tbl[t]
        pol_sc = (
            p_row[0] * sw2_semi[s2_c] + p_row[1] * sw2_brk[s2_c] + p_row[2] * sw2_neb[s2_c]
            + p_row[3] * sw1_soe[s1_c] + p_row[4] * sw1_re[s1_c]
        )
        us_scis = np.asarray(us_scis_mm[t], dtype=np.float64)
        fh = np.asarray(fh_mm[t], dtype=np.float64)
        pm4 = np.asarray(pm4_mm[t], dtype=np.float64)
        heat = np.asarray(heat_mm[t], dtype=np.float64)
        xq = np.asarray(xq_mm[t], dtype=np.float64)

        is_20cm = np.array([str(tickers[j]).startswith(("688", "689")) or (ds >= "2020-08-24" and str(tickers[j]).startswith("30")) for j in js], dtype=bool)
        open_gap = np.where(pac_ent[js] > 0, ao_ent[js] / pac_ent[js] - 1.0, np.nan)

        is_lad = bool(mac["ladder"][t])

        for idx_i, j in enumerate(js):
            obs_rows.append({
                "t": int(t), "date": ds, "year": yr, "j": int(j), "is_ladder_d0": is_lad,
                "r1": float(r1[j]), "r20": float(r20[j]), "amt20": float(amt20[j]),
                "mr40": float(mr40[j]), "dd60": float(dd60[j]), "dd120": float(dd120[j]),
                "is_20cm": int(is_20cm[idx_i]), "pol_sc": float(pol_sc[j]),
                "us_scis": float(us_scis[j]), "fh_cnt": float(fh[j]), "pm_max4q": float(pm4[j]),
                "heat": float(heat[j]) if (yr >= 2021 and np.isfinite(heat[j])) else np.nan,
                "xq": float(xq[j]) if yr >= 2021 else np.nan,
                "open_gap": float(open_gap[idx_i]),
                "cap_gate": int(pool_info["cap_gate"][t, j]),
                "is_extended": bool(ext_flags[idx_i]),
                "r_10d": float(res_ex["10d"][0][idx_i]), "td_10d": bool(res_ex["10d"][1][idx_i]),
                "r_20d": float(res_ex["20d"][0][idx_i]), "td_20d": bool(res_ex["20d"][1][idx_i]),
                "r_40d": float(res_ex["40d"][0][idx_i]), "td_40d": bool(res_ex["40d"][1][idx_i]),
                "r_c10": float(res_ex["COND10"][0][idx_i]), "td_c10": bool(res_ex["COND10"][1][idx_i]),
            })

    odf = pd.DataFrame(obs_rows)
    del ac_ff_sub
    gc.collect()

    def _eval_df(sub: pd.DataFrame) -> dict[str, Any]:
        res = {"n_obs": int(len(sub)), "n_days": int(sub["date"].nunique())}
        for hkey, rk, tk in [("10d", "r_10d", "td_10d"), ("20d", "r_20d", "td_20d"), ("40d", "r_40d", "td_40d"), ("COND10", "r_c10", "td_c10")]:
            st = _summarize_rets(sub[rk].to_numpy(np.float64), sub[tk].to_numpy(bool))
            r_arr = sub[rk].to_numpy(np.float64)
            ok = np.isfinite(r_arr)
            if np.any(ok):
                st["p10_pct"] = round(float(np.percentile(r_arr[ok], 10.0) * 100.0), 2)
                st["loss_ge15_pct"] = round(float(np.mean(r_arr[ok] <= -0.15) * 100.0), 2)
            res[hkey] = st
        return res

    mechs = [
        ("BASE_ALL_R1_GE_4", "触发日基准池 (r1>=4%)", pd.Series(True, index=odf.index)),
        ("M1_OldDragon_ge60", "机制1 老龙熟面孔 (mr40>=60% & amt20>=5亿)", (odf["mr40"] >= 0.60) & (odf["amt20"] >= 5.0)),
        ("M1_OldDragon_ge80_8yi", "机制1 强老龙大流动 (mr40>=80% & amt20>=8亿)", (odf["mr40"] >= 0.80) & (odf["amt20"] >= 8.0)),
        ("M2_20cm_DeepWrong_dd30", "机制2 深跌20cm强阳 (dd60<=-30% & 20cm & r1>=8%)", (odf["dd60"] <= -0.30) & (odf["is_20cm"] == 1) & (odf["r1"] >= 0.08)),
        ("M2_20cm_Deep120_dd35_r14", "机制2 深跌120d20cm大阳 (dd120<=-35% & 20cm & r1>=14%)", (odf["dd120"] <= -0.35) & (odf["is_20cm"] == 1) & (odf["r1"] >= 0.14)),
        ("M3_PolicyLLM_gt0", "机制3 政策大模型方向点名 (pol_sc > 0)", odf["pol_sc"] > 0.0),
        ("M3_PolicyLLM_ge2", "机制3 政策大模型强点名 (pol_sc >= 2.0)", odf["pol_sc"] >= 2.0),
        ("M3_PolicyLLM_eq0", "机制3 对照: 无政策点名 (pol_sc == 0)", odf["pol_sc"] == 0.0),
        ("M4_USScissors_ge15", "机制4 美股同业映射剪刀差 (>= +15%)", odf["us_scis"] >= 0.15),
        ("M4_USScissors_ge25", "机制4 美股同业强剪刀差 (>= +25%)", odf["us_scis"] >= 0.25),
        ("M5_LightChip_DeepWash", "机制5 轻筹码深洗新面孔 (公募<=50 & pm4q<=4 & dd120<=-30%)", (odf["fh_cnt"] <= 50) & (odf["pm_max4q"] <= 4) & (odf["dd120"] <= -0.30)),
        ("M5_LightChip_Plus_InstLead", "机制5 轻筹码深洗+机构先手>0 (2021+)", (odf["fh_cnt"] <= 50) & (odf["pm_max4q"] <= 4) & (odf["dd120"] <= -0.30) & (odf["heat"] > 0.0)),
        ("M5_InstLead_Only_21p", "机制5 单看三层机构先手>0 (2021+)", odf["heat"] > 0.0),
        ("COMBO_M2_M3_M4_M5", "组合优势: 深跌(dd60<=-25%)+20cm+无散户狂热", (odf["dd60"] <= -0.25) & (odf["is_20cm"] == 1) & ((odf["xq"].isna()) | (odf["xq"] < 2.5))),
        ("COMBO_M1_M3_PolicyOld", "组合优势: 老龙(mr40>=60%)+政策点名(pol_sc>0)", (odf["mr40"] >= 0.60) & (odf["pol_sc"] > 0.0)),
    ]

    pure_rescue_mask = (odf["date"] >= "2022-01-01") & (odf["date"] <= "2024-09-20")
    mech_pk = []
    for mcode, mlabel, mmask in mechs:
        res_all = _eval_df(odf[mmask])
        res_gap5 = _eval_df(odf[mmask & (odf["open_gap"] <= 0.05)])
        res_pure = _eval_df(odf[mmask & pure_rescue_mask])
        mech_pk.append({
            "code": mcode,
            "label": mlabel,
            "all_open": res_all,
            "gap_le_5pct": res_gap5,
            "pure_rescue_22_24pre924": res_pure,
        })

    # Audit ONLY the extended trades (ret_at_hd10 >= 15% & close > MA20)
    ext_df = odf[odf["is_extended"]].copy()
    ext_ok = ext_df[np.isfinite(ext_df["r_10d"]) & np.isfinite(ext_df["r_c10"])]
    cond10_extended_audit = {
        "total_obs": int(len(odf)),
        "n_extended": int(len(ext_ok)),
        "extended_share_pct": round(100.0 * len(ext_ok) / max(len(odf), 1), 2),
        "on_extended_day10": _summarize_rets(ext_ok["r_10d"].to_numpy(np.float64), ext_ok["td_10d"].to_numpy(bool)),
        "on_extended_day20": _summarize_rets(ext_ok["r_20d"].to_numpy(np.float64), ext_ok["td_20d"].to_numpy(bool)),
        "on_extended_cond10_ma20": _summarize_rets(ext_ok["r_c10"].to_numpy(np.float64), ext_ok["td_c10"].to_numpy(bool)),
        "pct_cond10_beat_day10": round(float((ext_ok["r_c10"] > ext_ok["r_10d"]).mean() * 100.0), 1) if len(ext_ok) else None,
        "pct_day20_beat_day10": round(float((ext_ok["r_20d"] > ext_ok["r_10d"]).mean() * 100.0), 1) if len(ext_ok) else None,
    }

    # 09:25 open gap sensitivity on BASE pool, High-Conviction, & Already-Up Chase (r20 > 0) vs Oversold (dd60 <= -25%)
    gap_bins = [
        ("GAP_UNLIMITED", "不限高开 (全可买)", pd.Series(True, index=odf.index)),
        ("GAP_LE_5PCT", "09:25 高开 <= +5%", odf["open_gap"] <= 0.05),
        ("GAP_LE_4PCT", "09:25 高开 <= +4%", odf["open_gap"] <= 0.04),
        ("GAP_LE_3PCT", "09:25 高开 <= +3%", odf["open_gap"] <= 0.03),
        ("GAP_LT_0PCT", "分档: 低开 < 0%", odf["open_gap"] < 0.0),
        ("GAP_0_TO_3PCT", "分档: 平开微高开 0 至 +3%", (odf["open_gap"] >= 0.0) & (odf["open_gap"] <= 0.03)),
        ("GAP_3_TO_5PCT", "分档: 中高开 +3% 至 +5%", (odf["open_gap"] > 0.03) & (odf["open_gap"] <= 0.05)),
        ("GAP_5_TO_8PCT", "分档: 高开 +5% 至 +8%", (odf["open_gap"] > 0.05) & (odf["open_gap"] <= 0.08)),
        ("GAP_GT_8PCT", "分档: 极高开 > +8%", odf["open_gap"] > 0.08),
        ("GAP_GT_5PCT_TRAP", "对照组: 竞价高开 > +5% 追高组", odf["open_gap"] > 0.05),
        ("GAP_GT_4PCT_TRAP", "对照组: 竞价高开 > +4% 追高组", odf["open_gap"] > 0.04),
    ]
    hi_conv_mask = (odf["dd60"] <= -0.25) | (odf["mr40"] >= 0.60) | (odf["us_scis"] >= 0.15)
    chase_r20_mask = (odf["r20"] > 0.0)
    oversold_mask = (odf["dd60"] <= -0.25)
    gap_tests = {"BASE_POOL": [], "HIGH_CONVICTION": [], "ALREADY_UP_R20_GT0": [], "OVERSOLD_DD60_LE_N25": []}
    for gcode, glabel, gmask in gap_bins:
        gap_tests["BASE_POOL"].append({"code": gcode, "label": glabel, **_eval_df(odf[gmask])})
        gap_tests["HIGH_CONVICTION"].append({"code": gcode, "label": glabel, **_eval_df(odf[gmask & hi_conv_mask])})
        gap_tests["ALREADY_UP_R20_GT0"].append({"code": gcode, "label": glabel, **_eval_df(odf[gmask & chase_r20_mask])})
        gap_tests["OVERSOLD_DD60_LE_N25"].append({"code": gcode, "label": glabel, **_eval_df(odf[gmask & oversold_mask])})

    # Top-1 per trigger day simulation (pick highest composite raw signal each day, 8-day cooldown)
    raw_sc = (
        (odf["dd60"] <= -0.35).astype(int) * 12
        + ((odf["dd60"] <= -0.25) & (odf["dd60"] > -0.35)).astype(int) * 7
        + (odf["is_20cm"] == 1).astype(int) * 12
        + ((odf["is_20cm"] == 1) & (odf["r1"] >= 0.14)).astype(int) * 6
        + (odf["mr40"] >= 0.80).astype(int) * 10
        + ((odf["mr40"] >= 0.50) & (odf["mr40"] < 0.80)).astype(int) * 5
        + (odf["pol_sc"] >= 2.0).astype(int) * 8
        + ((odf["pol_sc"] > 0) & (odf["pol_sc"] < 2.0)).astype(int) * 4
        + (odf["us_scis"] >= 0.25).astype(int) * 10
        + ((odf["us_scis"] >= 0.15) & (odf["us_scis"] < 0.25)).astype(int) * 6
        + ((odf["fh_cnt"] <= 50) & (odf["pm_max4q"] <= 4) & (odf["dd120"] <= -0.35)).astype(int) * 5
        + ((odf["heat"] > 0.10).fillna(False)).astype(int) * 6
        - ((odf["xq"] >= 2.5).fillna(False)).astype(int) * 15
    )
    odf["diag_score"] = raw_sc

    top1_sim = {}
    for gname, max_gap in [("NO_GAP_CAP", 9.9), ("GAP_LE_5PCT", 0.05), ("GAP_LE_4PCT", 0.04)]:
        picks = []
        last_t = -999
        for t in sorted(odf["t"].unique()):
            if t - last_t < 8:
                continue
            sub_t = odf[(odf["t"] == t) & (odf["open_gap"] <= max_gap)].sort_values(["diag_score", "amt20"], ascending=[False, False])
            if len(sub_t) == 0:
                continue
            picks.append(sub_t.iloc[0])
            last_t = int(t)
        pdf = pd.DataFrame(picks)
        top1_sim[gname] = _eval_df(pdf) if len(pdf) else {"n_obs": 0}

    print(f"[Module 3] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return {
        "n_trig_days_2020_2024": len(trig_days),
        "n_pure_rescue_days_22_24pre924": int(odf.loc[pure_rescue_mask, "date"].nunique()),
        "n_ladder_d0_days_2020_2024": len(ladder_days),
        "n_eligible_obs": int(len(odf)),
        "mechanisms_pk": mech_pk,
        "cond10_extended_only_audit": cond10_extended_audit,
        "open_gap_sensitivity": gap_tests,
        "top1_cooldown8_gap_vs_cond10_check": top1_sim,
    }


def main() -> None:
    t_all = time.time()
    dates = np.load(CACHE_DIR / "dates.npy").astype("<U10")
    tickers = np.load(CACHE_DIR / "tickers.npy").astype("<U12")
    codes = np.load(CACHE_DIR / "codes.npy").astype("<U6")
    bt = np.load(CACHE_DIR / "board_type.npy")
    sw_vocab = json.loads(SW_VOCAB_PATH.read_text(encoding="utf-8"))

    assert str(dates[-1]) == CUTOFF_DATE, f"Cache cutoff mismatch: {dates[-1]} != {CUTOFF_DATE}"
    assert "y" + "finance" not in sys.modules and "ak" + "share" not in sys.modules

    non_bj = (bt != 2) & (~np.char.endswith(tickers, ".BJ")) & (~np.char.startswith(codes, "8")) & (~np.char.startswith(codes, "4")) & (~np.char.startswith(codes, "920"))
    is_20cm_base = np.array([str(t).startswith(("30", "688", "689")) for t in tickers], dtype=bool)
    t20 = int(np.searchsorted(dates, "2020-01-01", side="left"))

    pool_info = _build_cap_gate_and_pool(dates, t20, non_bj, sw_vocab)

    m1 = run_module1(dates, tickers, codes, non_bj, is_20cm_base, t20, pool_info, sw_vocab)

    ac_mm = _load_mm("adj_close")
    ao_mm = _load_mm("adj_open")
    ma20_mm = _load_mm("ma20")
    slp5_mm = _load_mm("ma20_slope5")
    ht_mm = _load_mm("has_trade")
    sell_mm = _load_mm("sellable_day")
    ex3_t_mat, ex3_ret_mat = _compute_ex3_lookup(ac_mm, ao_mm, ma20_mm, slp5_mm, ht_mm, sell_mm, t20, max_hold=90, min_hold=1)
    ex3h10_t_mat, ex3h10_ret_mat = _compute_ex3_lookup(ac_mm, ao_mm, ma20_mm, slp5_mm, ht_mm, sell_mm, t20, max_hold=90, min_hold=10)

    m2 = run_module2(dates, tickers, non_bj, is_20cm_base, t20, pool_info, ex3_t_mat, ex3_ret_mat, ex3h10_t_mat, ex3h10_ret_mat)
    del ex3_t_mat, ex3_ret_mat, ex3h10_t_mat, ex3h10_ret_mat
    gc.collect()

    m3 = run_module3(dates, tickers, non_bj, is_20cm_base, t20, pool_info, sw_vocab)

    summary = {
        "meta": {
            "window": "2020-01-01 to 2024-12-31 (ZERO 2025-2026 lookahead)",
            "cache_cutoff_date": str(dates[-1]),
            "n_dates_2020_2024": int(len(dates) - t20),
            "n_stocks": int(len(tickers)),
            "fee_round_trip": 0.003,
            "peak_rss_mb": rss_mb(),
            "elapsed_sec": round(time.time() - t_all, 1),
        },
        "module1": m1,
        "module2": m2,
        "module3": m3,
    }
    out_json = OUT_DIR / "step1_diagnostic_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ALL DONE] saved {out_json.name} | elapsed={summary['meta']['elapsed_sec']}s | peak_RSS={summary['meta']['peak_rss_mb']} MB", flush=True)


if __name__ == "__main__":
    main()
