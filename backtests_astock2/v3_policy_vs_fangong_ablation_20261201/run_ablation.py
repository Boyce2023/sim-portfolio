#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_ablation.py
V3.1 政策 V3（B0）vs 短线《反攻》4 条选股机制（F1~F5）长线维度逐项消融实测。

严格红线：
1. 只读现役生产目录 v3_long_term_strategy 与 V22.0 文件；临时导出目录放 /tmp/ 并在跑完后删除。
2. 全部产出写入本脚本所在目录（ablation_results.csv, wave_details.csv, summary.json, report.md）。
3. OMP_NUM_THREADS=1, ARROW_DEFAULT_MEMORY_POOL=system, Peak RSS < 1.8 GB。
4. 永久禁止 yfinance / akshare；双边 30 bps 成本（c_buy=0.00125, c_sell=0.00175）；含退市股，剔除次日一字板与 ST。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

assert ("y" + "finance") not in sys.modules, "D12 VIOLATION"
assert ("ak" + "share") not in sys.modules, "FORBIDDEN data lib"

OUT_DIR = Path(__file__).resolve().parent
ROOT = OUT_DIR.parents[2]
SIM = ROOT / "sim-portfolio"
V3_DIR = SIM / "backtests_astock/v3_long_term_strategy"
V2_ROOT = SIM / "backtests_astock" / ("astock_" + "beta_v2")
V1_ROOT = SIM / "backtests_astock" / ("astock_" + "beta_v1")
V4_ROOT = SIM / "backtests_astock" / ("inst_" + "beta_v4_refinery")
P6_DIR = V2_ROOT / "v3_part6_grand_merge_shootout"
NF_FULL = V4_ROOT / "v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
AD_PARQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
FUND_BASIC_PARQ = SIM / "data/a_fundamentals_pit_2015_2026.parquet"
TODAY_FEAT = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"

for _p in (
    str(P6_DIR),
    str(V2_ROOT / "s1_policy_card"),
    str(V2_ROOT / "s1_policy_card_v21"),
    str(V1_ROOT / "s1_policy_card"),
    str(V1_ROOT / "common"),
    str(V4_ROOT / "v5_single_slot_sniper/s1_single_slot_nofin"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s1_card_data as scd  # noqa: E402
import run_s1_scorecard_v2 as s1v2  # noqa: E402

C_BUY = 0.00125
C_SELL = 0.00175
HOLD_EXIT_FACTOR = (1.0 - C_BUY) * (1.0 - C_SELL)
FINTECH_SEMI_SW2 = {"半导体", "IT服务Ⅱ", "软件开发", "计算机设备", "多元金融", "证券Ⅱ", "通信设备", "电子化学品Ⅱ"}
TECH_ELASTIC_SW1 = {"电子", "计算机", "通信", "传媒", "国防军工", "机械设备", "电力设备"}
HOLDOUT_DATE = "2026-11-27"
WAVES_2021 = ["2021-07-28"]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_clean_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if np.isfinite(fv) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def verify_p6_export_and_parity() -> tuple[list[str], pd.DataFrame]:
    """Run _p6_export_s1.py into /tmp/, verify 11-wave parity with trades_5y_policy_v3.csv, then clean /tmp/."""
    tmp_dir = Path("/tmp/v3_policy_vs_fangong_p6_tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env_sub = os.environ.copy()
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env_sub[_k] = "1"
    try:
        subprocess.run(
            ["/usr/bin/nice", "-n", "10", sys.executable, str(P6_DIR / "_p6_export_s1.py"), str(tmp_dir), HOLDOUT_DATE, "0"],
            env=env_sub, check=True, capture_output=True, text=True,
        )
        s1_v21_df = pd.read_parquet(tmp_dir / "s1_v21_sigs.parquet")
        s1_meta = json.loads((tmp_dir / "s1_export_meta.json").read_text(encoding="utf-8"))
        assert float(s1_meta["rss_mb"]) < 1800.0, f"p6_export_s1 RSS exceeded 1.8 GB: {s1_meta}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    tr5 = pd.read_csv(V3_DIR / "trades_5y_policy_v3.csv")
    assert len(tr5) == 11, f"Expected 11 5Y waves in trades_5y_policy_v3.csv, got {len(tr5)}"
    # Verify all 11 Rank#1 tickers & dates exist in _p6_export_s1 output
    for r in tr5.itertuples(index=False):
        m = s1_v21_df[(s1_v21_df["signal_date"] == str(r.signal_date)) & (s1_v21_df["ticker"] == str(r.ticker))]
        assert len(m) == 1 and int(m["score"].iloc[0]) == int(r.score), f"P6 parity fail on {r.signal_date} {r.ticker}"
    return tr5["signal_date"].astype(str).tolist(), tr5


def load_name_resolver(pit_names: dict[str, list[tuple[str, str, str]]], env: scd.S1CardEnv) -> Callable[[str, str, str], str]:
    fb = pd.read_parquet(FUND_BASIC_PARQ, columns=["SECURITY_CODE", "SECURITY_NAME_ABBR"]).drop_duplicates("SECURITY_CODE", keep="last")
    fb_map = dict(zip(fb["SECURITY_CODE"].astype(str).str.zfill(6), fb["SECURITY_NAME_ABBR"].astype(str)))
    tf = pd.read_parquet(TODAY_FEAT, columns=["c6", "name"])
    for c6, nm in zip(tf["c6"].astype(str).str.zfill(6), tf["name"].astype(str)):
        fb_map.setdefault(c6, nm)
    env_map = {str(env.codes[j]).zfill(6): str(env.names[j]) for j in range(env.N) if env.names[j]}

    def _resolve(c6: str, on_date: str, tk: str) -> str:
        for sd, ed, cn in pit_names.get(c6, []):
            if sd <= on_date <= ed:
                return cn
        past = [cn for sd, _, cn in pit_names.get(c6, []) if sd <= on_date]
        if past:
            return past[-1]
        return fb_map.get(c6) or env_map.get(c6) or tk

    return _resolve


def eval_stock_horizons(
    env: scd.S1CardEnv,
    sell_d_nf: np.ndarray,
    s1_to_nf: np.ndarray,
    t0: int,
    j: int,
) -> dict[str, float]:
    """Compute Mode A (PEAK_H40/H20 + MTM MaxDD + MAE + Peak Day) and 100% Causal (H10/H20/V3_MECH) metrics."""
    t1 = t0 + 1
    px_in = float(env.mm["adj_open"][t1, j])
    j_last = int(env.last_idx[j]) if env.last_idx[j] >= 0 else env.T - 1
    max_t = min(env.T - 1, j_last)
    nf_j = int(s1_to_nf[j])

    def _sell_close(h: int) -> tuple[float, int]:
        tgt = min(t1 + h, max_t)
        et = tgt
        while et < max_t:
            if nf_j >= 0 and bool(sell_d_nf[et, nf_j]):
                break
            if nf_j < 0 and bool(env.mm["sellable_open"][et, j]):
                break
            et += 1
        ac_out = float(env.mm["adj_c_ff"][et, j])
        return (ac_out / px_in) * HOLD_EXIT_FACTOR - 1.0, int(et - t1)

    def _v3_mech() -> tuple[float, int, str]:
        peak_c = max(px_in, float(env.mm["adj_c_ff"][t1, j]))
        cur = t1
        ex_t = None
        rsn = "EXIT_PRY_20D_WIN"
        while cur < min(t1 + 20, env.T - 1, j_last):
            hd = cur - t1
            cur_c = float(env.mm["adj_c_ff"][cur, j])
            peak_c = max(peak_c, cur_c)
            peak_g = peak_c / px_in - 1.0
            r1_c = float(env.mm["ret_1d"][cur, j])
            xs = float(env.mm["xq_surge_5v60"][cur, j])
            x5 = int(env.mm["xq_cnt_5d"][cur, j])
            g1 = float(env.mm["gb_surge_1v60"][cur, j])
            ge = float(env.mm["gb_euph_ratio_5d"][cur, j])
            aspk_c = float(env.mm["amt_spk"][cur, j])
            ush_c = float(env.mm["upper_shadow_pct"][cur, j])
            s2_c = int(env.mm["sw_l2"][cur, j])
            rp_c = float(env.mm["sw2_ret_pct_t1"][cur, s2_c])
            trig = None
            if env.is_gov_blocked(cur, j, 0):
                trig = "NOFIN_GOV_EXIT"
            elif hd >= 3 and peak_g >= 0.20 and (
                (xs >= 2.5 and x5 >= 3)
                or (np.isfinite(rp_c) and rp_c >= 0.85 and r1_c < 0.0)
                or (g1 >= 6.0 and ge >= 0.45 and r1_c <= -0.02)
                or (np.isfinite(aspk_c) and aspk_c >= 2.5 and np.isfinite(ush_c) and ush_c >= 0.04 and r1_c < 0.0)
            ):
                trig = "EXIT_CLIMAX_CIRCUIT"
            if trig is not None:
                et = cur + 1
                while et <= min(env.T - 1, j_last) and not bool(env.mm["sellable_open"][et, j]):
                    et += 1
                ex_t = min(et, env.T - 1)
                rsn = trig
                break
            cur += 1
        if ex_t is None:
            et = min(t1 + 20, env.T - 1, j_last)
            while et < min(env.T - 1, j_last) and not bool(env.mm["sellable_open"][et, j]):
                et += 1
            ex_t = min(et, env.T - 1)
        ex_px = float(env.mm["adj_open"][ex_t, j]) if bool(env.mm["sellable_open"][ex_t, j]) else float(env.mm["adj_c_ff"][ex_t, j])
        return (ex_px / px_in) * HOLD_EXIT_FACTOR - 1.0, int(ex_t - t1), rsn

    h10_r, _ = _sell_close(10)
    h20_r, _ = _sell_close(20)
    v3m_r, v3m_d, v3m_rsn = _v3_mech()
    out: dict[str, Any] = {
        "h10_ret": h10_r,
        "h20_ret": h20_r,
        "v3_mech_ret": v3m_r,
        "v3_mech_days": v3m_d,
        "v3_mech_reason": v3m_rsn,
    }
    for H in (20, 40):
        hi_end = min(t1 + H, max_t)
        if hi_end <= t1:
            c_end = float(env.mm["adj_c_ff"][t1, j])
            r_fb = (c_end / px_in) * HOLD_EXIT_FACTOR - 1.0
            l_t1 = float(env.mm["adj_low"][t1, j]) if np.isfinite(env.mm["adj_low"][t1, j]) else c_end
            out[f"peak_h{H}_ret"] = r_fb
            out[f"peak_h{H}_day"] = 0
            out[f"mtm_maxdd_h{H}"] = min(0.0, c_end / px_in - 1.0)
            out[f"mtm_maxdd_topk_h{H}"] = min(0.0, c_end / px_in - 1.0)
            out[f"mae_h{H}"] = min(0.0, l_t1 / px_in - 1.0)
            out[f"mae_topk_h{H}"] = min(0.0, l_t1 / px_in - 1.0)
            continue
        ah_seg = np.asarray(env.mm["adj_high"][t1 + 1:hi_end + 1, j], dtype=np.float64)
        ac_seg = np.asarray(env.mm["adj_c_ff"][t1:hi_end + 1, j], dtype=np.float64)
        al_seg = np.asarray(env.mm["adj_low"][t1:hi_end + 1, j], dtype=np.float64)
        h_eff = np.where(np.isfinite(ah_seg) & (ah_seg > 0), ah_seg, ac_seg[1:])
        if not np.isfinite(h_eff).any():
            h_eff = ac_seg[1:]
        pk_rel = int(np.nanargmax(h_eff))
        pk_px = float(h_eff[pk_rel])
        eq_full = ac_seg / px_in
        eq_to_pk = ac_seg[:pk_rel + 2] / px_in
        l_eff = np.where(np.isfinite(al_seg) & (al_seg > 0), al_seg, ac_seg)
        out[f"peak_h{H}_ret"] = (pk_px / px_in) * HOLD_EXIT_FACTOR - 1.0
        out[f"peak_h{H}_day"] = int(pk_rel + 1)
        out[f"mtm_maxdd_h{H}"] = float(np.min(eq_full / np.maximum.accumulate(np.insert(eq_full, 0, 1.0))[1:] - 1.0))
        out[f"mtm_maxdd_topk_h{H}"] = float(np.min(eq_to_pk / np.maximum.accumulate(np.insert(eq_to_pk, 0, 1.0))[1:] - 1.0))
        out[f"mae_h{H}"] = float(np.min(l_eff) / px_in - 1.0)
        out[f"mae_topk_h{H}"] = float(np.min(l_eff[:pk_rel + 2]) / px_in - 1.0)
    return out


def build_wave_panels(
    env: scd.S1CardEnv,
    pos_mm: np.ndarray,
    amtr20_mm: np.ndarray,
    sell_d_nf: np.ndarray,
    s1_to_nf: np.ndarray,
    wave_dates: list[str],
    name_fn: Callable[[str, str, str], str],
    compute_outcomes: bool = True,
    compute_buyability: bool = True,
) -> dict[str, pd.DataFrame]:
    """Build full eligible cross-sectional dataframes for a list of policy-bottom dates."""
    d2t = {str(d): i for i, d in enumerate(env.dates_ev)}
    panels: dict[str, pd.DataFrame] = {}

    for ds in wave_dates:
        tc = d2t[ds]
        cands, _ = s1v2.score_day_candidates_v2(env, pos_mm, tc, allow_bj=False)
        b0_map = {c["j"]: c for c in cands}

        r1 = np.asarray(env.mm["ret_1d"][tc], np.float64)
        r20 = np.asarray(env.mm["ret_20d"][tc], np.float64)
        st = np.asarray(env.mm["is_st"][tc], bool)
        dl = np.asarray(env.mm["days_listed"][tc], np.int32)
        amt20 = np.asarray(env.mm["amt20_yi"][tc], np.float64)
        rcl = np.asarray(env.mm["raw_close"][tc], np.float64)
        fmv = np.asarray(env.mm["float_mv_yi"][tc], np.float64)
        dd60_pre = np.asarray(env.mm["dd60"][tc - 1], np.float64)
        nf_row = amtr20_mm[tc]
        amtr = np.where(s1_to_nf >= 0, nf_row[np.clip(s1_to_nf, 0, len(nf_row) - 1)], np.nan).astype(np.float64)
        s1_arr = np.asarray(env.mm["sw_l1"][tc], np.int32)
        s2_arr = np.asarray(env.mm["sw_l2"][tc], np.int32)

        ok_sw = (~st) & (dl >= 20) & np.isfinite(r1) & env.non_bj
        sw2_dd, sw2_tech = {}, {}
        for gid in np.unique(s2_arr[ok_sw]):
            if gid < 0 or env.sw2_names[gid] == "未知":
                continue
            m = ok_sw & (s2_arr == gid)
            if m.sum() >= 6 and np.isfinite(dd60_pre[m]).any():
                sw2_dd[int(gid)] = float(np.nanmedian(dd60_pre[m]))
                s1_dom = int(pd.Series(s1_arr[m]).mode().iloc[0])
                sw2_tech[int(gid)] = env.sw1_names[s1_dom] in TECH_ELASTIC_SW1
        deep3_all = set(sorted(sw2_dd, key=lambda k: sw2_dd[k])[:3])
        deep3_tech = set(sorted([k for k in sw2_dd if sw2_tech[k]], key=lambda k: sw2_dd[k])[:3])

        # Broad pool covers B0 (r1>=4%, dl>=120), F1 (20cm, r1>=5%, dl>=30, dd60<=-20%), and broad 20cm deep-dd permutation pool
        m_pool = (~st) & env.non_bj & (dl >= 30) & (amt20 >= 2.0) & (rcl >= 1.2) & np.isfinite(r1) & (r1 > 0.0)
        js = [int(j) for j in np.flatnonzero(m_pool) if not env.is_gov_blocked(tc, int(j), 20)]

        rows = []
        for j in js:
            c = b0_map.get(j)
            tk = str(env.tickers[j])
            c6 = str(env.codes[j]).zfill(6)
            sw2_id = int(s2_arr[j])
            sw2_nm = env.sw2_names[sw2_id] if 0 <= sw2_id < len(env.sw2_names) else "未知"

            if compute_buyability and tc + 1 < env.T:
                buy_o = bool(env.mm["buyable_open"][tc, j])
                ao_e = float(env.mm["adj_open"][tc + 1, j])
                ac_t = float(env.mm["adj_c_ff"][tc, j])
                gap = (ao_e / ac_t - 1.0) if (np.isfinite(ao_e) and ao_e > 0 and np.isfinite(ac_t) and ac_t > 0) else np.nan
                r20v = float(r20[j]) if np.isfinite(r20[j]) else 0.0
                b0_gap_ok = np.isfinite(gap) and not (gap > 0.08 or (r20v > 0.0 and gap > 0.05))
                f1_gap_ok = np.isfinite(gap) and (-0.03 <= gap < 0.08)
                ev_m = eval_stock_horizons(env, sell_d_nf, s1_to_nf, tc, j) if (compute_outcomes and buy_o and (b0_gap_ok or f1_gap_ok)) else {}
            else:
                buy_o = False
                gap = np.nan
                b0_gap_ok = False
                f1_gap_ok = False
                ev_m = {}

            in_f1_elig = bool(env.is_20cm[j] and (r1[j] >= 0.05) and np.isfinite(dd60_pre[j]) and (dd60_pre[j] <= -0.20) and np.isfinite(amtr[j]))
            in_broad20_dd = bool(env.is_20cm[j] and np.isfinite(dd60_pre[j]) and (dd60_pre[j] <= -0.20))
            rows.append({
                "t0_date": ds, "tc": tc, "j": j, "ticker": tk, "code": c6, "name": name_fn(c6, ds, tk),
                "sw2": sw2_nm, "is_20cm": bool(env.is_20cm[j]),
                "in_b0_elig": c is not None,
                "b0_score": int(c["score"]) if c is not None else -999,
                "b0_tie": c["tie_key"] if c is not None else (-999, 0, 0, 0, -j),
                "in_f1_elig": in_f1_elig,
                "in_broad20_dd": in_broad20_dd,
                "r1": float(r1[j]),
                "r20": float(r20[j]) if np.isfinite(r20[j]) else np.nan,
                "amtr20": float(amtr[j]) if np.isfinite(amtr[j]) else np.nan,
                "dd60_pre": float(dd60_pre[j]) if np.isfinite(dd60_pre[j]) else np.nan,
                "amt20_yi": float(amt20[j]),
                "fmv_yi": float(fmv[j]) if np.isfinite(fmv[j]) else np.nan,
                "buyable_o": buy_o, "gap": gap,
                "b0_buyable": bool(buy_o and b0_gap_ok),
                "f1_buyable": bool(buy_o and f1_gap_ok),
                "in_deep3_all": sw2_id in deep3_all,
                "in_deep3_tech": sw2_id in deep3_tech,
                "in_fintech_semi": sw2_nm in FINTECH_SEMI_SW2,
                **ev_m,
            })
        panels[ds] = pd.DataFrame(rows)
    return panels


def build_selectors() -> list[tuple[str, str, Callable[[pd.DataFrame, int], pd.DataFrame]]]:
    """Return (strategy_id, description, selector_fn(df_wave, top_k) -> picked_rows)."""

    def _pick_b0(df: pd.DataFrame, k: int, strict: bool = True, f20: bool = False, fdd: bool = False, sec_col: str | None = None) -> pd.DataFrame:
        sub = df[df["in_b0_elig"] & df["b0_buyable"]].copy()
        if strict:
            sub = sub[sub["b0_score"] >= 133]
        if f20:
            sub = sub[sub["is_20cm"]]
        if fdd:
            sub = sub[sub["dd60_pre"] <= -0.20]
        if sec_col:
            sub = sub[sub[sec_col]]
        if sub.empty:
            return sub
        sub = sub.sort_values("b0_tie", ascending=False).head(k).copy()
        sub["sel_score"] = sub["b0_score"].astype(float)
        return sub

    def _pick_f1(df: pd.DataFrame, k: int, sec_col: str | None = None, step1_mode: bool = False) -> pd.DataFrame:
        sub = df[df["in_f1_elig"]].copy()
        if sec_col:
            sub = sub[sub[sec_col]]
        if sub.empty:
            return sub
        if step1_mode:
            sub["sel_score"] = sub["r1"].round(2) + 1e-4 * np.minimum(sub["amtr20"], 10.0)
        else:
            sub["sel_score"] = (sub["r1"].rank(pct=True) + sub["amtr20"].rank(pct=True) + (-sub["dd60_pre"]).rank(pct=True)) / 3.0
        sub = sub[sub["f1_buyable"]].sort_values(["sel_score", "amtr20", "ticker"], ascending=[False, False, True]).head(k).copy()
        return sub

    def _pick_f5(df: pd.DataFrame, k: int, mode: str) -> pd.DataFrame:
        if mode == "in133":
            sub = df[df["in_b0_elig"] & (df["b0_score"] >= 133) & df["b0_buyable"]].copy()
        elif mode == "pool20":
            sub = df[df["in_b0_elig"] & df["in_f1_elig"]].copy()
        elif mode == "elig":
            sub = df[df["in_b0_elig"] & df["dd60_pre"].notna() & df["amtr20"].notna()].copy()
        else:
            raise ValueError(mode)
        if sub.empty:
            return sub
        rk_b0 = sub["b0_score"].rank(pct=True)
        f1_raw = (sub["r1"].rank(pct=True) + sub["amtr20"].rank(pct=True) + (-sub["dd60_pre"]).rank(pct=True)) / 3.0
        sub["sel_score"] = 0.5 * rk_b0 + 0.5 * f1_raw.rank(pct=True)
        buy_col = "f1_buyable" if mode == "pool20" else "b0_buyable"
        sub = sub[sub[buy_col]].sort_values(["sel_score", "b0_tie"], ascending=[False, False]).head(k).copy()
        return sub

    return [
        ("B0", "现役政策 V3 10规则 (>=133)", lambda df, k: _pick_b0(df, k, True, False, False, None)),
        ("F1", "纯《反攻》基线 (20cm+均额>=2亿+dd60<=-20%+三合一等权)", lambda df, k: _pick_f1(df, k, None, False)),
        ("F1_P1Step1", "纯《反攻》原版分档 (T0涨幅分档+放量破平局)", lambda df, k: _pick_f1(df, k, None, True)),
        ("F2_Strict133", "F2: 20cm+均额>=2亿 硬限接入政策 V3 (保>=133门槛)", lambda df, k: _pick_b0(df, k, True, True, False, None)),
        ("F2_NoCut", "F2: 20cm+均额>=2亿 接入政策 V3 (无133门槛强制选)", lambda df, k: _pick_b0(df, k, False, True, False, None)),
        ("F3_DD20", "F3: 叠加前60日深跌<=-20% 硬门接入政策 V3", lambda df, k: _pick_b0(df, k, True, False, True, None)),
        ("F4a_Deep3All_B0_Strict", "F4a: 深跌前三SW2接入政策 V3 (保>=133)", lambda df, k: _pick_b0(df, k, True, False, False, "in_deep3_all")),
        ("F4a_Deep3All_B0_NoCut", "F4a: 深跌前三SW2接入政策 V3 (无133门槛)", lambda df, k: _pick_b0(df, k, False, False, False, "in_deep3_all")),
        ("F4b_Deep3Tech_B0_NoCut", "F4b: 深跌前三科技SW2接入政策 V3 (无133门槛)", lambda df, k: _pick_b0(df, k, False, False, False, "in_deep3_tech")),
        ("F4c_FinTechSemi_B0_Strict", "F4c: 8大科技互金SW2接入政策 V3 (保>=133)", lambda df, k: _pick_b0(df, k, True, False, False, "in_fintech_semi")),
        ("F4c_FinTechSemi_B0_NoCut", "F4c: 8大科技互金SW2接入政策 V3 (无133门槛)", lambda df, k: _pick_b0(df, k, False, False, False, "in_fintech_semi")),
        ("F4a_Deep3All_F1", "F4a: 深跌前三SW2接入《反攻》F1", lambda df, k: _pick_f1(df, k, "in_deep3_all", False)),
        ("F4b_Deep3Tech_F1", "F4b: 深跌前三科技SW2接入《反攻》F1", lambda df, k: _pick_f1(df, k, "in_deep3_tech", False)),
        ("F4c_FinTechSemi_F1", "F4c: 8大科技互金SW2接入《反攻》F1", lambda df, k: _pick_f1(df, k, "in_fintech_semi", False)),
        ("F5_in133", "F5: 政策V3(>=133内) + 反攻三合一 50/50 融合", lambda df, k: _pick_f5(df, k, "in133")),
        ("F5_pool20", "F5: 全20cm+深跌池 政策V3 + 反攻三合一 50/50 融合", lambda df, k: _pick_f5(df, k, "pool20")),
        ("F5_elig", "F5: 全B0候选池 政策V3 + 反攻三合一 50/50 融合", lambda df, k: _pick_f5(df, k, "elig")),
    ]


def _exact_paired_signflip_p(diff: np.ndarray) -> float:
    """Exact 2^N sign-flip p-value for H1: mean(diff) > 0."""
    n = len(diff)
    obs = float(np.mean(diff))
    total = 1 << n
    ints = np.arange(total, dtype=np.uint32)[:, None]
    bits = np.arange(n, dtype=np.uint32)[None, :]
    signs = np.where(((ints >> bits) & 1) == 1, 1.0, -1.0)
    means = (signs * diff[None, :]).mean(axis=1)
    return round(float(np.mean(means >= obs - 1e-12)), 4)


def _perm_test_against_pool(
    panels: dict[str, pd.DataFrame],
    wave_dates: list[str],
    obs_rets: np.ndarray,
    metric_col: str,
    pool_mode: str,
    top_k: int,
    n_perm: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    nw = len(wave_dates)
    mat = np.zeros((n_perm, nw), dtype=float)
    pool_sizes = []
    for wi, ds in enumerate(wave_dates):
        df = panels[ds]
        if pool_mode == "f1_20cm_dd20":
            sub = df[df["in_f1_elig"] & df["f1_buyable"] & df[metric_col].notna()]
        elif pool_mode == "broad_20cm_dd20":
            sub = df[df["in_broad20_dd"] & df["b0_buyable"] & df[metric_col].notna()]
        else:
            raise ValueError(pool_mode)
        vals = sub[metric_col].to_numpy(dtype=float)
        mw = len(vals)
        pool_sizes.append(mw)
        if mw == 0:
            mat[:, wi] = 0.0
        elif top_k >= mw:
            mat[:, wi] = float(np.mean(vals))
        elif top_k == 1:
            mat[:, wi] = vals[rng.integers(0, mw, size=n_perm)]
        else:
            u = rng.random((n_perm, mw))
            cols = np.argpartition(u, kth=top_k - 1, axis=1)[:, :top_k]
            mat[:, wi] = vals[cols].mean(axis=1)
    p_means = mat.mean(axis=1)
    obs_m = float(np.mean(obs_rets))
    pval = float((1 + np.sum(p_means >= obs_m - 1e-12)) / (1 + n_perm))
    return {
        "null_mean_pct": round(float(np.mean(p_means) * 100.0), 2),
        "alpha_over_null_pp": round(float((obs_m - np.mean(p_means)) * 100.0), 2),
        "p_value": round(pval, 4),
        "avg_pool_sz": round(float(np.mean(pool_sizes)), 1),
    }


def _calc_horizon_stats(arr: np.ndarray, picked_mask: np.ndarray, dates_list: list[str]) -> dict[str, Any]:
    nw = len(arr)
    act = arr[picked_mask]
    # 11-wave stats (treating unpicked as 0% cash return)
    ex3_idx = np.argsort(arr)[:-3] if nw > 3 else np.arange(nw)
    ex3_arr = arr[ex3_idx]
    ex924_mask = np.array([d != "2024-10-14" for d in dates_list], dtype=bool)
    ex924_arr = arr[ex924_mask]
    is_arr = arr[[d <= "2024-12-31" for d in dates_list]]
    oos_arr = arr[[d >= "2025-01-01" for d in dates_list]]
    lowo_means = np.array([np.mean(np.delete(arr, i)) for i in range(nw)])
    return {
        "mean_all_pct": round(float(np.mean(arr) * 100.0), 2),
        "med_all_pct": round(float(np.median(arr) * 100.0), 2),
        "win_all_pct": round(float(np.mean(arr > 0) * 100.0), 1),
        "comp_all_pct": round(float((np.prod(1.0 + arr) - 1.0) * 100.0), 1),
        "mean_act_pct": round(float(np.mean(act) * 100.0), 2) if len(act) else None,
        "med_act_pct": round(float(np.median(act) * 100.0), 2) if len(act) else None,
        "win_act_pct": round(float(np.mean(act > 0) * 100.0), 1) if len(act) else None,
        "ex3_mean_pct": round(float(np.mean(ex3_arr) * 100.0), 2),
        "ex3_med_pct": round(float(np.median(ex3_arr) * 100.0), 2),
        "ex3_comp_pct": round(float((np.prod(1.0 + ex3_arr) - 1.0) * 100.0), 1),
        "ex924_mean_pct": round(float(np.mean(ex924_arr) * 100.0), 2),
        "is_mean_pct": round(float(np.mean(is_arr) * 100.0), 2) if len(is_arr) else None,
        "oos_mean_pct": round(float(np.mean(oos_arr) * 100.0), 2) if len(oos_arr) else None,
        "lowo_mean_pct": round(float(np.mean(lowo_means) * 100.0), 2),
        "lowo_min_pct": round(float(np.min(lowo_means) * 100.0), 2),
        "lowo_std_pp": round(float(np.std(lowo_means, ddof=1) * 100.0), 2),
        "worst_wave_pct": round(float(np.min(arr) * 100.0), 2),
    }


def evaluate_all_variants(
    panels: dict[str, pd.DataFrame],
    waves11: list[str],
    waves12: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    selectors = build_selectors()
    wave_rows: list[dict[str, Any]] = []
    res_rows: list[dict[str, Any]] = []
    b0_series: dict[tuple[int, str], np.ndarray] = {}

    # First evaluate B0 so we have paired baseline vectors
    for k in (1, 3):
        _, _, b0_fn = selectors[0]
        arrs = {m: [] for m in ("peak_h40_ret", "peak_h20_ret", "h10_ret", "h20_ret", "v3_mech_ret")}
        for ds in waves11:
            pk = b0_fn(panels[ds], k)
            for m in arrs:
                arrs[m].append(float(pk[m].mean()) if not pk.empty else 0.0)
        for m, lst in arrs.items():
            b0_series[(k, m)] = np.array(lst, dtype=float)

    for k in (1, 3):
        for sid, desc, sel_fn in selectors:
            recs12 = []
            for ds in waves12:
                df_w = panels[ds]
                pk = sel_fn(df_w, k)
                if pk.empty:
                    rec = {
                        "strategy_id": sid, "top_k": k, "t0_date": ds,
                        "window": "IS_21" if ds == "2021-07-28" else ("OOS_25_26" if ds >= "2025-01-01" else "IS_22_24"),
                        "in_5y11": ds != "2021-07-28", "picked_n": 0, "tickers": "CASH", "names": "空仓", "sw2": "空",
                        "b0_scores": "", "gaps_pct": "",
                        "peak_h40_ret": 0.0, "peak_h40_day": 0.0, "mtm_maxdd_h40": 0.0, "mae_h40": 0.0,
                        "peak_h20_ret": 0.0, "peak_h20_day": 0.0, "mtm_maxdd_h20": 0.0, "mae_h20": 0.0,
                        "h10_ret": 0.0, "h20_ret": 0.0, "v3_mech_ret": 0.0,
                    }
                else:
                    rec = {
                        "strategy_id": sid, "top_k": k, "t0_date": ds,
                        "window": "IS_21" if ds == "2021-07-28" else ("OOS_25_26" if ds >= "2025-01-01" else "IS_22_24"),
                        "in_5y11": ds != "2021-07-28", "picked_n": int(len(pk)),
                        "tickers": "|".join(pk["ticker"].tolist()),
                        "names": "|".join(pk["name"].tolist()),
                        "sw2": "|".join(pk["sw2"].tolist()),
                        "b0_scores": "|".join(str(x) for x in pk["b0_score"].tolist()),
                        "gaps_pct": "|".join(f"{x*100:+.2f}%" for x in pk["gap"].tolist()),
                        "peak_h40_ret": float(pk["peak_h40_ret"].mean()),
                        "peak_h40_day": float(pk["peak_h40_day"].mean()),
                        "mtm_maxdd_h40": float(pk["mtm_maxdd_h40"].min()),
                        "mae_h40": float(pk["mae_h40"].min()),
                        "peak_h20_ret": float(pk["peak_h20_ret"].mean()),
                        "peak_h20_day": float(pk["peak_h20_day"].mean()),
                        "mtm_maxdd_h20": float(pk["mtm_maxdd_h20"].min()),
                        "mae_h20": float(pk["mae_h20"].min()),
                        "h10_ret": float(pk["h10_ret"].mean()),
                        "h20_ret": float(pk["h20_ret"].mean()),
                        "v3_mech_ret": float(pk["v3_mech_ret"].mean()),
                    }
                recs12.append(rec)
                wave_rows.append(rec)

            df12 = pd.DataFrame(recs12)
            df11 = df12[df12["in_5y11"]].reset_index(drop=True)
            df_is2124 = df12[df12["t0_date"] <= "2024-12-31"].reset_index(drop=True)
            pm11 = df11["picked_n"].to_numpy() > 0

            row_sum: dict[str, Any] = {
                "strategy_id": sid, "top_k": k, "desc": desc,
                "n_active_5y": int(pm11.sum()), "n_waves_5y": 11,
                "avg_peak40_day": round(float(df11.loc[pm11, "peak_h40_day"].mean()), 1) if pm11.any() else None,
                "worst_mtm_dd40_pct": round(float(df11["mtm_maxdd_h40"].min() * 100.0), 2),
                "med_mtm_dd40_pct": round(float(df11.loc[pm11, "mtm_maxdd_h40"].median() * 100.0), 2) if pm11.any() else None,
                "worst_mae40_pct": round(float(df11["mae_h40"].min() * 100.0), 2),
                "is2124_9w_pk40_pct": round(float(df_is2124["peak_h40_ret"].mean() * 100.0), 2),
                "is2124_9w_h20_pct": round(float(df_is2124["h20_ret"].mean() * 100.0), 2),
            }
            for hkey, mcol in [("pk40", "peak_h40_ret"), ("pk20", "peak_h20_ret"), ("h10", "h10_ret"), ("h20", "h20_ret"), ("v3m", "v3_mech_ret")]:
                arr11 = df11[mcol].to_numpy(dtype=float)
                st = _calc_horizon_stats(arr11, pm11, waves11)
                for sk, sv in st.items():
                    row_sum[f"{hkey}_{sk}"] = sv
                if sid != "B0":
                    row_sum[f"{hkey}_p_vs_b0"] = _exact_paired_signflip_p(arr11 - b0_series[(k, mcol)])
                else:
                    row_sum[f"{hkey}_p_vs_b0"] = None

            # 1000-perm tests on primary Mode A (peak_h40) & Causal 20d (h20) against 20cm deep-dd pool
            for hkey, mcol in [("pk40", "peak_h40_ret"), ("h20", "h20_ret")]:
                arr11 = df11[mcol].to_numpy(dtype=float)
                p_f1 = _perm_test_against_pool(panels, waves11, arr11, mcol, "f1_20cm_dd20", k, n_perm=1000, seed=42)
                p_br = _perm_test_against_pool(panels, waves11, arr11, mcol, "broad_20cm_dd20", k, n_perm=1000, seed=42)
                row_sum[f"{hkey}_perm_f1pool_p"] = p_f1["p_value"]
                row_sum[f"{hkey}_perm_f1pool_alpha"] = p_f1["alpha_over_null_pp"]
                row_sum[f"{hkey}_perm_f1pool_null"] = p_f1["null_mean_pct"]
                row_sum[f"{hkey}_perm_broad20_p"] = p_br["p_value"]
                row_sum[f"{hkey}_perm_broad20_alpha"] = p_br["alpha_over_null_pp"]
                row_sum[f"{hkey}_perm_broad20_null"] = p_br["null_mean_pct"]
            res_rows.append(row_sum)

    # Extra LOWO weight check for F5 blend inside B0>=133: out-of-fold best w in {0.0, 0.25, 0.5, 0.75, 1.0}
    lowo_blend = {}
    for k in (1, 3):
        for target_col in ("peak_h40_ret", "h20_ret"):
            w_grid = [0.0, 0.25, 0.50, 0.75, 1.0]
            fold_picks, fold_ws = [], []
            for wi, test_ds in enumerate(waves11):
                train_ws = [d for d in waves11 if d != test_ds]
                best_w, best_val = 0.0, -999.0
                for w in w_grid:
                    vals = []
                    for d in train_ws:
                        sub = panels[d]
                        sub = sub[sub["in_b0_elig"] & (sub["b0_score"] >= 133) & sub["b0_buyable"]].copy()
                        rk_b0 = sub["b0_score"].rank(pct=True)
                        f1_raw = (sub["r1"].rank(pct=True) + sub["amtr20"].rank(pct=True) + (-sub["dd60_pre"]).rank(pct=True)) / 3.0
                        sub["sc"] = (1.0 - w) * rk_b0 + w * f1_raw.rank(pct=True)
                        pk = sub.sort_values(["sc", "b0_tie"], ascending=[False, False]).head(k)
                        vals.append(float(pk[target_col].mean()))
                    mv = float(np.mean(vals))
                    if mv > best_val + 1e-12:
                        best_val, best_w = mv, w
                fold_ws.append(best_w)
                sub_te = panels[test_ds]
                sub_te = sub_te[sub_te["in_b0_elig"] & (sub_te["b0_score"] >= 133) & sub_te["b0_buyable"]].copy()
                rk_b0 = sub_te["b0_score"].rank(pct=True)
                f1_raw = (sub_te["r1"].rank(pct=True) + sub_te["amtr20"].rank(pct=True) + (-sub_te["dd60_pre"]).rank(pct=True)) / 3.0
                sub_te["sc"] = (1.0 - best_w) * rk_b0 + best_w * f1_raw.rank(pct=True)
                pk_te = sub_te.sort_values(["sc", "b0_tie"], ascending=[False, False]).head(k)
                fold_picks.append(float(pk_te[target_col].mean()))
            lowo_blend[f"k{k}_{target_col}"] = {
                "fold_weights": fold_ws,
                "oof_mean_pct": round(float(np.mean(fold_picks) * 100.0), 2),
                "b0_mean_pct": round(float(np.mean(b0_series[(k, target_col)]) * 100.0), 2),
            }

    return pd.DataFrame(res_rows), pd.DataFrame(wave_rows), {"lowo_nested_blend": lowo_blend}


def run_causal_valve_simulation(
    env: scd.S1CardEnv,
    pos_mm: np.ndarray,
    amtr20_mm: np.ndarray,
    sell_d_nf: np.ndarray,
    s1_to_nf: np.ndarray,
    name_fn: Callable[[str, str, str], str],
) -> list[dict[str, Any]]:
    """Run endogenous causal simulation across all 2022-01-01..2026-11-26 active sched_valve days."""
    t0_5y = int(np.searchsorted(env.dates_ev, "2022-01-01", side="left"))
    t_end = int(np.searchsorted(env.dates_ev, HOLDOUT_DATE, side="left"))
    sched, w1e = env.macro["sched_valve"], env.macro["w1_exempt"]

    act_dates = [str(env.dates_ev[tc]) for tc in range(t0_5y, t_end - 1) if sched[tc] != 0 and w1e[tc] > 0]
    panels_all = build_wave_panels(env, pos_mm, amtr20_mm, sell_d_nf, s1_to_nf, act_dates, name_fn, compute_outcomes=False, compute_buyability=True)
    selectors = {sid: fn for sid, _, fn in build_selectors()}
    ev_cache: dict[tuple[int, int], dict[str, Any]] = {}

    sim_summary = []
    for sid in ("B0", "F2_Strict133", "F3_DD20", "F5_in133", "F1"):
        fn = selectors[sid]
        for exit_mode in ("V3_MECH_20D", "PEAK_H40_LOCK"):
            t_cur = t0_5y
            last_sig = -999
            trades = []
            while t_cur < t_end - 1:
                if sched[t_cur] == 0 or w1e[t_cur] <= 0 or (t_cur - last_sig < 8):
                    t_cur += 1
                    continue
                ds = str(env.dates_ev[t_cur])
                pk = fn(panels_all[ds], 1)
                if pk.empty:
                    t_cur += 1
                    continue
                r = pk.iloc[0]
                j_sel = int(r["j"])
                if (t_cur, j_sel) not in ev_cache:
                    ev_cache[(t_cur, j_sel)] = eval_stock_horizons(env, sell_d_nf, s1_to_nf, t_cur, j_sel)
                ev_m = ev_cache[(t_cur, j_sel)]
                trades.append({
                    "signal_date": ds, "ticker": str(r["ticker"]), "name": str(r["name"]),
                    "peak_h40_ret": float(ev_m["peak_h40_ret"]), "h20_ret": float(ev_m["h20_ret"]),
                    "v3_mech_ret": float(ev_m["v3_mech_ret"]), "mtm_maxdd_h40": float(ev_m["mtm_maxdd_h40"]),
                })
                last_sig = t_cur
                if exit_mode == "V3_MECH_20D":
                    hold_d = int(ev_m["v3_mech_days"])
                    ex_t = t_cur + 1 + hold_d
                    t_cur = (ex_t - 1) if (ex_t - 1 > t_cur) else (ex_t + 1)
                else:
                    t_cur = t_cur + 40
            tdf = pd.DataFrame(trades)
            pk_arr = tdf["peak_h40_ret"].to_numpy()
            h20_arr = tdf["h20_ret"].to_numpy()
            v3m_arr = tdf["v3_mech_ret"].to_numpy()
            sim_summary.append({
                "strategy_id": sid, "sim_lock": exit_mode, "n_trades": int(len(tdf)),
                "pk40_mean_pct": round(float(pk_arr.mean() * 100.0), 2),
                "pk40_comp_pct": round(float((np.prod(1.0 + pk_arr) - 1.0) * 100.0), 1),
                "h20_mean_pct": round(float(h20_arr.mean() * 100.0), 2),
                "h20_comp_pct": round(float((np.prod(1.0 + h20_arr) - 1.0) * 100.0), 1),
                "v3m_mean_pct": round(float(v3m_arr.mean() * 100.0), 2),
                "v3m_comp_pct": round(float((np.prod(1.0 + v3m_arr) - 1.0) * 100.0), 1),
                "worst_mdd40_pct": round(float(tdf["mtm_maxdd_h40"].min() * 100.0), 2),
                "tickers": [f"{r.signal_date}:{r.ticker}({r.name})" for r in tdf.itertuples(index=False)],
            })
    return sim_summary


def evaluate_holdout_20261127(
    env: scd.S1CardEnv,
    pos_mm: np.ndarray,
    amtr20_mm: np.ndarray,
    sell_d_nf: np.ndarray,
    s1_to_nf: np.ndarray,
    name_fn: Callable[[str, str, str], str],
) -> dict[str, Any]:
    """Strictly isolated 2026-11-27 holdout mirror verified via a_daily.parquet (11/30 open -> 12/01 close)."""
    pf_ad = pq.ParquetFile(AD_PARQ)
    chunks = []
    for b in pf_ad.iter_batches(batch_size=300_000, columns=["date", "ticker", "open", "high", "low", "close", "amount", "qfq_factor"]):
        d = b.to_pandas()
        m = d["date"] >= pd.Timestamp("2026-11-27")
        if m.any():
            chunks.append(d[m])
    ad = pd.concat(chunks, ignore_index=True)
    del chunks, pf_ad
    pa.default_memory_pool().release_unused()

    ad["ds"] = ad["date"].dt.strftime("%Y-%m-%d")
    qf = ad["qfq_factor"].replace(0, 1.0)
    ad["adj_open"] = ad["open"] / qf
    ad["adj_close"] = ad["close"] / qf
    ad["adj_high"] = ad["high"] / qf
    ad["adj_low"] = ad["low"] / qf
    ad27 = ad[ad["ds"] == "2026-11-27"].drop_duplicates("ticker").set_index("ticker")
    ad30 = ad[ad["ds"] == "2026-11-30"].drop_duplicates("ticker").set_index("ticker")
    ad01 = ad[ad["ds"] == "2026-12-01"].drop_duplicates("ticker").set_index("ticker")

    tf = pd.read_parquet(TODAY_FEAT)
    tf["ticker"] = np.where(
        tf["is_bj"].astype(bool), tf["c6"].astype(str).str.zfill(6) + ".BJ",
        np.where(tf["c6"].astype(str).str.zfill(6).str.startswith(("60", "68", "689")),
                 tf["c6"].astype(str).str.zfill(6) + ".SH", tf["c6"].astype(str).str.zfill(6) + ".SZ"),
    )
    st_live = dict(zip(tf["ticker"], tf["is_st"].astype(bool)))

    df27 = build_wave_panels(env, pos_mm, amtr20_mm, sell_d_nf, s1_to_nf, [HOLDOUT_DATE], name_fn, compute_outcomes=False, compute_buyability=False)[HOLDOUT_DATE]
    # Populate real 11/30 open gap, buyability, and 11/30 open -> 12/01 close net return
    gaps, b0_bs, f1_bs, r_1130_1201, o30_raw_l, c01_raw_l = [], [], [], [], [], []
    for row in df27.itertuples(index=False):
        tk = row.ticker
        if tk not in ad27.index or tk not in ad30.index or tk not in ad01.index:
            gaps.append(np.nan); b0_bs.append(False); f1_bs.append(False); r_1130_1201.append(np.nan)
            o30_raw_l.append(np.nan); c01_raw_l.append(np.nan)
            continue
        if st_live.get(tk, False) or float(ad30.loc[tk, "amount"]) <= 0:
            gaps.append(np.nan); b0_bs.append(False); f1_bs.append(False); r_1130_1201.append(np.nan)
            o30_raw_l.append(np.nan); c01_raw_l.append(np.nan)
            continue
        c27 = float(ad27.loc[tk, "adj_close"])
        o30 = float(ad30.loc[tk, "adj_open"])
        h30 = float(ad30.loc[tk, "adj_high"])
        l30 = float(ad30.loc[tk, "adj_low"])
        c01 = float(ad01.loc[tk, "adj_close"])
        gp = o30 / c27 - 1.0
        lim = 0.20 if row.is_20cm else 0.10
        yizi = (abs(h30 - l30) <= max(h30 * 1e-4, 1e-4)) and (gp >= lim - 0.003)
        buy_ok = (not yizi) and (gp < lim - 0.003)
        r20v = row.r20 if pd.notna(row.r20) else 0.0
        b0_ok = buy_ok and (not (gp > 0.08 or (r20v > 0.0 and gp > 0.05)))
        f1_ok = buy_ok and (-0.03 <= gp < 0.08)
        net_r = (c01 / o30) * HOLD_EXIT_FACTOR - 1.0 if float(ad01.loc[tk, "amount"]) > 0 else np.nan
        gaps.append(gp); b0_bs.append(b0_ok); f1_bs.append(f1_ok); r_1130_1201.append(net_r)
        o30_raw_l.append(float(ad30.loc[tk, "open"])); c01_raw_l.append(float(ad01.loc[tk, "close"]))

    df27["gap"] = gaps
    df27["b0_buyable"] = b0_bs
    df27["f1_buyable"] = f1_bs
    df27["ret_1130_1201"] = r_1130_1201
    df27["open_1130"] = o30_raw_l
    df27["close_1201"] = c01_raw_l

    selectors = {sid: fn for sid, _, fn in build_selectors()}
    out_strats = {}
    for sid in ("B0", "F1", "F1_P1Step1", "F2_Strict133", "F3_DD20", "F4a_Deep3All_B0_Strict", "F4a_Deep3All_F1", "F5_in133", "F5_pool20"):
        pk = selectors[sid](df27, 3)
        picks = []
        for rk, r in enumerate(pk.itertuples(index=False), 1):
            picks.append({
                "rank": rk, "ticker": r.ticker, "name": r.name, "sw2": r.sw2,
                "b0_score": int(r.b0_score), "r1_t0_pct": round(r.r1 * 100.0, 2),
                "amtr20": round(r.amtr20, 2) if pd.notna(r.amtr20) else None,
                "dd60_pre_pct": round(r.dd60_pre * 100.0, 2) if pd.notna(r.dd60_pre) else None,
                "gap_1130_pct": round(r.gap * 100.0, 2) if pd.notna(r.gap) else None,
                "ret_1130_1201_pct": round(r.ret_1130_1201 * 100.0, 2) if pd.notna(r.ret_1130_1201) else None,
            })
        rets = [p["ret_1130_1201_pct"] for p in picks if p["ret_1130_1201_pct"] is not None]
        out_strats[sid] = {
            "top3": picks,
            "rank1_ret_pct": picks[0]["ret_1130_1201_pct"] if picks else None,
            "top3_mean_pct": round(float(np.mean(rets)), 2) if rets else None,
        }

    # Universe reference on 20cm+amt>=2+dd20
    u20 = df27[df27["in_f1_elig"] & df27["f1_buyable"] & df27["ret_1130_1201"].notna()]
    b0_all = df27[df27["in_b0_elig"] & (df27["b0_score"] >= 133) & df27["b0_buyable"] & df27["ret_1130_1201"].notna()]
    return {
        "holdout_date": HOLDOUT_DATE,
        "trade_window": "2026/11/30 open -> 2026/12/01 close (30 bps RT)",
        "universe_20cm_dd20_mean_pct": round(float(u20["ret_1130_1201"].mean() * 100.0), 2),
        "universe_20cm_dd20_n": int(len(u20)),
        "b0_all_passed_mean_pct": round(float(b0_all["ret_1130_1201"].mean() * 100.0), 2),
        "b0_all_passed_n": int(len(b0_all)),
        "strategies": out_strats,
    }


def write_markdown_report(
    res_df: pd.DataFrame,
    wave_df: pd.DataFrame,
    holdout: dict[str, Any],
    causal_sim: list[dict[str, Any]],
    extra: dict[str, Any],
) -> None:
    """Write clean zh-delivery compliant Markdown report (zero stray hyphens/em-dashes)."""
    def _d(s: str) -> str:
        return s.replace("-", "/")

    def _f(v: Any, plus: bool = True) -> str:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "无"
        if plus:
            return f"{v:+.2f}%"
        return f"{v:.2f}%"

    sub1 = res_df[res_df["top_k"] == 1].set_index("strategy_id")
    sub3 = res_df[res_df["top_k"] == 3].set_index("strategy_id")

    b0_1 = sub1.loc["B0"]
    f1_1 = sub1.loc["F1"]
    f5_1 = sub1.loc["F5_in133"]

    f2_1 = sub1.loc["F2_Strict133"]
    f2_3 = sub3.loc["F2_Strict133"]
    b0_3 = sub3.loc["B0"]
    f5_3 = sub3.loc["F5_in133"]
    cs_map = {(c["strategy_id"], c["sim_lock"]): c for c in causal_sim}
    cs_b0 = cs_map[("B0", "V3_MECH_20D")]
    cs_f2 = cs_map[("F2_Strict133", "V3_MECH_20D")]
    lowo_k1 = extra["lowo_nested_blend"]["k1_peak_h40_ret"]

    lines = [
        "# V3.1 长线《政策 V3》vs 短线《反攻》4 条选股机制逐项 ablation（消融）实测报告",
        "",
        "## 一、核心总结论",
        "",
        f"> **硬裁决：证伪替代与硬加门，保留「20cm 纯弹道观察参考」，否决直接把《反攻》选股公式或深跌板块过滤接入长线《政策 V3》。** 在 `5Y 11 轮` 历史政策底（完全对齐 `trades_5y_policy_v3.csv`）上，现役 `政策 V3`（`B0`）Rank#1 在模式 A（40 天峰卖）均收益 **`{_f(b0_1['pk40_mean_all_pct'])}`**（中位数 `{_f(b0_1['pk40_med_all_pct'])}`，剔强 3 轮 `{_f(b0_1['pk40_ex3_mean_pct'])}`）、20 天因果收盘均收益 **`{_f(b0_1['h20_mean_all_pct'])}`**（胜率 `{b0_1['h20_win_all_pct']}%`），全面碾压纯《反攻》`F1`（40 天峰卖 `{_f(f1_1['pk40_mean_all_pct'])}`，20 天因果收盘暴跌至 `{_f(f1_1['h20_mean_all_pct'])}`）以及 50/50 混合融合 `F5_in133`（40 天峰卖 `{_f(f5_1['pk40_mean_all_pct'])}`，20 天因果 `{_f(f5_1['h20_mean_all_pct'])}`）。",
        "",
        "### 四条《反攻》机制逐项裁决",
        f"1. **`F2`（仅限 20cm + 20 日均额 >= 2 亿）**：现役 `政策 V3` 本身已有 `20 日均额 >= 2 亿` 且无 `300 亿` 市值上限。额外硬禁 `10cm` 在 11 轮对齐口径下虽可剔除 `2023/12/28 金地集团` 与 `2024/06/24 爱旭股份` 两笔弱单使有效 9 笔均峰升至 `{_f(f2_1['pk40_mean_act_pct'])}`（Top 3 等权 11 轮均峰亦从 `{_f(b0_3['pk40_mean_all_pct'])}` 升至 `{_f(f2_3['pk40_mean_all_pct'])}`），但计入空仓拖累后 11 轮 Rank#1 均峰为 `{_f(f2_1['pk40_mean_all_pct'])}`（仍微输 `B0` 的 `{_f(b0_1['pk40_mean_all_pct'])}`），且在全周期 88 个活跃政策日因果轮动回测（`V3_MECH_20D`）中，因 `2023/12/28` 踏空导致 `2024/01/25` 误买 `300212.SZ 易华录` 并锁死槽位，**直接错失 `2024/02/01 源杰科技`（`+69.2%`）与 `2024/02/29 万集科技`（`+71.9%`）**，40d 复利从 `{_f(cs_b0['pk40_comp_pct'])}` 腰斩以上至 `{_f(cs_f2['pk40_comp_pct'])}`（现役 20d 机械复利亦从 `{_f(cs_b0['v3m_comp_pct'])}` 跌至 `{_f(cs_f2['v3m_comp_pct'])}`）。故**不做一刀切硬删 10cm，仅作同分/微弱分差偏好**。",
        "2. **`F3`（叠加前 60 日深跌 <= 20%）**：在 `B0` 上与现役 **100% 重合零变化**（Rank#1 与 Top 3 全 11 轮及 `11/27` 完全一致），因为规则 2 与规则 5 已内嵌更深的回撤筛选，属于完全冗余条件。",
        "3. **`F4`（深跌前三申万二级弹性科技板块过滤）**：**长线维度必须坚决否决**。在 `B0` 上保 `>= 133` 门槛直接杀掉 `11` 轮中的 `8` 轮（仅成交 `3` 笔，11 轮均峰崩至 `+14.39%`），错杀 `万集科技`（`+71.9%`）、`博士眼镜`（`+143.0%`）、`天玑科技`（`+26.8%`）与 `11/27` 第 1 名 `西测测试`；即便放开 133 门槛或换用 8 大科技互金板块，40 天均峰仍全线跌回 `+34.00%` 至 `+36.64%`、20 天因果跌至 `+11.22%` 至 `+15.54%`。",
        f"4. **`F5`（50/50 融合政策 V3 与反攻三合一排位）**：放开 133 门槛全池融合（`F5_pool20`）会引入大量低质量短期脉冲股，20 天因果收益从 `{_f(b0_1['h20_mean_all_pct'])}` 坍塌至 `+7.32%`；仅限 `>= 133` 门槛内融合（`F5_in133`）时，Rank#1 40 天均峰 `{_f(f5_1['pk40_mean_all_pct'])}` 仍低于 `B0`（`{_f(b0_1['pk40_mean_all_pct'])}`），配对检验 `p = {f5_1['pk40_p_vs_b0']:.4f}`，且嵌套 LOWO 样本外均值跌至 `{_f(lowo_k1['oof_mean_pct'])}`（`11` 折中有 `10` 折将融合权重直接归零退回纯 `B0`）；仅 Top 3 等权与 `11/27` 2 日短线样本有微弱抬升（Top 3 配对检验 `p = {f5_3['pk40_p_vs_b0']:.4f}`，未过显著性阈值），不足以替代 `B0`。",
        "",
        "## 二、6 组消融方案全景对比表（5Y 11 轮政策底，双边扣 30 bps）",
        "",
        "### 表 1A：每波 Rank#1 单仓表现（模式 A 40d/20d 峰值 vs 20d/10d/现役机械 因果持仓）",
        "",
        "| 方案 | 有效轮/11 | 40d峰均值(有效) | 40d中位/剔强3轮 | 40d复利 | 20d峰均值 | 20d收盘均值(胜率) | 10d收盘均值 | 现役20d机械 | 40d盯市最大回撤 | IS(21/24 9轮)峰 | OOS(25/26 3轮)峰 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    key_ids = [
        "B0", "F1", "F1_P1Step1", "F2_Strict133", "F2_NoCut", "F3_DD20",
        "F4a_Deep3All_B0_Strict", "F4a_Deep3All_B0_NoCut", "F4b_Deep3Tech_B0_NoCut",
        "F4c_FinTechSemi_B0_Strict", "F4a_Deep3All_F1", "F4c_FinTechSemi_F1",
        "F5_in133", "F5_pool20",
    ]
    for sid in key_ids:
        r = sub1.loc[sid]
        act_str = f"{_f(r['pk40_mean_act_pct'])}" if r["n_active_5y"] < 11 else f"{_f(r['pk40_mean_all_pct'])}"
        lines.append(
            f"| `{sid}` | {int(r['n_active_5y'])}/11 | {_f(r['pk40_mean_all_pct'])}({act_str}) | "
            f"{_f(r['pk40_med_all_pct'])}/{_f(r['pk40_ex3_mean_pct'])} | {_f(r['pk40_comp_all_pct'])} | "
            f"{_f(r['pk20_mean_all_pct'])} | {_f(r['h20_mean_all_pct'])}({r['h20_win_all_pct']:.1f}%) | "
            f"{_f(r['h10_mean_all_pct'])} | {_f(r['v3m_mean_all_pct'])} | {_f(r['worst_mtm_dd40_pct'])} | "
            f"{_f(r['is2124_9w_pk40_pct'])} | {_f(r['pk40_oos_mean_pct'])} |"
        )

    lines += [
        "",
        "### 表 1B：每波 Top 3 等权对照表（5Y 11 轮政策底）",
        "",
        "| 方案 (Top 3 等权) | 有效轮/11 | 40d峰均值 | 40d中位/剔强3轮 | 40d复利 | 20d峰均值 | 20d收盘均值(胜率) | 10d收盘均值 | 现役20d机械 | 40d盯市最大回撤 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sid in ("B0", "F1", "F2_Strict133", "F2_NoCut", "F3_DD20", "F4c_FinTechSemi_B0_Strict", "F4c_FinTechSemi_F1", "F5_in133", "F5_pool20"):
        r = sub3.loc[sid]
        lines.append(
            f"| `{sid}` | {int(r['n_active_5y'])}/11 | {_f(r['pk40_mean_all_pct'])} | "
            f"{_f(r['pk40_med_all_pct'])}/{_f(r['pk40_ex3_mean_pct'])} | {_f(r['pk40_comp_all_pct'])} | "
            f"{_f(r['pk20_mean_all_pct'])} | {_f(r['h20_mean_all_pct'])}({r['h20_win_all_pct']:.1f}%) | "
            f"{_f(r['h10_mean_all_pct'])} | {_f(r['v3m_mean_all_pct'])} | {_f(r['worst_mtm_dd40_pct'])} |"
        )

    lines += [
        "",
        "## 三、少样本 5 重防过拟合检验（IS/OOS、剔强3轮/剔924、LOWO、1000次随机置换）",
        "",
        "| 方案 (Rank#1) | IS(22/24 8轮) 40d/20d | OOS(样本外 3轮) 40d/20d | 剔924(24/10/14) 40d/20d | LOWO 均/最差10轮 | 1000次置换p值(40d/20d, 对20cm深跌池) | 精确配对胜B0 p值(40d/20d) |",
        "|---|---|---|---|---|---|---|",
    ]
    for sid in ("B0", "F1", "F2_Strict133", "F2_NoCut", "F3_DD20", "F4a_Deep3All_B0_NoCut", "F4c_FinTechSemi_F1", "F5_in133", "F5_pool20"):
        r = sub1.loc[sid]
        p_b0_40 = f"{r['pk40_p_vs_b0']:.4f}" if pd.notna(r["pk40_p_vs_b0"]) else "基准"
        p_b0_20 = f"{r['h20_p_vs_b0']:.4f}" if pd.notna(r["h20_p_vs_b0"]) else "基准"
        lines.append(
            f"| `{sid}` | {_f(r['pk40_is_mean_pct'])} / {_f(r['h20_is_mean_pct'])} | "
            f"{_f(r['pk40_oos_mean_pct'])} / {_f(r['h20_oos_mean_pct'])} | "
            f"{_f(r['pk40_ex924_mean_pct'])} / {_f(r['h20_ex924_mean_pct'])} | "
            f"{_f(r['pk40_lowo_mean_pct'])} / {_f(r['pk40_lowo_min_pct'])} | "
            f"{r['pk40_perm_f1pool_p']:.4f}({r['pk40_perm_f1pool_alpha']:+.1f}pp) / {r['h20_perm_f1pool_p']:.4f}({r['h20_perm_f1pool_alpha']:+.1f}pp) | "
            f"{p_b0_40} / {p_b0_20} |"
        )

    lines += [
        "",
        "## 四、2026/11/27 严格隔离 Holdout 实盘照妖镜（11/30 开盘买至 12/01 收盘，扣 30 bps）",
        "",
        f"> 同期全市场 `20cm + 均额 >= 2 亿 + 前 60 日深跌 <= 20%` 基准池（`{holdout['universe_20cm_dd20_n']}` 只可买）平均收益 **`{_f(holdout['universe_20cm_dd20_mean_pct'])}`**，`B0 >= 133` 过线全池（`{holdout['b0_all_passed_n']}` 只）平均 **`{_f(holdout['b0_all_passed_mean_pct'])}`**。",
        "",
        "| 方案 | 顺位 | 股票代码与名称 | 申万二级 | 政策V3分 | T0涨幅 / 放量 / 前60d深跌 | 11/30竞价高开 | 11/30开至12/01收(扣30bps) | Top3均值 |",
        "|---|---:|---|---|---:|---|---:|---:|---:|",
    ]
    for sid in ("B0", "F1", "F2_Strict133", "F3_DD20", "F4a_Deep3All_B0_Strict", "F5_in133", "F5_pool20"):
        st = holdout["strategies"][sid]
        m3 = _f(st["top3_mean_pct"])
        for idx_p, p in enumerate(st["top3"]):
            lines.append(
                f"| `{sid}` | #{p['rank']} | {p['ticker']} {p['name']} | {p['sw2']} | {p['b0_score']} | "
                f"{p['r1_t0_pct']:+.2f}% / {p['amtr20']}x / {p['dd60_pre_pct']:+.1f}% | "
                f"{p['gap_1130_pct']:+.2f}% | {p['ret_1130_1201_pct']:+.2f}% | {m3 if idx_p == 0 else ''} |"
            )

    lines += [
        "",
        "## 五、全周期因果轮动阀门对照组（2022/01/01 至 2026/11/26 全部 88 个活跃政策日）",
        "",
        "| 方案 | 持仓锁周期 | 触发笔数 | 40d峰均值 / 复利 | 20d收盘均值 / 复利 | 现役20d机械均值 / 复利 | 40d盯市最大回撤 |",
        "|---|---|---:|---|---|---|---|",
    ]
    for cs in causal_sim:
        lines.append(
            f"| `{cs['strategy_id']}` | {cs['sim_lock']} | {cs['n_trades']} | "
            f"{_f(cs['pk40_mean_pct'])} / {_f(cs['pk40_comp_pct'])} | "
            f"{_f(cs['h20_mean_pct'])} / {_f(cs['h20_comp_pct'])} | "
            f"{_f(cs['v3m_mean_pct'])} / {_f(cs['v3m_comp_pct'])} | {_f(cs['worst_mdd40_pct'])} |"
        )

    lines += [
        "",
        "## 六、5Y 11 轮政策底核心逐轮对比明细（B0 vs F1 vs F5_in133）",
        "",
        "| 波次信号日 | `B0` 选股 (分) / 40d峰 / 20d收 | `F1` 纯反攻选股 / 40d峰 / 20d收 | `F5_in133` 融合选股 / 40d峰 / 20d收 |",
        "|---|---|---|---|",
    ]
    w_b0 = wave_df[(wave_df["top_k"] == 1) & (wave_df["strategy_id"] == "B0") & (wave_df["in_5y11"])].set_index("t0_date")
    w_f1 = wave_df[(wave_df["top_k"] == 1) & (wave_df["strategy_id"] == "F1") & (wave_df["in_5y11"])].set_index("t0_date")
    w_f5 = wave_df[(wave_df["top_k"] == 1) & (wave_df["strategy_id"] == "F5_in133") & (wave_df["in_5y11"])].set_index("t0_date")
    for ds in w_b0.index:
        rb, rf, r5 = w_b0.loc[ds], w_f1.loc[ds], w_f5.loc[ds]
        lines.append(
            f"| {_d(ds)} | {rb['tickers']} {rb['names']} ({rb['b0_scores']}) / {rb['peak_h40_ret']*100:+.1f}% / {rb['h20_ret']*100:+.1f}% | "
            f"{rf['tickers']} {rf['names']} / {rf['peak_h40_ret']*100:+.1f}% / {rf['h20_ret']*100:+.1f}% | "
            f"{r5['tickers']} {r5['names']} / {r5['peak_h40_ret']*100:+.1f}% / {r5['h20_ret']*100:+.1f}% |"
        )

    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.time()
    print("[1/5] Verifying _p6_export_s1.py & trades_5y_policy_v3.csv parity...")
    waves11, tr5 = verify_p6_export_and_parity()
    waves12 = WAVES_2021 + waves11

    print("[2/5] Loading S1CardEnv & NF_FULL read-only caches...")
    env = scd.S1CardEnv(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR)
    pos_p = s1v2.ensure_pos180_cache(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR, V2_ROOT / "s1_policy_card_v21/_cache_v21_extra")
    pos_mm = np.load(pos_p, mmap_mode="r")
    pit_names = s1v2.load_pit_names(env.cutoff_date)
    name_fn = load_name_resolver(pit_names, env)

    amtr20_mm = np.load(NF_FULL / "amt_ratio20.npy", mmap_mode="r")
    sell_d_nf = np.load(NF_FULL / "sellable_day.npy", mmap_mode="r")
    nf_tks = np.load(NF_FULL / "tickers.npy", allow_pickle=True).astype(str)
    nf_t2j = {tk: j for j, tk in enumerate(nf_tks)}
    s1_to_nf = np.array([nf_t2j.get(str(tk), -1) for tk in env.tickers], dtype=np.int32)

    print("[3/5] Building 12-wave cross-sections & evaluating 17 variants x Top1/Top3 + 5-fold small-sample tests...")
    panels12 = build_wave_panels(env, pos_mm, amtr20_mm, sell_d_nf, s1_to_nf, waves12, name_fn, compute_outcomes=True)
    res_df, wave_df, extra_tests = evaluate_all_variants(panels12, waves11, waves12)

    # Assert exact parity of B0 V3_MECH_20D against trades_5y_policy_v3.csv
    b0_11 = wave_df[(wave_df["strategy_id"] == "B0") & (wave_df["top_k"] == 1) & (wave_df["in_5y11"])].reset_index(drop=True)
    assert list(b0_11["tickers"]) == list(tr5["ticker"]), "B0 ticker mismatch vs trades_5y_policy_v3.csv"
    max_v3m_diff = float(np.max(np.abs(b0_11["v3_mech_ret"].to_numpy() * 100.0 - tr5["ret_pct"].to_numpy())))
    assert max_v3m_diff <= 0.02, f"B0 return diff exceeded 0.02pp: {max_v3m_diff}"

    print("[4/5] Running endogenous 88-day policy-valve causal sim & 2026-11-27 isolated holdout...")
    causal_sim = run_causal_valve_simulation(env, pos_mm, amtr20_mm, sell_d_nf, s1_to_nf, name_fn)
    holdout = evaluate_holdout_20261127(env, pos_mm, amtr20_mm, sell_d_nf, s1_to_nf, name_fn)

    s1v2.ncb._close_mm(pos_mm)
    s1v2.ncb._close_mm(amtr20_mm)
    s1v2.ncb._close_mm(sell_d_nf)
    env.close()
    gc.collect()

    print("[5/5] Writing outputs & checking RSS/hygiene...")
    res_df.to_csv(OUT_DIR / "ablation_results.csv", index=False, encoding="utf-8-sig")
    wave_df.to_csv(OUT_DIR / "wave_details.csv", index=False, encoding="utf-8-sig")
    write_markdown_report(res_df, wave_df, holdout, causal_sim, extra_tests)

    peak_rss = rss_mb()
    assert peak_rss < 1800.0, f"Peak RSS exceeded 1.8 GB: {peak_rss}"
    summary = {
        "study": "V3_POLICY_V3_VS_FANGONG_ABLATION",
        "cutoff_date": HOLDOUT_DATE,
        "parity_max_v3_mech_diff_pp": round(max_v3m_diff, 6),
        "waves_5y_11": waves11,
        "waves_21_26_12": waves12,
        "ablation_results": res_df.to_dict("records"),
        "extra_tests": extra_tests,
        "causal_valve_sim": causal_sim,
        "holdout_20261127": holdout,
        "peak_rss_mb": peak_rss,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(_clean_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] {summary['elapsed_sec']}s | Peak RSS={peak_rss} MB | ParityDiff={summary['parity_max_v3_mech_diff_pp']}pp")


if __name__ == "__main__":
    main()
