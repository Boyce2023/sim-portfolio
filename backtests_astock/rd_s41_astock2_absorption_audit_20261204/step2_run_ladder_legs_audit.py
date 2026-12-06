#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_run_ladder_legs_audit.py — Independent 5Y/DEV2025/OOS2026 audit of M1..M4 on 1to2, 2to3, 3to4, 4to5, high."""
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
W2_DIR = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204"
P3_V22_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
V25_RED_DIR = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203"
V25_SORT_DIR = SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
ATLAS_DIR = SIM / "backtests_astock/rd_zsxq_deep_wave1_strategy_atlas_20261204"

for _p in (OUT_DIR, YF_DIR, W2_DIR, P3_V22_DIR, V25_RED_DIR, V25_SORT_DIR, TEN_DIR, DEEP_DIR, ATLAS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _audit_m_features as amf  # noqa: E402
import _w2_data_lib as w2  # noqa: E402
import _v22_engine as v22  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402


LADDER_STRATS = [
    ("1to2", "s_1to2", "base"),
    ("2to3", "s_2to3", "m2_pair_cold45_d15"),
    ("3to4", "s_3to4", "m4_4way_bl15"),
    ("4to5", "s_4to5", "ep45"),
    ("high", "s_high", "m1_causal_cold_drop40_t0"),
]


def _build_5y_cal_and_bench(ra_full: dict[str, Any], P: dict[str, Any]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build unified 2021-11-16..2026-12-03 calendar & CSI300/CSI1000 daily returns."""
    cal_pre = [str(d)[:10] for d in ra_full["cal_5y"] if "2021-11-16" <= str(d)[:10] <= "2026-11-11"]
    cal_tf = [str(d)[:10] for d in P["tf_data_full"]["cal_w"] if str(d)[:10] >= "2026-11-12" and str(d)[:10] <= "2026-12-03"]
    cal = cal_pre + cal_tf
    T = len(cal)

    off = ra_full["cal_5y"].index("2021-11-16")
    n_pre = len(cal_pre)
    c300 = np.zeros(T, dtype=np.float64)
    c1k = np.zeros(T, dtype=np.float64)
    c300[:n_pre] = ra_full["c300_ret"][off : off + n_pre]
    c1k[:n_pre] = ra_full["c1k_ret"][off : off + n_pre]

    idx_raw = json.loads((SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json").read_text(encoding="utf-8"))
    c3_map = {k: float(v) for k, v in idx_raw.get("sh000300", {}).items()}
    c1_map = {k: float(v) for k, v in json.loads((SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204/_cache/csi1000_daily.json").read_text(encoding="utf-8")).items()}
    for i in range(n_pre, T):
        p_dt, c_dt = cal[i - 1], cal[i]
        if p_dt in c3_map and c_dt in c3_map and c3_map[p_dt] > 0:
            c300[i] = c3_map[c_dt] / c3_map[p_dt] - 1.0
        if p_dt in c1_map and c_dt in c1_map and c1_map[p_dt] > 0:
            c1k[i] = c1_map[c_dt] / c1_map[p_dt] - 1.0
    return cal, c300, c1k


def _extract_passing_pool_with_tf(
    strat: str,
    vkey: str,
    ra_full: dict[str, Any],
    tf_030: dict[str, list[dict[str, Any]]],
    tf_080: dict[str, list[dict[str, Any]]],
    cal: list[str],
) -> pd.DataFrame:
    """
    Extract ALL passing candidates (supporting full candidate refill!) up to 2026-12-03,
    preserving exact score, threshold, priority sorting, 030/080 net_ret & MTM pairs.
    """
    d2i_cal = {d: i for i, d in enumerate(cal)}
    c_v22 = ra_full["c_v22"]

    if strat == "4to5":
        b30 = ra_full["vp_v232"]["pools_by_fee"]["030"]["ep45"].copy()
        b80 = ra_full["vp_v232"]["pools_by_fee"]["080"]["ep45"].copy()
        b30 = b30[b30["buy_date"] <= "2026-11-11"].copy()
        b80_map = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): float(r.net_ret) for r in b80.itertuples(index=False)}
        rows = []
        for r in b30.itertuples(index=False):
            bd, c6 = str(r.buy_date)[:10], str(r.code6).zfill(6)
            pairs = json.loads(r.mtm_pairs_json) if isinstance(r.mtm_pairs_json, str) else r.mtm_pairs_json
            r30 = float(r.net_ret)
            r80 = b80_map.get((bd, c6), (1.0 + r30) / 0.997 * 0.992 - 1.0)
            rows.append({
                "dt": bd, "exit_dt": str(r.exit_date)[:10], "buy_hhmm": int(r.buy_hhmm), "exit_hhmm": int(r.exit_hhmm),
                "c6": c6, "name": str(r.name), "score": float(r.score), "thr_eff": 114.0,
                "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": pairs,
                "sort_key_extra": (0.0,), "exit_at_open": False, "is_cb_loss": False,
            })
    else:
        df = c_v22["pools_ext"][strat].copy()
        df["net_ret"] = df["net_ret_030"]
        if vkey == "base":
            sc_vec = df["orig_score"].to_numpy(float)
            mask = np.ones(len(df), dtype=bool)
        else:
            vc = c_v22["other5_variants"][strat][vkey]
            sc_vec = np.asarray(vc["score"], dtype=float)
            mask = np.asarray(vc["mask"], dtype=bool) if vc["mask"] is not None else None
        pass_df, _ = v22.eng.cm.sim_strategy(strat, df, sc_vec, mask=mask, wf_only=False)
        pass_df = pass_df[pass_df["buy_date"].astype(str).str[:10] <= "2026-11-11"].copy()
        if "_sc_adj" in pass_df.columns:
            pass_df["sc_adj_clean"] = pass_df["_sc_adj"]
        else:
            pass_df["sc_adj_clean"] = pass_df["orig_score"]
        if "_sv" in pass_df.columns:
            pass_df["sv_clean"] = pass_df["_sv"]
        else:
            pass_df["sv_clean"] = pass_df["sc_adj_clean"]
        # Keep exact MTM pairs for 030 & 080 conversion
        cal_5y = [str(x)[:10] for x in c_v22["cal_5y"]]
        rows = []
        for r in pass_df.itertuples(index=False):
            bd = str(r.buy_date)[:10]
            c6 = str(r.code).zfill(6)
            sc_v = float(r.sc_adj_clean)
            if strat == "1to2":
                sv_v = float(r.sv_clean)
                thr_e = float(getattr(r, "thr_vec", 304.8))
                sk_ex = (float(sv_v - sc_v), 0.0)  # preserves T1/T2/DOM/MON offset
            elif strat == "2to3":
                thr_e = 90.0
                sk_ex = (-float(getattr(r, "open_pct", 0.0) or 0.0), -float(getattr(r, "plate_sz", 0.0) or 0.0))
            elif strat == "3to4":
                thr_e = 90.0
                pt = float(getattr(r, "prio_tie", 0.0) or 0.0)
                sk_ex = (-int(r.buy_hhmm), float(pt))
            else:  # high
                thr_e = 88.0
                sk_ex = (0.0,)
            segs30 = getattr(r, "mtm_5y_030", [])
            pairs30 = [[cal_5y[int(ti)], float(m)] for ti, m in segs30 if 0 <= int(ti) < len(cal_5y)]
            r30 = float(r.net_ret_030)
            r80 = float(r.net_ret_080)
            rows.append({
                "dt": bd, "exit_dt": str(r.exit_date)[:10], "buy_hhmm": int(r.buy_hhmm),
                "exit_hhmm": int(getattr(r, "exit_hhmm", 1500)),
                "c6": c6, "name": str(getattr(r, "name", c6)), "score": sc_v, "thr_eff": thr_e,
                "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": pairs30,
                "sort_key_extra": sk_ex,
                "exit_at_open": bool(getattr(r, "exit_at_open", getattr(r, "eo", False))),
                "b_open_h": bool(getattr(r, "b_open_h", False)),
                "is_cb_loss": bool(getattr(r, "v51_cb_loss", r30 < -0.02)),
            })

    # Append True-Future records (>= 2026-11-12)
    tf80_map = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get(strat, [])}
    for r in tf_030.get(strat, []):
        bd = str(r["buy_date"])[:10]
        if bd < "2026-11-12" or bd > "2026-12-03":
            continue
        if bool(r.get("is_untrig", False)):
            continue
        c6 = str(r["code6"]).zfill(6)
        pairs30 = json.loads(r["mtm_pairs_json"]) if isinstance(r["mtm_pairs_json"], str) else r["mtm_pairs_json"]
        r30 = float(r["net_ret"])
        r80 = tf80_map.get((bd, c6), (1.0 + r30) / 0.997 * 0.992 - 1.0)
        thr_e = {"1to2": 304.8, "2to3": 90.0, "3to4": 90.0, "4to5": 114.0, "high": 88.0}[strat]
        rows.append({
            "dt": bd, "exit_dt": str(r["exit_date"])[:10], "buy_hhmm": int(r["buy_hhmm"]),
            "exit_hhmm": int(r["exit_hhmm"]), "c6": c6, "name": str(r.get("name", c6)),
            "score": float(r["score"]), "thr_eff": thr_e,
            "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": pairs30,
            "sort_key_extra": (0.0, 0.0), "exit_at_open": False, "b_open_h": False, "is_cb_loss": r30 < -0.02,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["dt", "score", "c6"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True)


LADDER_VARIANTS = [
    "BASE",
    "M1_Soft5", "M1_Soft10", "M1_Hard",
    "M2_CrowdPen35", "M2_CrowdHard", "M2_ActPM3", "M2_ActPM5", "M2_Combo",
    "M3_B1_Soft4", "M3_B1_Hard", "M3_B2_Soft6", "M3_B2_Hard",
    "M3_TM_BadSoft6", "M3_TM_BadHard", "M3_TM_3CharHard", "M3_TM_GoodBoost3",
]

EPOCHS_5Y = [
    ("hist_2124", "2021-11-16", "2024-12-31"),
    ("dev_2025", "2025-01-01", "2025-12-31"),
    ("oos_2026", "2026-01-01", "2026-12-03"),
    ("full_5y", "2021-11-16", "2026-12-03"),
]


def _apply_ladder_variant(df: pd.DataFrame, strat: str, var_name: str, pert_mult: np.ndarray | None = None) -> tuple[pd.DataFrame, int]:
    """Apply ONE mechanism independently on ONE ladder/high strategy."""
    pm = pert_mult if pert_mult is not None else np.ones(6, dtype=np.float64)
    s = df["score"].to_numpy(float).copy()
    mask = np.ones(len(df), dtype=bool)
    trig = 0
    # Scale soft penalty/boost cleanly for 1to2 (score ~320, std ~25) vs others (score ~95, std ~6)
    sc_scale = 3.0 if strat == "1to2" else 1.0

    if var_name == "BASE":
        pass
    elif var_name == "M1_Soft5":
        trig = int((df["w2c_cont"] > 0).sum())
        s = s - 5.0 * pm[0] * sc_scale * df["w2c_cont"].to_numpy(float)
    elif var_name == "M1_Soft10":
        trig = int((df["w2c_cont"] > 0).sum())
        s = s - 10.0 * pm[0] * sc_scale * df["w2c_cont"].to_numpy(float)
    elif var_name == "M1_Hard":
        mask = ~df["w2c_hard"].to_numpy(bool)
        trig = int((~mask).sum())
    elif var_name == "M2_CrowdPen35":
        pen = np.clip((df["full_fc"].to_numpy(float) - 350.0 * pm[1]) / 200.0, 0.0, 1.0) * (df["pm1_nh"].to_numpy(float) == 0)
        trig = int((pen > 0).sum())
        s = s - 3.5 * pm[2] * sc_scale * pen
    elif var_name == "M2_CrowdHard":
        mask = ~((df["full_fc"].to_numpy(float) > 350.0 * pm[1]) & (df["pm1_nh"].to_numpy(float) == 0))
        trig = int((~mask).sum())
    elif var_name == "M2_ActPM3":
        act = df["act_sizable"].to_numpy(float)
        trig = int((act > 0).sum())
        s = s + 3.0 * pm[3] * sc_scale * act
    elif var_name == "M2_ActPM5":
        act = df["act_sizable"].to_numpy(float)
        trig = int((act > 0).sum())
        s = s + 5.0 * pm[3] * sc_scale * act
    elif var_name == "M2_Combo":
        pen = np.clip((df["full_fc"].to_numpy(float) - 350.0 * pm[1]) / 200.0, 0.0, 1.0) * (df["pm1_nh"].to_numpy(float) == 0)
        act = df["act_sizable"].to_numpy(float)
        trig = int(((pen > 0) | (act > 0)).sum())
        s = s - 3.5 * pm[2] * sc_scale * pen + 3.0 * pm[3] * sc_scale * act
    elif var_name == "M3_B1_Soft4":
        b1 = df["b1_250"].to_numpy(float)
        trig = int((b1 >= 1).sum())
        s = s - np.minimum(8.0, 4.0 * pm[4] * b1) * sc_scale
    elif var_name == "M3_B1_Hard":
        mask = df["b1_250"].to_numpy(float) == 0
        trig = int((~mask).sum())
    elif var_name == "M3_B2_Soft6":
        b2 = df["b2_clean"].to_numpy(bool)
        trig = int(b2.sum())
        s = s - 6.0 * pm[5] * sc_scale * b2.astype(float)
    elif var_name == "M3_B2_Hard":
        mask = ~df["b2_clean"].to_numpy(bool)
        trig = int((~mask).sum())
    elif var_name == "M3_TM_BadSoft6":
        tb = df["tm_bad_or_b2"].to_numpy(bool)
        trig = int(tb.sum())
        s = s - 6.0 * pm[5] * sc_scale * tb.astype(float)
    elif var_name == "M3_TM_BadHard":
        mask = ~df["tm_bad_or_b2"].to_numpy(bool)
        trig = int((~mask).sum())
    elif var_name == "M3_TM_3CharHard":
        mask = ~df["tm_3char_cold"].to_numpy(bool)
        trig = int((~mask).sum())
    elif var_name == "M3_TM_GoodBoost3":
        tg = df["tm_good"].to_numpy(bool)
        trig = int(tg.sum())
        s = s + 3.0 * pm[3] * sc_scale * tg.astype(float)
    else:
        raise ValueError(var_name)

    # Note: for soft adjustments on already-passing candidates, keep threshold check when score drops < thr_eff
    # (for 1to2 FB/T2 candidates keep original thr_eff, which is already set row-wise)
    keep = mask & (s >= df["thr_eff"].to_numpy(float))
    sub = df[keep].copy()
    sub["_sc_use"] = s[keep]
    return sub, trig


def _simulate_ladder_single_slot(
    sub: pd.DataFrame,
    strat: str,
    cal: list[str],
    c300: np.ndarray,
    c1k: np.ndarray,
) -> dict[str, Any]:
    """Run exact single-slot causal simulation over 5Y and slice D15 metrics per epoch."""
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    cal_arr = np.array(cal, dtype="<U10")

    # Sort deterministically per strategy
    if sub.empty:
        taken = []
    else:
        rows = sub.to_dict("records")
        if strat == "1to2":
            rows.sort(key=lambda r: (r["dt"], -(r["_sc_use"] + r["sort_key_extra"][0]), r["c6"]))
        elif strat == "2to3":
            rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], r["sort_key_extra"][0], r["sort_key_extra"][1], r["c6"]))
        elif strat == "3to4":
            rows.sort(key=lambda r: (r["dt"], r["buy_hhmm"], -(r["_sc_use"] * 10.0 + (r["sort_key_extra"][1] if len(r["sort_key_extra"]) > 1 else 0.0) * 0.1), r["c6"]))
        else:
            rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], r["c6"]))

        taken = []
        fdt, fhh, fop = "", 0, False
        cl, sk = 0, False
        for r in rows:
            bd = r["dt"]
            bh = int(r["buy_hhmm"])
            if strat == "1to2":
                can = (not fdt) or (bd > fdt) or (bd == fdt and fop)
            elif strat in ("2to3", "3to4"):
                can = (not fdt) or (bd > fdt) or (bd == fdt and bh > fhh)
            elif strat == "high":
                can = (not fdt) or (bd > fdt) or (bd == fdt and fop and (not bool(r.get("b_open_h", False))))
            else:
                can = (not fdt) or (bd > fdt)
            if not can:
                continue
            if strat == "high" and sk:
                fdt, fop = r["exit_dt"], bool(r.get("exit_at_open", False))
                if float(r["net_ret_030"]) > 0.0:
                    sk, cl = False, 0
                continue
            taken.append(r)
            fdt, fhh, fop = r["exit_dt"], int(r["exit_hhmm"]), bool(r.get("exit_at_open", False))
            if strat == "high":
                if bool(r.get("is_cb_loss", False)):
                    cl += 1
                    sk = (cl >= 2)
                elif float(r["net_ret_030"]) > 0.0:
                    cl = 0

    # Daily MTM return vector (30bps & 80bps)
    dr30 = np.zeros(T, dtype=np.float64)
    dr80 = np.zeros(T, dtype=np.float64)
    m30 = np.ones(T, dtype=np.float64)
    m80 = np.ones(T, dtype=np.float64)
    for r in taken:
        pairs = r["mtm_pairs_030"]
        r30 = float(r["net_ret_030"])
        r80 = float(r["net_ret_080"])
        ratio_80_30 = (1.0 + r80) / max(1e-8, 1.0 + r30)
        valid_p = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in pairs if str(ds)[:10] in d2i]
        for k_i, (ti, mv) in enumerate(valid_p):
            m30[ti] *= mv
            m80[ti] *= (mv * ratio_80_30 if k_i == len(valid_p) - 1 else mv)
    dr30 = m30 - 1.0
    dr80 = m80 - 1.0

    tdf = pd.DataFrame(taken) if taken else pd.DataFrame(columns=["dt", "c6", "name", "net_ret_030", "net_ret_080", "_sc_use"])
    out: dict[str, Any] = {"_picked": tdf}

    for ep, lo, hi in EPOCHS_5Y:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        s30, s80 = dr30[m], dr80[m]
        c3, c1 = c300[m], c1k[m]
        nav30 = float(np.prod(1.0 + s30)) if len(s30) else 1.0
        nav80 = float(np.prod(1.0 + s80)) if len(s80) else 1.0
        c3_nav = float(np.prod(1.0 + c3)) if len(c3) else 1.0
        c1_nav = float(np.prod(1.0 + c1)) if len(c1) else 1.0

        cv = np.cumprod(1.0 + s30)
        pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0) if len(cv) else 0.0
        cagr = (nav30 ** (242.0 / max(1, int(m.sum()))) - 1.0) * 100.0 if nav30 > 0 else -100.0
        calmar = round(cagr / max(mdd, 1e-4), 2)

        sub_t = tdf[(tdf["dt"] >= lo) & (tdf["dt"] <= hi)] if not tdf.empty else tdf
        r30_v = sub_t["net_ret_030"].to_numpy(float) if not sub_t.empty else np.array([])
        r80_v = sub_t["net_ret_080"].to_numpy(float) if not sub_t.empty else np.array([])
        sr30 = np.sort(r30_v)
        ex3 = float(np.mean(sr30[:-3]) * 100.0) if len(sr30) > 3 else (float(np.mean(sr30) * 100.0) if len(sr30) else 0.0)

        sub_c = sub[(sub["dt"] >= lo) & (sub["dt"] <= hi)] if not sub.empty else sub
        if not sub_c.empty:
            ew_dm = sub_c.groupby("dt")["net_ret_030"].mean().to_numpy(float)
            sr_ew = np.sort(ew_dm)
            ew_ex3 = float(np.mean(sr_ew[:-3]) * 100.0) if len(sr_ew) > 3 else float(np.mean(sr_ew) * 100.0)
            ew_mean = round(float(np.mean(ew_dm) * 100.0), 3)
            ew_wr = round(float(np.mean(ew_dm > 0) * 100.0), 2)
            ew_days = int(len(ew_dm))
        else:
            ew_ex3 = ew_mean = ew_wr = 0.0
            ew_days = 0

        out[ep] = {
            "n": int(len(r30_v)),
            "wr_pct": round(float(np.mean(r30_v > 0) * 100.0), 2) if len(r30_v) else 0.0,
            "avg_30bps_pct": round(float(np.mean(r30_v) * 100.0), 3) if len(r30_v) else 0.0,
            "avg_80bps_pct": round(float(np.mean(r80_v) * 100.0), 3) if len(r80_v) else 0.0,
            "ex3_pct": round(ex3, 3),
            "nav": round(nav30, 4), "nav_80bps": round(nav80, 4),
            "mdd_pct": round(mdd, 2), "calmar": calmar,
            "csi300_excess_pp": round((nav30 - c3_nav) * 100.0, 2),
            "csi1000_excess_pp": round((nav30 - c1_nav) * 100.0, 2),
            "daily_ew_mean_pct": ew_mean, "daily_ew_ex3_pct": round(ew_ex3, 3),
            "daily_ew_wr_pct": ew_wr, "daily_ew_days": ew_days,
        }
    return out


def _refill_diff(b_pk: pd.DataFrame, v_pk: pd.DataFrame, lo: str, hi: str) -> str:
    bs = b_pk[(b_pk["dt"] >= lo) & (b_pk["dt"] <= hi)] if not b_pk.empty else b_pk
    vs = v_pk[(v_pk["dt"] >= lo) & (v_pk["dt"] <= hi)] if not v_pk.empty else v_pk
    bk = set(zip(bs["dt"], bs["c6"])) if not bs.empty else set()
    vk = set(zip(vs["dt"], vs["c6"])) if not vs.empty else set()
    return f"-{len(bk - vk)}/+{len(vk - bk)}"


def main() -> None:
    t0 = time.time()
    print("[Step 2] Loading 5Y + TF assets for 1to2, 2to3, 3to4, 4to5, high...", flush=True)
    with open(w2.REBUILD_FULL_PKL, "rb") as f:
        ra_full = pickle.load(f)
    with open(w2.TRIB_PRE_PKL, "rb") as f:
        P = pickle.load(f)
    audit_tf = json.loads(w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf_030 = s4.build_tf_base_records(P["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf_080 = s4.build_tf_base_records(P["tf_data_full"], audit_tf, fee_rt=0.0080)
    cal, c300, c1k = _build_5y_cal_and_bench(ra_full, P)

    all_rows: list[dict[str, Any]] = []
    out_json: dict[str, Any] = {"strategies": {}}

    for strat, sid, vkey in LADDER_STRATS:
        print(f"\n[Step 2.1] Extracting & attaching T-1 PIT features for {strat} ({sid})...", flush=True)
        pool = _extract_passing_pool_with_tf(strat, vkey, ra_full, tf_030, tf_080, cal)
        f1 = amf.attach_t1_price_and_sw2_features(pool[["dt", "c6"]])
        f2 = amf.attach_t1_w4b1_and_name_theme_features(pool[["dt", "c6"]], f1["sig_dt"])
        feat_pool = pd.concat([pool.reset_index(drop=True), f1.reset_index(drop=True), f2.reset_index(drop=True)], axis=1)

        base_sub, _ = _apply_ladder_variant(feat_pool, strat, "BASE")
        base_ev = _simulate_ladder_single_slot(base_sub, strat, cal, c300, c1k)

        strat_vars: dict[str, Any] = {}
        for vn in LADDER_VARIANTS:
            sub, trig = _apply_ladder_variant(feat_pool, strat, vn)
            ev = _simulate_ladder_single_slot(sub, strat, cal, c300, c1k)

            # Check DEV_2025 & OOS_2026 & FULL_5Y strict GO
            b_d, b_o, b_f = base_ev["dev_2025"], base_ev["oos_2026"], base_ev["full_5y"]
            v_d, v_o, v_f = ev["dev_2025"], ev["oos_2026"], ev["full_5y"]
            changed = (v_d["nav"] != b_d["nav"]) or (v_o["nav"] != b_o["nav"]) or (v_f["nav"] != b_f["nav"])
            dev_ok = (v_d["nav"] >= b_d["nav"] * 1.001) and (v_d["ex3_pct"] >= b_d["ex3_pct"] - 0.05)
            oos_ok = (v_o["nav"] >= b_o["nav"] * 1.001) and (v_o["ex3_pct"] >= b_o["ex3_pct"] - 0.05)
            hist_ok = ev["hist_2124"]["nav"] >= base_ev["hist_2124"]["nav"] * 0.90
            is_pass = changed and dev_ok and oos_ok and hist_ok
            verdict = "BASE" if vn == "BASE" else ("GO" if is_pass else "NO-GO")

            pert_res = None
            if is_pass:
                rng = np.random.default_rng(20261204)
                beat_oos, beat_5y, oos_navs = 0, 0, []
                for _ in range(50):
                    pm = rng.uniform(0.90, 1.10, size=6)
                    sp_df, _ = _apply_ladder_variant(feat_pool, strat, vn, pert_mult=pm)
                    ep_ev = _simulate_ladder_single_slot(sp_df, strat, cal, c300, c1k)
                    n_o = ep_ev["oos_2026"]["nav"]
                    n_f = ep_ev["full_5y"]["nav"]
                    oos_navs.append(n_o)
                    if n_o >= b_o["nav"]: beat_oos += 1
                    if n_f >= b_f["nav"]: beat_5y += 1
                pert_res = {
                    "beat_base_oos": f"{beat_oos}/50 ({beat_oos*2}%)",
                    "beat_base_5y": f"{beat_5y}/50 ({beat_5y*2}%)",
                    "oos_nav_med": round(float(np.median(oos_navs)), 4),
                    "oos_nav_p10": round(float(np.percentile(oos_navs, 10)), 4),
                }

            d_diff = _refill_diff(base_ev["_picked"], ev["_picked"], "2025-01-01", "2025-12-31")
            o_diff = _refill_diff(base_ev["_picked"], ev["_picked"], "2026-01-01", "2026-12-03")
            f_diff = _refill_diff(base_ev["_picked"], ev["_picked"], "2021-11-16", "2026-12-03")
            rec = {
                "strat": strat, "sid": sid, "variant": vn, "verdict": verdict, "trig_raw": trig,
                "dev_diff": d_diff, "oos_diff": o_diff, "full_diff": f_diff,
                "hist_2124": ev["hist_2124"], "dev_2025": v_d, "oos_2026": v_o, "full_5y": v_f,
                "pert_50x": pert_res,
            }
            strat_vars[vn] = rec
            all_rows.append({
                "strat": strat, "sid": sid, "variant": vn, "verdict": verdict, "trig_raw": trig,
                "hist_n": ev["hist_2124"]["n"], "hist_nav": ev["hist_2124"]["nav"],
                "dev_n": v_d["n"], "dev_wr": v_d["wr_pct"], "dev_30": v_d["avg_30bps_pct"], "dev_ex3": v_d["ex3_pct"], "dev_nav": v_d["nav"], "dev_diff": d_diff,
                "oos_n": v_o["n"], "oos_wr": v_o["wr_pct"], "oos_30": v_o["avg_30bps_pct"], "oos_80": v_o["avg_80bps_pct"], "oos_ex3": v_o["ex3_pct"], "oos_nav": v_o["nav"], "oos_mdd": v_o["mdd_pct"], "oos_cal": v_o["calmar"], "oos_diff": o_diff,
                "full_n": v_f["n"], "full_wr": v_f["wr_pct"], "full_30": v_f["avg_30bps_pct"], "full_ex3": v_f["ex3_pct"], "full_nav": v_f["nav"], "full_mdd": v_f["mdd_pct"], "full_cal": v_f["calmar"], "full_diff": f_diff,
                "pert_oos": pert_res["beat_base_oos"] if pert_res else "",
            })
            print(
                f"  {vn:18s} [{verdict:5s}] trig={trig:3d}"
                f" | 5Y: n={v_f['n']:3d} nav={v_f['nav']:6.2f}x"
                f" | DEV: n={v_d['n']:2d} nav={v_d['nav']:5.2f}x ex3={v_d['ex3_pct']:5.2f}% ({d_diff})"
                f" | OOS: n={v_o['n']:2d} wr={v_o['wr_pct']:5.1f}% nav={v_o['nav']:5.2f}x ex3={v_o['ex3_pct']:5.2f}% ({o_diff})",
                flush=True,
            )
        out_json["strategies"][sid] = strat_vars

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "ladder_legs_audit.csv", index=False)
    (OUT_DIR / "ladder_legs_audit.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Step 2 DONE in {time.time()-t0:.1f}s] Saved ladder_legs_audit.csv & ladder_legs_audit.json", flush=True)


if __name__ == "__main__":
    main()
