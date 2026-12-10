#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2c_lib.py — Shared Wave 2C strict-PIT helpers, dual-baseline S4.3 evaluator & shigh/5ban simulator."""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge"
CACHE_DIR = OUT_DIR / "_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

W1C_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine"
W1B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave1b_kol_regime_structure"
HD_DIR = SIM / "backtests_astock/rd_high_dragon_playbooks_20261209"
ABN_DIR = SIM / "backtests_astock/rd_abnormal_timeline_all11_20261209"
ICE_DIR = SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
S42_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"

for _p in (SIM / "scripts", W1C_DIR, HD_DIR, ABN_DIR, ICE_DIR, C_DIR, YF_DIR, S42_DIR, OUT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _hd_common as hdc  # noqa: E402
import _ice_lib as il  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402

W1_RULES = ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"]


def load_s43_base_bundle() -> dict[str, Any]:
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    enr = pickle.load(open(W1C_DIR / "_cache/s41_enriched_with_abn.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    def _prep(df_in: pd.DataFrame) -> pd.DataFrame:
        d = s5.apply_live_c2(s5.attach_live_helper_daybyday(df_in, prev_m), 8.0)
        mcols = [
            "sid", "buy_date", "code6", "space_10d100_t1", "space_30d200_t1",
            "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "zdjk_json_same_dt",
        ]
        src = df_in[mcols].drop_duplicates(["sid", "buy_date", "code6"])
        d = d.drop(columns=[c for c in mcols[3:] if c in d.columns]).merge(src, on=["sid", "buy_date", "code6"], how="left")
        im = d[["sig_date"]].merge(dm[["date", "mkt_ice_3d_max"]], left_on="sig_date", right_on="date", how="left")
        d["mkt_ice_3d_max"] = im["mkt_ice_3d_max"].fillna(0).to_numpy(int)
        return d

    d30_9, d80_9 = _prep(enr["df30_9"]), _prep(enr["df80_9"])
    d5_sz = enr["df_5b"][enr["df_5b"]["actionable_sz_avoid_sw"]].copy()
    dd20 = enr["df_d20"][enr["df_d20"]["l6b_switch_on"]].copy()
    d30_t0 = pd.concat([
        d30_9,
        h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", False),
        h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False),
    ], ignore_index=True)
    d80_t0 = pd.concat([
        d80_9,
        h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", True),
        h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True),
    ], ignore_index=True)

    # Apply W1 filters cleanly
    m30_9, m80_9 = h7.build_filter_mask(d30_9, W1_RULES, True), h7.build_filter_mask(d80_9, W1_RULES, True)
    m30_t0, m80_t0 = h7.build_filter_mask(d30_t0, W1_RULES, True), h7.build_filter_mask(d80_t0, W1_RULES, True)
    return {
        "assets": assets, "dm": dm, "cal_full": cal_full, "prev_m": prev_m, "enr": enr,
        "live_9": (d30_9, d80_9, dict(s4.S42_PRIO)),
        "live_t0": (d30_t0, d80_t0, {**s4.S42_PRIO, "s_5ban": 0.1, "s_duli_20cm": 0.2}),
        "w1_9": (d30_9[~m30_9].copy(), d80_9[~m80_9].copy(), dict(s4.S42_PRIO)),
        "w1_t0": (d30_t0[~m30_t0].copy(), d80_t0[~m80_t0].copy(), {**s4.S42_PRIO, "s_5ban": 0.1, "s_duli_20cm": 0.2}),
    }


def eval_s43_curve(
    r30: dict, r80: dict, scope: str, tag: str, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact D15 metrics across 2025 / 26a / 26b / 26 / 2Y (80bps primary, 30bps ref)."""
    wins = [
        ("25", "2025-01-02", "2025-12-31"),
        ("26a", "2026-01-01", "2026-09-30"),
        ("26b", "2026-10-15", "2026-12-03"),
        ("26", "2026-01-01", "2026-12-03"),
        ("2Y", "2025-01-02", "2026-12-03"),
    ]
    row: dict[str, Any] = {"scope": scope, "scheme": tag, **(extra or {})}
    for wn, lo, hi in wins:
        m80 = w1c.calc_nav_metrics(r80["dr"], r80["c300"], r80["tdf"], r80["cal"], lo, hi)
        row[f"{wn}_n"] = m80["n"]
        row[f"{wn}_80x"] = m80["nav_x"]
        row[f"{wn}_c300x"] = m80["c300_x"]
        row[f"{wn}_ex300x"] = m80["ex300_x"]
        row[f"{wn}_ex3x"] = m80["ex3_x"]
        row[f"{wn}_mdd"] = m80["mdd%"]
        row[f"{wn}_cal"] = m80["calmar"]
        row[f"{wn}_wr"] = m80["wr%"]
    m30_26 = w1c.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], "2026-01-01", "2026-12-03")
    m30_2y = w1c.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], "2025-01-02", "2026-12-03")
    row["26_30x"] = m30_26["nav_x"]
    row["2Y_30x"] = m30_2y["nav_x"]
    return row


def run_single_slot_5y(
    cands_df: pd.DataFrame,
    cal_5y: list[str],
    hs_map: dict[str, float],
    prio_fn: Any = None,
    use_cb: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run exact single-slot 5Y (2021/2022-2026) simulation with optional CB=2 consecutive losses >2%."""
    d2i = {d: i for i, d in enumerate(cal_5y)}
    T = len(cal_5y)
    c300 = np.zeros(T, dtype=np.float64)
    for i in range(1, T):
        p0, p1 = hs_map.get(cal_5y[i - 1], 0.0), hs_map.get(cal_5y[i], 0.0)
        if p0 > 0 and p1 > 0:
            c300[i] = p1 / p0 - 1.0

    def _sim(fee_col: str, mtm_col: str) -> dict[str, Any]:
        by_dt: dict[str, list[dict[str, Any]]] = {}
        for rec in cands_df.to_dict("records"):
            by_dt.setdefault(str(rec["buy_date"])[:10], []).append(rec)
        taken, waits, cur_ed, cur_eh = [], [], "", 0
        consec_loss, skip_next = 0, False
        for dt in cal_5y:
            cands = by_dt.get(dt, [])
            elig = [r for r in cands if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
            if not elig:
                continue
            elig.sort(key=prio_fn if prio_fn else (lambda r: (-float(r["score"]), int(r["buy_hhmm"]), -float(r.get("tie_amt_bps", 0.0)), str(r["code6"]))))
            ch = elig[0]
            if bool(ch.get("is_untrig", False)):
                waits.append(ch)
                cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
                continue
            nr = float(ch[fee_col])
            if use_cb and skip_next:
                cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
                if nr > 0:
                    skip_next, consec_loss = False, 0
                continue
            segs_raw = ch[mtm_col] if isinstance(ch[mtm_col], list) else json.loads(ch[mtm_col])
            segs = [(d2i[str(ds)[:10]], float(m)) for ds, m in segs_raw if str(ds)[:10] in d2i]
            taken.append({
                "buy_date": dt, "exit_date": str(ch["exit_date"])[:10], "exit_hhmm": int(ch["exit_hhmm"]),
                "code6": str(ch["code6"]).zfill(6), "name": str(ch["name"]), "sid": str(ch.get("sid", "s_high")),
                "net_ret": nr, "mtm_segs": segs,
            })
            cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
            if use_cb:
                if nr < -0.02:
                    consec_loss += 1
                    if consec_loss >= 2:
                        skip_next = True
                elif nr > 0:
                    consec_loss = 0
        dm = np.ones(T, dtype=np.float64)
        for rec in taken:
            for it, m in rec["mtm_segs"]:
                dm[it] *= m
        tdf = pd.DataFrame([{k: v for k, v in r.items() if k != "mtm_segs"} for r in taken])
        return {"cal": np.array(cal_5y, dtype="<U10"), "dr": dm - 1.0, "c300": c300, "tdf": tdf, "waits": waits}

    return _sim("net_ret_030", "mtm_030"), _sim("net_ret_080", "mtm_080")


def eval_5y_periods(r30: dict, r80: dict, label: str, windows: list[tuple[str, str, str]] | None = None) -> list[dict[str, Any]]:
    if windows is None:
        windows = [
            ("IS_22_25", "2022-01-04", "2025-12-31"),
            ("OOS_2026", "2026-01-01", "2026-12-03"),
            ("P1_22_24", "2022-01-04", "2024-12-31"),
            ("P2_2025", "2025-01-01", "2025-12-31"),
            ("P3_26a", "2026-01-01", "2026-09-30"),
            ("P4_26b", "2026-10-15", "2026-12-03"),
            ("ALL_5Y", "2022-01-04", "2026-12-03"),
        ]
    out = []
    for wn, lo, hi in windows:
        m80 = w1c.calc_nav_metrics(r80["dr"], r80["c300"], r80["tdf"], r80["cal"], lo, hi)
        m30 = w1c.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], lo, hi)
        out.append({
            "scheme": label, "window": wn, "n": m80["n"], "wr80%": m80["wr%"], "avg80%": m80["avg%"],
            "nav80_x": m80["nav_x"], "nav30_x": m30["nav_x"], "c300_x": m80["c300_x"],
            "ex300_x": m80["ex300_x"], "ex3_80x": m80["ex3_x"], "mdd80%": m80["mdd%"], "cal80": m80["calmar"],
        })
    return out


def load_5m_lookup() -> dict[tuple[str, str], np.ndarray]:
    """Load combined 5m bars from all_strategies_5m_complete_pit.parquet and sub2_5m_bars_cache.pkl."""
    df5 = pd.read_parquet(SIM / "data/all_strategies_5m_complete_pit.parquet", columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
    df5["c6"] = df5["c6"].astype(str).str.zfill(6)
    df5["date"] = df5["date"].astype(str).str[:10]
    df5.sort_values(["c6", "date", "hhmm_int"], inplace=True)
    lu: dict[tuple[str, str], np.ndarray] = {
        (c6, dt): grp[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
        for (c6, dt), grp in df5.groupby(["c6", "date"], sort=False)
    }
    sub2 = pickle.load(open(SIM / "backtests_astock/sandbox_lab/high_dragon_scorecard_20261113/sub2_5m_bars_cache.pkl", "rb"))
    for k, v in sub2.items():
        c6, dt = str(k[0]).zfill(6), str(k[2])[:10]
        if (c6, dt) not in lu and isinstance(v, pd.DataFrame) and not v.empty:
            sub = v[v["date"] == dt]
            if not sub.empty:
                hh = sub["hhmm"].astype(str).str.replace(":", "").astype(int).to_numpy()
                lu[(c6, dt)] = np.column_stack([hh, sub[["open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)])
    return lu


def sim_shigh_candidate(
    c6: str, bd: str, op2: float, px_b: dict[str, Any], lu_5m: dict[tuple[str, str], np.ndarray],
    cal_set: set[str] | None = None,
) -> dict[str, Any] | None:
    """Exact causal simulation for s_high (morn_cond entry + S_hold_d3 + double_dev_px_93 + dt_defer)."""
    dc = px_b["px_dict"].get(c6)
    if dc is None or bd not in dc["d2i"]:
        return None
    d2p = dc["d2i"][bd]
    n = len(dc["dates"])
    if d2p < 1 or d2p + 1 >= n:
        return None
    b_op = float(dc["open"][d2p])
    pre_adj = float(dc["ac"][d2p - 1]) / float(dc["adjf"][d2p])
    zt_px = float(np.floor(pre_adj * 1.10 * 100.0 + 0.5) / 100.0)
    if op2 >= 0.0:
        if op2 > 0.045 or b_op >= zt_px - 0.011:
            return None
        b_hhmm, b_px = 925, b_op
    else:
        if op2 < -0.065:
            return None
        ipx = round(b_op * 1.015, 2)
        if ipx >= zt_px - 0.011:
            return None
        arr_b = lu_5m.get((c6, bd))
        if arr_b is None or len(arr_b) == 0:
            return None
        hit_b, b_hhmm, b_px = False, 935, b_op
        for row in arr_b:
            if int(row[0]) > 1130:
                break
            if row[2] >= ipx:
                b_hhmm, b_px, hit_b = int(row[0]), float(max(row[1], ipx)), True
                break
        if not hit_b:
            return {"is_untrig": True, "buy_date": bd, "buy_hhmm": 935, "exit_date": bd, "exit_hhmm": 1130,
                    "net_ret_030": 0.0, "net_ret_080": 0.0, "mtm_030": [], "mtm_080": []}
    sh_map, sz_map = px_b["sh_map"], px_b["sz_map"]

    def _run_zt(start_p: int) -> tuple[int, bool]:
        imm = False
        for step in range(1, 8):
            p = start_p + step
            if p >= n:
                break
            pl = hdc.double_dev_px_93(c6, dc, p, sh_map, sz_map)
            if dc["open"][p] >= pl:
                return p, True
            if dc["high"][p] >= pl:
                return p, False
            if not dc["is_zt"][p]:
                if (not imm) and (dc["close"][p] > dc["open"][p]):
                    imm = True
                    continue
                while p < n - 1 and dc["is_yizi_dt"][p]:
                    p += 1
                return p, False
        return min(start_p + 5, n - 1), False

    if dc["is_zt"][d2p]:
        ep, eo = _run_zt(d2p)
    else:
        p = min(d2p + 1, n - 1)
        while p < n - 1 and dc["is_yizi_dt"][p]:
            p += 1
        ep, eo = _run_zt(p) if dc["is_zt"][p] else (p, False)

    sealed_b = bool(dc["is_zt"][d2p])
    chained = (not sealed_b) and (ep > d2p + 1) and any(bool(dc["is_zt"][m]) for m in range(d2p + 1, ep))
    pl = hdc.double_dev_px_93(c6, dc, ep, sh_map, sz_map) if (sealed_b or chained) else 99999.0
    e_dt = str(dc["dates"][ep])
    if eo:
        e_hhmm, e_px = 925, float(dc["open"][ep])
    else:
        hit_dev, e_hhmm, e_px = False, 1500, float(dc["close"][ep])
        arr_e = lu_5m.get((c6, e_dt))
        if pl < 99990.0 and arr_e is not None and len(arr_e) > 0:
            for row in arr_e:
                if row[2] >= pl:
                    e_hhmm, e_px, hit_dev = int(row[0]), float(max(row[1], pl)), True
                    break
        if (not hit_dev) and pl < 99990.0 and float(dc["high"][ep]) >= pl:
            e_hhmm, e_px = 1030, float(pl)
        elif (not hit_dev) and bool(dc["is_dt"][ep]) and ep < n - 1:
            kd = ep + 1
            while kd < n - 1 and bool(dc["is_yizi_dt"][kd]):
                kd += 1
            ep, e_dt, e_hhmm, e_px = kd, str(dc["dates"][kd]), 925, float(dc["open"][kd])

    b_adj = b_px * float(dc["adjf"][d2p])
    e_adj = e_px * float(dc["adjf"][ep])
    out: dict[str, Any] = {"is_untrig": False, "buy_date": bd, "buy_hhmm": int(b_hhmm), "exit_date": e_dt, "exit_hhmm": int(e_hhmm)}
    for tag, fee in [("030", 0.0030), ("080", 0.0080)]:
        nr = (e_adj / b_adj) * (1.0 - fee) - 1.0
        pairs, prev_adj = [], b_adj
        for tk in range(d2p, ep + 1):
            ds = str(dc["dates"][tk])
            if tk < ep:
                ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
                m = ac_t / prev_adj
                prev_adj = ac_t
            else:
                m = (e_adj * (1.0 - fee)) / prev_adj
            if cal_set is None or ds in cal_set:
                pairs.append([ds, float(m)])
        out[f"net_ret_{tag}"] = float(nr)
        out[f"mtm_{tag}"] = pairs
    return out
