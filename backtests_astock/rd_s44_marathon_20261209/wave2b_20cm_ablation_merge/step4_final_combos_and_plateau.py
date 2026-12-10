#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_final_combos_and_plateau.py — Re-centered Part1 verification, combos, chained-luck stripping & plateau."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w2b_lib as w2b  # noqa: E402
import _buwen_scorer as bs  # noqa: E402
import _u31_data_lib as pdl_u  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _hd_common as hdc  # noqa: E402
import _wave1c_lib as wlib  # noqa: E402
import _ice_lib as il  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
from step1_factor_and_exit_ablation import _eval_leg_var, _l1_rescore, SD_L4, THR_L4, SD_L2  # noqa: E402

RE_TRAD = re.compile(r"(?:生态|园林|百货|纺织|农|牧|城建|商贸|食品|实业|水泥|建设|贸易|地产|酒店|旅游|置业|建工|水务|环保|市政|燃气|供热|港务|高速|物流|包装|纸业|化纤|酒|物业)")
RE_BIO = re.compile(r"(?:生物|基因|生命)")


def _double_dev_px_93_dc(c6: str, dc: dict[str, Any], k: int, sh_map: dict[str, float], sz_map: dict[str, float]) -> float:
    if k < 1:
        return 99999.0
    imap = sz_map if str(c6).startswith(("30", "68", "00")) else sh_map
    ir = imap.get(dc["dates"][k - 1])
    adj_k = float(dc["adjf"][k])
    if not ir or adj_k <= 0:
        return 99999.0
    bp = 99999.0
    for win, dev in ((10, 0.93), (30, 1.93)):
        for m in range(1, min(win + 1, k + 1)):
            p = k - m
            bi = imap.get(dc["dates"][p])
            bc = float(dc["ac"][p]) / adj_k
            if bi and bc > 0:
                bp = min(bp, bc * (1.0 + dev + (ir / bi - 1.0)))
    return float(bp)


def attach_true_exits(df: pd.DataFrame, daily_idx: dict[str, Any], sh_map: dict[str, float], sz_map: dict[str, float]) -> pd.DataFrame:
    """Compute true D3 (b0+2) ZT-ride and ZTRide93 (10d93/30d193 cap) strictly PIT at 30bps."""
    out = df.copy()
    r_d3zt, ed_d3zt, r_zt93, ed_zt93 = [], [], [], []
    for dt_s, c6 in zip(out["dt"].astype(str).str[:10], out["c6"].astype(str).str.zfill(6)):
        dc = daily_idx.get(c6)
        if dc is None or dt_s not in dc["d2i"] or dc["d2i"][dt_s] + 1 >= len(dc["dates"]):
            r_d3zt.append(np.nan); ed_d3zt.append(dt_s); r_zt93.append(np.nan); ed_zt93.append(dt_s)
            continue
        b0 = dc["d2i"][dt_s]; n = len(dc["dates"]); b_px = float(dc["ao"][b0])
        # 1) true D3 ZT-ride: if D1 ZT -> ride ZTs like simple2; else hold until D3 (b0+2) close
        if bool(dc["is_zt"][b0]):
            ex1 = sel.sim_20cm_exit(dc, dt_s, mode="simple2", fee=0.0030, entry_type="open")
            r_d3zt.append(float(ex1["net_ret"])); ed_d3zt.append(str(ex1["exit_date"])[:10])
        else:
            k2 = min(b0 + 2, n - 1); kd = k2
            while kd < n - 1 and bool(dc["is_dt_exact"][kd]):
                kd += 1
            s_px = float(dc["ao"][kd]) if (kd > k2 and not bool(dc["is_yizi_dt"][kd])) else float(dc["ac"][kd])
            r_d3zt.append((s_px / b_px) * 0.997 - 1.0 if b_px > 0 else np.nan); ed_d3zt.append(str(dc["dates"][kd])[:10])
        # 2) true ZTRide93: D1 ZT rides <=8d with 10d93/30d193 intraday break, non-ZT exits D2 defer
        if not bool(dc["is_zt"][b0]):
            ex2 = sel.sim_20cm_exit(dc, dt_s, mode="simple2", fee=0.0030, entry_type="open")
            r_zt93.append(float(ex2["net_ret"])); ed_zt93.append(str(ex2["exit_date"])[:10])
        else:
            k, ex_k, ex_px_adj = b0 + 1, min(b0 + 1, n - 1), np.nan
            while k < n - 1 and (k - b0) <= 8:
                pl = _double_dev_px_93_dc(c6, dc, k, sh_map, sz_map)
                ok_p, hk_p = float(dc["open"][k]), float(dc["high"][k])
                dtk = round(float(dc["close"][k - 1]) * 0.80, 2)
                if ok_p >= pl and ok_p > dtk + 0.005:
                    ex_k, ex_px_adj = k, ok_p * float(dc["adjf"][k]); break
                if hk_p >= pl and hk_p > dtk + 0.005:
                    ex_k, ex_px_adj = k, max(ok_p, pl) * float(dc["adjf"][k]); break
                if bool(dc["is_zt"][k]):
                    k += 1; continue
                kd = k
                while kd < n - 1 and bool(dc["is_dt_exact"][kd]):
                    kd += 1
                ex_k = kd
                ex_px_adj = float(dc["ao"][kd]) if (kd > k and not bool(dc["is_yizi_dt"][kd])) else float(dc["ac"][kd])
                break
            else:
                kd = min(n - 1, k)
                while kd < n - 1 and bool(dc["is_dt_exact"][kd]):
                    kd += 1
                ex_k = kd
                ex_px_adj = float(dc["ao"][kd]) if (kd > k and not bool(dc["is_yizi_dt"][kd])) else float(dc["ac"][kd])
            r_zt93.append((ex_px_adj / b_px) * 0.997 - 1.0 if b_px > 0 else np.nan); ed_zt93.append(str(dc["dates"][ex_k])[:10])
    out["ex_d3true_ztride_r30"], out["ex_d3true_ztride_ed"] = r_d3zt, ed_d3zt
    out["ex_ztride93_r30"], out["ex_ztride93_ed"] = r_zt93, ed_zt93
    return out


def _recenter_is(sc_new: np.ndarray, sc_old: np.ndarray, km: np.ndarray, dt_s: pd.Series) -> np.ndarray:
    """Shift sc_new so its IS (<=2025-12-31) mean among valid rows matches sc_old."""
    is_m = km & (dt_s.astype(str).str[:10] <= "2025-12-31").to_numpy(bool) & np.isfinite(sc_new) & np.isfinite(sc_old)
    if not is_m.any():
        return sc_new
    delta = float(np.mean(sc_old[is_m]) - np.mean(sc_new[is_m]))
    return sc_new + delta


def run_part1_deep_verify(pack: dict[str, Any]) -> pd.DataFrame:
    daily_idx = pickle.load(open(w2b.PB20_DIR / "_cache/daily_idx20_full.pkl", "rb"))
    sh_map, sz_map, sz399107 = pdl_u.load_benchmarks("2026-12-03")
    rows: list[dict[str, Any]] = []

    # --- L4 deep verify ---
    l4 = attach_true_exits(pack["l4"], daily_idx, sh_map, sz_map)
    f_l4 = pdl_u.compute_v11_factors_and_score(l4, sz399107)
    km4 = (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
    p1_4, b1_4, sc4 = l4["old_p1_d"].fillna(0.0).to_numpy(float), l4["b1_pen"].fillna(0.0).to_numpy(float), l4["old_score_uni"].to_numpy(float)
    rows.append(_eval_leg_var("L4", "M0_Base", l4, sc4, km4, pack))
    for ex_nm, rc, ec in [("Exit_d3true_ztride", "ex_d3true_ztride_r30", "ex_d3true_ztride_ed"), ("Exit_zt_ride_93", "ex_ztride93_r30", "ex_ztride93_ed")]:
        rows.append(_eval_leg_var("L4", ex_nm, l4, sc4, km4, pack, ret_col=rc, ed_col=ec))
    op4 = l4["open_ret"].fillna(0.0).to_numpy(float)
    f01_pen_only = np.where(op4 < -0.080, -10.0, 0.0)
    for tag, f_arr in [
        ("Rec_drop_F01_gap", f_l4["v11_score"].to_numpy(float) - f_l4["v11_F01_open_gap"].to_numpy(float)),
        ("Rec_F01_PenOnly_NoBonus", f_l4["v11_score"].to_numpy(float) - f_l4["v11_F01_open_gap"].to_numpy(float) + f01_pen_only),
        ("Rec_drop_F03_dist3d", f_l4["v11_score"].to_numpy(float) - f_l4["v11_F03_dist3d30_ge10"].to_numpy(float)),
        ("Rec_drop_F06_inst", f_l4["v11_score"].to_numpy(float) - f_l4["v11_F06_inst_pos"].to_numpy(float)),
        ("Rec_drop_F09_mon", f_l4["v11_score"].to_numpy(float) - f_l4["v11_F09_monday_pen"].to_numpy(float)),
    ]:
        sc_raw = 70.0 + (f_arr - THR_L4) / SD_L4 * 10.0 + p1_4 - b1_4
        rows.append(_eval_leg_var("L4", tag, l4, _recenter_is(sc_raw, sc4, km4, l4["dt"]), km4, pack))

    # --- L2 with Live_C2 deep verify ---
    l2 = attach_true_exits(pack["l2"], daily_idx, sh_map, sz_map)
    sc2_base = l2["score_l2_orig"].to_numpy(float)
    sc2_0 = l2["old_score_uni"].to_numpy(float)
    f_same, hn, br = l2["fund_same_chg"].fillna(0.0).to_numpy(float), l2["hn_chg_pct"].fillna(0.0).to_numpy(float), l2["brok_orgs90"].fillna(0.0).to_numpy(float)
    km2_c2 = f_same < 8.0
    def _apply_c2_rank(s: np.ndarray) -> np.ndarray:
        return np.where((hn >= 10.0) | (br >= 2.0), np.where(s >= 70.0, np.maximum(70.01, s - 5.0), s - 5.0), s)
    sc2_c2 = _apply_c2_rank(sc2_0)
    rows.append(_eval_leg_var("L2_C2", "M0_LiveC2_Base", l2, sc2_c2, km2_c2, pack))
    for ex_nm, rc, ec in [
        ("Exit_t1_close", "ex_t1_close_r30", "ex_t1_close_ed"),
        ("Exit_d3true_ztride", "ex_d3true_ztride_r30", "ex_d3true_ztride_ed"),
        ("Exit_zt_ride_93", "ex_ztride93_r30", "ex_ztride93_ed"),
        ("Exit_v11_4b", "ex_v11_r30", "ex_v11_ed"),
        ("Exit_1345_NoZT_2Y5m", "ex_1345_r30", "ex_1345_ed"),
    ]:
        rows.append(_eval_leg_var("L2_C2", ex_nm, l2, sc2_c2, km2_c2, pack, ret_col=rc, ed_col=ec))
    for dk in ["A_bear", "B_kpl", "C_chip", "D_core", "D_zsxq", "NO_TAPE"]:
        sub_tot = bs.compute_buwen_scores(l2, drops={dk})["total"]
        sc_raw = sc2_0 + (sub_tot - sc2_base) / SD_L2 * 10.0
        rows.append(_eval_leg_var("L2_C2", f"Raw_drop_{dk}", l2, _apply_c2_rank(sc_raw), km2_c2, pack))
        sc_rec = _recenter_is(sc_raw, sc2_0, km2_c2, l2["dt"])
        rows.append(_eval_leg_var("L2_C2", f"Rec_drop_{dk}", l2, _apply_c2_rank(sc_rec), km2_c2, pack))

    # --- L1 deep verify ---
    l1 = attach_true_exits(pack["l1"], daily_idx, sh_map, sz_map)
    km1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)
    sc1 = l1["old_score_uni"].to_numpy(float)
    is_688_1 = l1["c6"].astype(str).str.startswith(("688", "689")).to_numpy(bool)
    rows.append(_eval_leg_var("L1", "M0_Base", l1, sc1, km1, pack))
    for ex_nm, rc, ec in [("Exit_d3true_ztride", "ex_d3true_ztride_r30", "ex_d3true_ztride_ed"), ("Exit_zt_ride_93", "ex_ztride93_r30", "ex_ztride93_ed")]:
        rows.append(_eval_leg_var("L1", ex_nm, l1, sc1, km1, pack, ret_col=rc, ed_col=ec))
    for tag in ["dP1_short", "dP2_siph", "A2_ALL"]:
        sr = _l1_rescore(l1, tag)
        rows.append(_eval_leg_var("L1", f"Rec_drop_{tag}", l1, _recenter_is(sr, sc1, km1, l1["dt"]), km1, pack))
    # Branch A + A&B boost (drop pure B non-A)
    rows.append(_eval_leg_var("L1", "BranchA_Plus_ABBoost", l1, sc1, km1 & l1["old_elig_a"].to_numpy(bool), pack))
    for pen in (2.0, 4.0, 6.0):
        rows.append(_eval_leg_var("L1", f"Board_688_Pen_-{int(pen)}", l1, sc1 - np.where(is_688_1, pen, 0.0), km1, pack))
    return pd.DataFrame(rows)


def run_5y_merge_and_plateau(pack: dict[str, Any]) -> pd.DataFrame:
    """Test 5Y L14+L2 2-leg merges, factor upgrades & parameter plateaus across 21-24 / 2025 / OOS 2026."""
    def _mk(df: pd.DataFrame, sc_arr: np.ndarray, km: np.ndarray, leg_nm: str, thr: float = 70.0) -> pd.DataFrame:
        m = km & (sc_arr >= thr) & df["ret_use"].notna()
        s = df.loc[m].copy()
        if s.empty:
            return pd.DataFrame(columns=["dt", "exit_dt", "hhmm", "c6", "name", "ret_gross", "score", "tie_bps", "buy_ao", "leg"])
        return pd.DataFrame({
            "dt": s["dt"].astype(str).str[:10], "exit_dt": s["ed_use"].astype(str).str[:10], "hhmm": 925,
            "c6": s["c6"].astype(str).str.zfill(6), "name": s["name"].astype(str),
            "ret_gross": (1.0 + s["ret_use"].astype(float)) / 0.997 - 1.0,
            "score": sc_arr[m].astype(float), "tie_bps": s["tie_bps"].fillna(0.0).astype(float),
            "buy_ao": s["adj_open"].astype(float), "leg": leg_nm,
        })
    l4, l2, l1 = pack["l4"], pack["l2"], pack["l1"]
    km4 = (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
    sc4 = l4["old_score_uni"].to_numpy(float)
    km2_c2 = l2["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0
    hn2, br2 = l2["hn_chg_pct"].fillna(0.0).to_numpy(float), l2["brok_orgs90"].fillna(0.0).to_numpy(float)
    sc2_0 = l2["old_score_uni"].to_numpy(float)
    sc2_c2 = np.where((hn2 >= 10.0) | (br2 >= 2.0), np.where(sc2_0 >= 70.0, np.maximum(70.01, sc2_0 - 5.0), sc2_0 - 5.0), sc2_0)
    km1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)
    sc1 = l1["old_score_uni"].to_numpy(float)

    def _eval_uni(name: str, parts: list[pd.DataFrame], dedup_order: str = "score") -> dict[str, Any]:
        m = pd.concat(parts, ignore_index=True)
        if dedup_order == "prio":
            m = m.sort_values(["dt", "c6", "leg_rank", "score", "tie_bps"], ascending=[True, True, True, False, False], kind="mergesort")
        else:
            m = m.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
        m = m.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)
        # Slot-1 selection order matches dedup_order
        if dedup_order == "prio":
            m_s1 = m.sort_values(["dt", "leg_rank", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort").drop_duplicates("dt", keep="first")
            m_ew = m.drop_duplicates(["dt", "c6"])
            # Temporarily scale score by leg_rank so calc_slot1_5y_metrics sorts identically to prio
            m = m.copy()
            m["score"] = (4.0 - m["leg_rank"]) * 1000.0 + m["score"]
        ev = w2b.calc_slot1_5y_metrics(m, pack["all_dts"], pack["adjc"], pack["csi300"], pack["csi1000"])
        row: dict[str, Any] = {"scope": "5Y_COMBO_PLATEAU", "scheme": name}
        for ep in ("Y21_24", "Y2025", "IS_21_25", "OOS_2026", "LAST_2Y", "FULL_5Y"):
            for k, v in ev[ep].items():
                row[f"{ep}_{k}"] = v
        return row

    rows = [
        _eval_uni("Base_RawScore_3Leg_L2C2", [_mk(l4, sc4, km4, "L4"), _mk(l2, sc2_c2, km2_c2, "L2"), _mk(l1, sc1, km1, "L1")]),
        _eval_uni("Base_Prio_L4>L2>L1_L2C2", [_mk(l4, sc4, km4, "L4").assign(leg_rank=1), _mk(l2, sc2_c2, km2_c2, "L2").assign(leg_rank=2), _mk(l1, sc1, km1, "L1").assign(leg_rank=3)], "prio"),
    ]
    # Plateau 1: Clue1 sw2_max_stk >= 3 / 4 / 5 on L1+L4 with Prio L4>L2>L1
    for thr in (3, 4, 5):
        k4t = km4 & (l4["sw2_max_stk"].fillna(0) < thr).to_numpy(bool)
        k1t = km1 & (l1["sw2_max_stk"].fillna(0) < thr).to_numpy(bool)
        rows.append(_eval_uni(f"Prio421+C1_Hard_sw2>={thr}_L1L4", [_mk(l4, sc4, k4t, "L4").assign(leg_rank=1), _mk(l2, sc2_c2, km2_c2, "L2").assign(leg_rank=2), _mk(l1, sc1, k1t, "L1").assign(leg_rank=3)], "prio"))
    # Plateau 2: Clue3 L1_Only Wave2DT penalty (-3, -4, -6, -8, Hard)
    w2_1 = l1["t1_wave2_dt"].eq(True).to_numpy(bool)
    for pen in (3.0, 4.0, 6.0, 8.0, 99.0):
        k1w = km1 & (~w2_1) if pen > 50 else km1
        s1w = sc1 if pen > 50 else (sc1 - np.where(w2_1, pen, 0.0))
        lbl = "Hard" if pen > 50 else f"Pen-{int(pen)}"
        rows.append(_eval_uni(f"Prio421+C3_L1Only_W2DT_{lbl}", [_mk(l4, sc4, km4, "L4").assign(leg_rank=1), _mk(l2, sc2_c2, km2_c2, "L2").assign(leg_rank=2), _mk(l1, s1w, k1w, "L1").assign(leg_rank=3)], "prio"))
    # Plateau 3: L1 688 penalty (-2, -4, -6, Drop688)
    is688_1 = l1["c6"].astype(str).str.startswith(("688", "689")).to_numpy(bool)
    for pen in (2.0, 4.0, 6.0, 99.0):
        k1b = km1 & (~is688_1) if pen > 50 else km1
        s1b = sc1 if pen > 50 else (sc1 - np.where(is688_1, pen, 0.0))
        lbl = "Drop688" if pen > 50 else f"688Pen-{int(pen)}"
        rows.append(_eval_uni(f"Prio421+L1_{lbl}", [_mk(l4, sc4, km4, "L4").assign(leg_rank=1), _mk(l2, sc2_c2, km2_c2, "L2").assign(leg_rank=2), _mk(l1, s1b, k1b, "L1").assign(leg_rank=3)], "prio"))
    # Combined Upgrade (No-Overfit 3-part: Prio421 + L1L4_sw2>=4 + L1_W2DT_-6 + L1_688Pen_-4)
    k4c = km4 & (l4["sw2_max_stk"].fillna(0) < 4).to_numpy(bool)
    k1c = km1 & (l1["sw2_max_stk"].fillna(0) < 4).to_numpy(bool)
    s1c = sc1 - np.where(w2_1, 6.0, 0.0) - np.where(is688_1, 4.0, 0.0)
    rows.append(_eval_uni("Combo_Prio421_sw2_L1W2DT6_L1_688p4", [_mk(l4, sc4, k4c, "L4").assign(leg_rank=1), _mk(l2, sc2_c2, km2_c2, "L2").assign(leg_rank=2), _mk(l1, s1c, k1c, "L1").assign(leg_rank=3)], "prio"))
    # Same combo with 2-leg L14 unified momentum (L4 > L1 inside L14, and L14 > L2!)
    rows.append(_eval_uni("Combo_2Leg_L14>L2_Clean", [_mk(l4, sc4, k4c, "L4").assign(leg_rank=1), _mk(l1, s1c, k1c, "L1").assign(leg_rank=2), _mk(l2, sc2_c2, km2_c2, "L2").assign(leg_rank=3)], "prio"))
    return pd.DataFrame(rows)


def _make_s43_rows_from_5y(
    df_5y: pd.DataFrame, sc_arr: np.ndarray, km_arr: np.ndarray,
    sid: str, tier: str, exit_mode: str, assets: dict[str, Any], fee: float,
) -> pd.DataFrame:
    """Build exact S4.3 records (>=2025-01-02) with authentic mtm_pairs_json for modified 5Y legs."""
    m = km_arr & (sc_arr >= 70.0) & (df_5y["dt"].astype(str).str[:10] >= "2025-01-02")
    sub = df_5y.loc[m].copy().reset_index(drop=True)
    if sub.empty:
        return pd.DataFrame()
    sub["score_new"] = sc_arr[m]
    d20, mkt_risk, stk_inst = assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"]
    recs: list[dict[str, Any]] = []
    for r in sub.itertuples(index=False):
        bd, c6 = str(r.dt)[:10], str(r.c6).zfill(6)
        dc = d20.get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        b0 = dc["d2i"][bd]
        if exit_mode == "v11_4b":
            ex = ydl.sim_v11_4branch_exact(dc, bd, mkt_risk, stk_inst, c6, fee=fee)
            br, is_b2 = ex["branch"], ex["is_b2"]
        elif exit_mode == "simp_exit":
            prev_c = float(dc["close"][b0 - 1]) if b0 > 0 else float(dc["open"][b0])
            op_r = float(dc["open"][b0]) / prev_c - 1.0 if prev_c > 0 else 0.0
            if -0.10 <= op_r <= -0.03:
                ex = ydl.sim_v11_4branch_exact(dc, bd, mkt_risk, stk_inst, c6, fee=fee)
                br, is_b2 = ex["branch"], ex["is_b2"]
            else:
                ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                br, is_b2 = "Simple2", False
        else:
            ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
            br, is_b2 = "Simple2", False
        if not np.isfinite(ex["net_ret"]):
            continue
        recs.append({
            "buy_date": bd, "buy_hhmm": 925, "exit_date": str(ex["exit_date"])[:10],
            "exit_hhmm": int(ex["exit_hhmm"]), "code6": c6, "name": str(r.name),
            "sid": sid, "strategy": sid.replace("s_", ""), "tier": tier, "leg": tier,
            "score": float(r.score_new), "net_ret": float(ex["net_ret"]), "is_untrig": False,
            "mtm_pairs_json": __import__("json").dumps(ex["mtm"]),
            "tie_amt_bps": float(getattr(r, "tie_bps", 0.0) or 0.0),
            "v11_branch": br, "is_b2_multiday": bool(is_b2), "d1_is_zt": bool(dc["is_zt"][b0]),
            "sig_date": str(r.sig_date)[:10],
            "sw2_max_stk": getattr(r, "sw2_max_stk", np.nan),
            "sec_max_stk": getattr(r, "sec_max_stk", np.nan),
            "t1_wave2_dt": getattr(r, "t1_wave2_dt", False),
            "ord_trig_today": getattr(r, "ord_trig_today", False),
            "space_10d100_t1": getattr(r, "space_10d100_t1", np.nan),
            "space_30d200_t1": getattr(r, "space_30d200_t1", np.nan),
            "reg_letter_10d": getattr(r, "reg_letter_10d", 0.0),
            "zdjk_active": getattr(r, "zdjk_active", False),
            "zdjk_json_same_dt": getattr(r, "zdjk_json_same_dt", False),
            "mkt_ice_3d_max": getattr(r, "mkt_ice_3d_max", 0),
        })
    return pd.DataFrame(recs)


def run_s43_combos_and_chained_luck(pack: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assets = ydl.load_all_assets()
    d30_9, d80_9 = pack["d30_9"].copy(), pack["d80_9"].copy()
    d5_sz = pack["df_5b"][pack["df_5b"]["actionable_sz_avoid_sw"]].copy()
    dd20 = pack["df_d20"][pack["df_d20"]["l6b_switch_on"]].copy()
    dm = il.build_or_load_ice_table()
    t0_30 = pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", False),
                       h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False)], ignore_index=True)
    t0_80 = pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", True),
                       h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True)], ignore_index=True)
    d30_t0, d80_t0 = pd.concat([d30_9, t0_30], ignore_index=True), pd.concat([d80_9, t0_80], ignore_index=True)

    # Prebuild modified-leg replacements from 5Y pack for 2025-2026 (030 & 080)
    l4, l2, l1 = pack["l4"], pack["l2"], pack["l1"]
    km4 = (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
    km1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)
    km2_c2 = l2["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0
    sc2_0 = l2["old_score_uni"].to_numpy(float)
    hn2, br2 = l2["hn_chg_pct"].fillna(0.0).to_numpy(float), l2["brok_orgs90"].fillna(0.0).to_numpy(float)
    def _c2_s(s: np.ndarray) -> np.ndarray:
        return np.where((hn2 >= 10.0) | (br2 >= 2.0), np.where(s >= 70.0, np.maximum(70.01, s - 5.0), s - 5.0), s)

    # L1 rebuild: drop dP1_short & dP2_siph (keep A2); drop A2_ALL; drop dP1+dP2+A2
    s1_nodp = _l1_rescore(l1, "dP1_short") - l1["old_d_p2_siph"].fillna(0.0).to_numpy(float)
    s1_noa2 = _l1_rescore(l1, "A2_ALL")
    # L2 rebuild: drop D_core (with Live C2)
    sc2_base = l2["score_l2_orig"].to_numpy(float)
    sub_dc = bs.compute_buwen_scores(l2, drops={"D_core"})["total"]
    s2_nodc = _c2_s(sc2_0 + (sub_dc - sc2_base) / SD_L2 * 10.0)
    # L4 rebuild: B1 applied + F01_PenOnly (drop -0.07..-0.03 +4 bonus, keep <-0.08 -10 pen)
    _, _, sz399107 = pdl_u.load_benchmarks("2026-12-03")
    f_l4 = pdl_u.compute_v11_factors_and_score(l4, sz399107)
    op4 = l4["open_ret"].fillna(0.0).to_numpy(float)
    f01_po = np.where(op4 < -0.080, -10.0, 0.0)
    f_l4_po = f_l4["v11_score"].to_numpy(float) - f_l4["v11_F01_open_gap"].to_numpy(float) + f01_po
    sc4_po = 70.0 + (f_l4_po - THR_L4) / SD_L4 * 10.0 + l4["old_p1_d"].fillna(0.0).to_numpy(float) - l4["b1_pen"].fillna(0.0).to_numpy(float)

    rebuilds: dict[tuple[str, str], pd.DataFrame] = {}
    for fm, fee in [("030", 0.0030), ("080", 0.0080)]:
        rebuilds[("L1_Drop_dP12", fm)] = _make_s43_rows_from_5y(l1, s1_nodp, km1, "s_20cm_l1_lowopen", "L1_LowOpen", "simp_exit", assets, fee)
        rebuilds[("L1_Drop_A2", fm)] = _make_s43_rows_from_5y(l1, s1_noa2, km1, "s_20cm_l1_lowopen", "L1_LowOpen", "simp_exit", assets, fee)
        rebuilds[("L2_Drop_Dcore", fm)] = _make_s43_rows_from_5y(l2, s2_nodc, km2_c2, "s_20cm_l2_inst", "L2_Inst", "simple2", assets, fee)
        rebuilds[("L4_F01_PenOnly", fm)] = _make_s43_rows_from_5y(l4, sc4_po, km4, "s_20cm_l4_v11", "L4_V11_DeepOpen", "v11_4b", assets, fee)
        rebuilds[("L1_Exit_Simp2", fm)] = _make_s43_rows_from_5y(l1, l1["old_score_uni"].to_numpy(float), km1, "s_20cm_l1_lowopen", "L1_LowOpen", "simple2", assets, fee)
        rebuilds[("L4_Exit_Simp2", fm)] = _make_s43_rows_from_5y(l4, l4["old_score_uni"].to_numpy(float) - l4["b1_pen"].fillna(0.0).to_numpy(float), km4, "s_20cm_l4_v11", "L4_V11_DeepOpen", "simple2", assets, fee)
        rebuilds[("L2_Exit_V11", fm)] = _make_s43_rows_from_5y(l2, _c2_s(sc2_0), km2_c2, "s_20cm_l2_inst", "L2_Inst", "v11_4b", assets, fee)

    # Full 2Y Duli rows (2025-01-02..2026-12-03) for 4th-leg check
    duli_all_30 = h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2025-01-02", "2026-12-03", False)
    duli_all_80 = h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2025-01-02", "2026-12-03", True)

    def _is_b2_trad(names: pd.Series) -> np.ndarray:
        return names.astype(str).str.replace(r"^(?:XD|XR|DR|\*?ST|S|\s)", "", regex=True).str.contains(RE_TRAD).to_numpy(bool)


    def _apply_s43(df: pd.DataFrame, fm: str, base_w1: bool, vtag: str) -> pd.DataFrame:
        d = df.copy()
        # Handle leg-replacement rebuilds BEFORE W1 filter so A1..A4/VetoL4_Ice3 apply consistently
        if vtag == "L1_Drop_dP12":
            d = pd.concat([d[d["sid"] != "s_20cm_l1_lowopen"], rebuilds[("L1_Drop_dP12", fm)]], ignore_index=True)
        elif vtag == "L1_Drop_A2":
            d = pd.concat([d[d["sid"] != "s_20cm_l1_lowopen"], rebuilds[("L1_Drop_A2", fm)]], ignore_index=True)
        elif vtag == "L2_Drop_Dcore":
            d = pd.concat([d[d["sid"] != "s_20cm_l2_inst"], rebuilds[("L2_Drop_Dcore", fm)]], ignore_index=True)
        elif vtag == "L4_F01_PenOnly":
            d = pd.concat([d[d["sid"] != "s_20cm_l4_v11"], rebuilds[("L4_F01_PenOnly", fm)]], ignore_index=True)
        elif vtag == "L1_Exit_Simp2":
            d = pd.concat([d[d["sid"] != "s_20cm_l1_lowopen"], rebuilds[("L1_Exit_Simp2", fm)]], ignore_index=True)
        elif vtag == "L4_Exit_Simp2":
            d = pd.concat([d[d["sid"] != "s_20cm_l4_v11"], rebuilds[("L4_Exit_Simp2", fm)]], ignore_index=True)
        elif vtag == "L2_Exit_V11":
            d = pd.concat([d[d["sid"] != "s_20cm_l2_inst"], rebuilds[("L2_Exit_V11", fm)]], ignore_index=True)
        elif vtag == "Add_Duli20cm_4thLeg":
            du = duli_all_30 if fm == "030" else duli_all_80
            d = pd.concat([d[d["sid"] != "s_duli_20cm"], du], ignore_index=True)
        elif vtag == "Replace_L2_With_Duli":
            du = duli_all_30 if fm == "030" else duli_all_80
            d = pd.concat([d[~d["sid"].isin(["s_20cm_l2_inst", "s_duli_20cm"])], du], ignore_index=True)

        if base_w1:
            m_w1 = h7.build_filter_mask(d, ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], True)
            d = d[~m_w1].copy().reset_index(drop=True)
        st = d["sid"].astype(str).to_numpy()
        sc = d["score"].astype(float).to_numpy(copy=True)
        keep = np.ones(len(d), dtype=bool)
        is_l4, is_l1 = (st == "s_20cm_l4_v11"), (st == "s_20cm_l1_lowopen")
        is688 = d["code6"].astype(str).str.zfill(6).str.startswith(("688", "689")).to_numpy(bool)
        sw2 = d["sw2_max_stk"].fillna(0.0).to_numpy(float)
        sec = d["sec_max_stk"].fillna(0.0).to_numpy(float)
        w2dt = d["t1_wave2_dt"].eq(True).to_numpy(bool)
        ford = d["ord_trig_today"].eq(True).to_numpy(bool) & (d["ord_cnt_10d"].fillna(0.0).to_numpy(float) == 0.0) if "ord_cnt_10d" in d.columns else d["ord_trig_today"].eq(True).to_numpy(bool)

        def _sync_b1():
            sc[is_l4] -= d["b1_pen"].fillna(0.0).to_numpy(float)[is_l4]
        def _sync_b2():
            keep[is_l4 & _is_b2_trad(d["name"])] = False
        def _sync_c1k():
            keep[is_l4 & d["c1k_below"].fillna(False).to_numpy(bool) & d["old_ov"].fillna(False).to_numpy(bool)] = False

        if vtag == "Sync_Live_B1Only": _sync_b1(); keep[is_l4 & (sc < 70.0)] = False
        elif vtag == "Sync_Live_B2Only": _sync_b2()
        elif vtag == "Sync_Live_C1KOnly": _sync_c1k()
        elif "SyncFull" in vtag:
            _sync_b1(); _sync_b2(); _sync_c1k(); keep[is_l4 & (sc < 70.0)] = False
        if "sw2>=" in vtag:
            thr = int(vtag.split("sw2>=")[1][0])
            tmask = (is_l1 if "L1Only" in vtag else (is_l4 if "L4Only" in vtag else (is_l1 | is_l4))) & (sw2 >= thr)
            keep[tmask] = False
        elif "C1_L1Only_sec>=4_Hard" in vtag:
            keep[is_l1 & (sec >= 4)] = False
        elif "C1_L1Only_sec>=4_Soft5" in vtag:
            sc[is_l1 & (sec >= 4)] -= 5.0; keep[is_l1 & (sc < 70.0)] = False
        if "L1_W2DT_-4" in vtag: sc[is_l1 & w2dt] -= 4.0; keep[is_l1 & (sc < 70.0)] = False
        elif "L1_W2DT_-6" in vtag: sc[is_l1 & w2dt] -= 6.0; keep[is_l1 & (sc < 70.0)] = False
        elif "L1_W2DT_Hard" in vtag: keep[is_l1 & w2dt] = False
        if "L1_688Pen_-2" in vtag: sc[is_l1 & is688] -= 2.0; keep[is_l1 & (sc < 70.0)] = False
        elif "L1_688Pen_-4" in vtag: sc[is_l1 & is688] -= 4.0; keep[is_l1 & (sc < 70.0)] = False
        elif "L1_688Pen_-6" in vtag: sc[is_l1 & is688] -= 6.0; keep[is_l1 & (sc < 70.0)] = False
        elif "L1_Drop688" in vtag: keep[is_l1 & is688] = False
        if vtag == "L1_BranchA_Only_ABBoost":
            # Drop L1 Branch-B-only rows (non-ZT yesterday in l1)
            l1_zt = set(zip(l1.loc[l1["old_elig_a"].fillna(False), "dt"].astype(str), l1.loc[l1["old_elig_a"].fillna(False), "c6"].astype(str)))
            is_a = pd.Series(list(zip(d["buy_date"].astype(str), d["code6"].astype(str)))).isin(l1_zt).to_numpy(bool)
            keep[is_l1 & (~is_a)] = False
        if "FirstOrd+4" in vtag:
            is20 = st == st  # only 20cm ranglu
            sc[np.isin(st, ["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"]) & ford] += 4.0
        d["score"] = sc
        return d[keep].reset_index(drop=True)

    p421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}
    p14_2 = {"s_20cm_l4_v11": 1.0, "s_20cm_l1_lowopen": 2.0, "s_20cm_l2_inst": 3.0}
    variants: list[tuple[str, dict[str, float] | None]] = [
        ("00_BASE", None),
        ("Sync_Live_B1Only", None), ("Sync_Live_B2Only", None), ("Sync_Live_C1KOnly", None),
        ("SyncFull_L4", None), ("Prio_L4>L2>L1", p421), ("SyncFull+Prio_L4>L2>L1", p421),
        ("C1_sw2>=4_L1Only", None), ("C1_sw2>=4_L4Only", None), ("C1_sw2>=3_L1L4", None), ("C1_sw2>=4_L1L4", None), ("C1_sw2>=5_L1L4", None),
        ("C1_L1Only_sec>=4_Hard", None), ("C1_L1Only_sec>=4_Soft5", None),
        ("L1_W2DT_-4", None), ("L1_W2DT_-6", None), ("L1_W2DT_Hard", None),
        ("L1_688Pen_-2", None), ("L1_688Pen_-4", None), ("L1_688Pen_-6", None), ("L1_Drop688", None),
        ("L1_BranchA_Only_ABBoost", None),
        ("L1_Drop_dP12", None), ("L1_Drop_A2", None), ("L2_Drop_Dcore", None), ("L4_F01_PenOnly", None),
        ("L1_Exit_Simp2", None), ("L4_Exit_Simp2", None), ("L2_Exit_V11", None),
        ("Add_Duli20cm_4thLeg", None), ("Replace_L2_With_Duli", None),
        ("Combo_SyncFull+Prio421+C1_sw2>=4_L1L4", p421),
        ("Combo_SyncFull+Prio421+sw2>=4+L1_688Pen_-4", p421),
        ("Combo_SyncFull+Prio421+sw2>=4+L1_W2DT_-6", p421),
        ("Combo_5Upgrades(SyncFull+Prio421+sw2>=4+L1_688Pen_-4+L1_W2DT_-6+FirstOrd+4)", p421),
        ("Combo_2Leg_L14(L4>L1)>L2+SyncFull+sw2>=4+L1_688Pen_-4", p14_2),
    ]
    rows, diff_rows, luck_rows = [], [], []
    prio_9 = {**dict(s4.S42_PRIO), "s_duli_20cm": 13.5}
    prio_t0 = {**s4.S42_PRIO, "s_5ban": 0.1, "s_duli_20cm": 0.2}
    key_t0 = {"00_BASE", "SyncFull_L4", "Prio_L4>L2>L1", "SyncFull+Prio_L4>L2>L1", "C1_sw2>=4_L1L4",
              "L1_W2DT_-6", "L1_688Pen_-4", "Combo_SyncFull+Prio421+C1_sw2>=4_L1L4",
              "Combo_SyncFull+Prio421+sw2>=4+L1_688Pen_-4",
              "Combo_5Upgrades(SyncFull+Prio421+sw2>=4+L1_688Pen_-4+L1_W2DT_-6+FirstOrd+4)"}
    for scope, src30, src80, pmap, bw1 in [
        ("BASE_S43_LIVE", d30_9, d80_9, prio_9, False),
        ("BASE_S43_W1", d30_9, d80_9, prio_9, True),
        ("W1_WithTier0_SZ", d30_t0, d80_t0, prio_t0, True),
    ]:
        b_keys = None
        for vtag, sub_p in variants:
            if scope == "W1_WithTier0_SZ" and vtag not in key_t0:
                continue
            rk = s2b.make_custom_rank_key(pmap, "s4_default", sub_p)
            x30, x80 = _apply_s43(src30, "030", bw1, vtag), _apply_s43(src80, "080", bw1, vtag)
            r30, r80 = s2b.run_9strat_slot_sim(assets, x30, x80, rk, lo_dt="2025-01-02", hi_dt="2026-12-03")
            ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80["tdf"].itertuples(index=False)}
            if b_keys is None:
                b_keys = ck
            dr, ad = sorted(set(b_keys) - set(ck)), sorted(set(ck) - set(b_keys))
            dr_dts, ad_dts = {k[0] for k in dr}, {k[0] for k in ad}
            same_day_n = len(dr_dts & ad_dts)
            bridge_adds = [k for k in ad if k[0] not in dr_dts]
            rows.append(h7.eval_windows(r30, r80, scope, vtag, {
                "drop_n": len(dr), "add_n": len(ad), "same_day_dates": same_day_n, "pure_bridge_adds": len(bridge_adds),
            }))
            for k in dr:
                diff_rows.append({"scope": scope, "scheme": vtag, "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": b_keys[k][0], "ret80%": b_keys[k][1], "is_bridge": False})
            for k in ad:
                diff_rows.append({"scope": scope, "scheme": vtag, "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ck[k][0], "ret80%": ck[k][1], "is_bridge": k[0] not in dr_dts})
            if scope == "BASE_S43_W1" and vtag != "00_BASE" and len(ad) > 0:
                # 1) Strip single top ADD trade; 2) Strip ALL pure-bridge ADDs (non-same-day)
                adds_sorted = sorted(ad, key=lambda k: ck[k][1], reverse=True)
                top1 = adds_sorted[0]
                for ltag, blk_keys in [("StripTop1", [top1])] + ([("StripAllBridge", bridge_adds)] if bridge_adds else []):
                    blk_set = {(k[0], k[2]) for k in blk_keys}
                    m30 = pd.Series(list(zip(x30["buy_date"].astype(str), x30["code6"].astype(str)))).isin(blk_set).to_numpy(bool)
                    m80 = pd.Series(list(zip(x80["buy_date"].astype(str), x80["code6"].astype(str)))).isin(blk_set).to_numpy(bool)
                    r30_s, r80_s = s2b.run_9strat_slot_sim(assets, x30[~m30], x80[~m80], rk, lo_dt="2025-01-02", hi_dt="2026-12-03")
                    ev_s = h7.eval_windows(r30_s, r80_s, scope, f"{vtag}|{ltag}", {"stripped_n": len(blk_keys), "stripped_desc": ",".join(f"{k[0]}_{ck[k][0]}({ck[k][1]}%)" for k in blk_keys[:3])})
                    luck_rows.append(ev_s)
    return pd.DataFrame(rows), pd.DataFrame(diff_rows), pd.DataFrame(luck_rows)


def main() -> None:
    t0 = time.time()
    pack = pickle.load(open(w2b.OUT_DIR / "_cache_w2b.pkl", "rb"))
    p1_df = run_part1_deep_verify(pack)
    p1_df.to_csv(w2b.OUT_DIR / "part1_deep_verify_5y.csv", index=False)
    print(f"[Step4 Part1 Deep DONE {time.time()-t0:.1f}s] rows={len(p1_df)}", flush=True)
    p5_df = run_5y_merge_and_plateau(pack)
    p5_df.to_csv(w2b.OUT_DIR / "part3_5y_combo_plateau.csv", index=False)
    print(f"[Step4 5Y Plateau DONE {time.time()-t0:.1f}s] rows={len(p5_df)}", flush=True)
    s4_df, d_df, lk_df = run_s43_combos_and_chained_luck(pack)
    s4_df.to_csv(w2b.OUT_DIR / "part4_s43_combos_and_plateau.csv", index=False)
    d_df.to_csv(w2b.OUT_DIR / "part4_s43_combo_diffs.csv", index=False)
    lk_df.to_csv(w2b.OUT_DIR / "part4_s43_chained_luck_stripped.csv", index=False)
    print(f"[Step4 ALL DONE {time.time()-t0:.1f}s]", flush=True)
    print(s4_df[s4_df["scope"] == "BASE_S43_W1"][["scheme", "drop_n", "add_n", "pure_bridge_adds", "25_80x", "26_80x", "26_ex3x", "2Y_80x", "2Y_ex3x", "2Y_mdd", "2Y_cal"]].to_string(index=False))


if __name__ == "__main__":
    main()
