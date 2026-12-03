#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_v231_fusion_sim.py
Deliverable 3:
  Reproduce exact V23.0 Baseline (282 trades) using `ten_strategy_fusion_pk/_sim_engine.py`,
  then swap ONLY the 3 IS-locked upgraded modules (20cm, Fangong, High Dragon) while leaving
  3to4, pry, 2to3, 1to2, 4to5 100% untouched.
  Reports:
    - V23.0 Base vs Single-Strategy Swaps vs V23.1 Full across FULL_5Y, IS_21_24, OOS_25_26, VAULT_25H2_26, Y2026, Y2024_EX924
    - 30 / 50 / 80 bps slippage stress
    - Physical 2024-12-31 end-to-end truncation_drift == 0.0 proof
    - Trade-by-trade diff & crowding/preemption audit on 3to4 / 1to2 / 2to3 / pry / high / 20cm / fangong
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
TEN_CACHE = TEN_DIR / "_cache"
V23_CACHE_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"
RD038_DIR = SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126"
P3_V22_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
E3_R1_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e3_human_consensus"
E3_500_DIR = SIM / "backtests_astock/rd_500vec_20261203/e3_20cm_500vec"
FG_DIR = SIM / "backtests_astock/v22_fangong_scorecard_20261201"

for _p in (str(TEN_DIR), str(RD038_DIR), str(P3_V22_DIR), str(E3_R1_DIR), str(E3_500_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402
import _rd038_engine as r38  # noqa: E402
import tier_priority_engine as tpe  # noqa: E402
import e3v3_loader  # noqa: E402
import step0_prepare_ten_strategy_assets as s0_ten  # noqa: E402

e3v3_loader.CACHE_DIR = E3_R1_DIR / "_cache"

assert "yfinance" not in sys.modules, "D12 VIOLATION"

EXPECTED_TAPE17 = [
    "2022-03-16", "2022-04-27", "2022-10-12", "2022-11-01", "2022-11-29",
    "2023-07-25", "2023-12-28", "2024-02-08", "2024-02-29", "2024-04-17",
    "2024-07-31", "2024-09-24", "2024-10-14", "2024-11-05", "2025-01-14",
    "2026-04-08", "2026-11-04",
]

FUSION_WINS = [
    ("FULL_5Y", "2021-11-16", "2026-11-16", False),
    ("IS_21_24", "2021-11-16", "2024-12-31", False),
    ("OOS_25_26", "2025-01-01", "2026-11-16", False),
    ("VAULT_25H2_26", "2025-07-01", "2026-11-16", False),
    ("Y2024_EX924", "2024-01-01", "2024-12-31", True),
    ("Y2025", "2025-01-01", "2025-12-31", False),
    ("Y2026", "2026-01-01", "2026-11-16", False),
]


def _convert_pool_rows_v23(df_in: pd.DataFrame, cal_5y: list[str], st_nm: str) -> pd.DataFrame:
    if df_in.empty:
        return pd.DataFrame()
    rows = []
    for r in df_in.itertuples(index=False):
        segs = getattr(r, "mtm_use", None)
        mtm_pairs = [[cal_5y[int(ti)], float(m)] for ti, m in segs if 0 <= int(ti) < len(cal_5y)] if segs else []
        rows.append({
            "buy_date": str(r.buy_date)[:10],
            "buy_hhmm": int(r.buy_hhmm),
            "exit_date": str(r.exit_date)[:10],
            "exit_hhmm": int(r.exit_hhmm),
            "code6": str(r.code).zfill(6),
            "name": str(getattr(r, "name", "")),
            "strategy": st_nm,
            "tier": str(r.tier),
            "score": float(r.score),
            "net_ret": float(r.net_ret),
            "is_untrig": bool(getattr(r, "is_untrig", False)),
            "mtm_pairs_json": json.dumps(mtm_pairs),
        })
    return pd.DataFrame(rows)


def _sim_20cm_v231_pool(
    df20: pd.DataFrame, feat20: pd.DataFrame, cal_5y: list[str], fm: str,
    mode: str = "filter_puresort",
) -> pd.DataFrame:
    """Build exact V23/V23.1 20cm pool rows matching `_rd038_engine.build_bundle_pools` causality."""
    df = df20.copy().reset_index(drop=True)
    df["c6"] = df["code"].astype(str).str.zfill(6)
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    m_df = df[["buy_date", "c6"]].merge(feat20[["buy_date", "c6", "delta_thm"]].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
    delta = m_df["delta_thm"].fillna(0.0).to_numpy(float)

    df["net_ret"] = df[f"net_ret_{fm}"].astype(float)
    df["mtm_use"] = df[f"mtm_5y_{fm}"]

    sc_base = np.where(df["buy_date"] < r38.WF_START, df["orig_score"].to_numpy(float), df["stack_c50"].to_numpy(float))
    if mode == "base":
        # Exact V23.0 baseline parity: pre-WF sim>=76 then >=82, WF >=80
        sub_pre = df[df["buy_date"] < r38.WF_START].copy()
        sl_pre76 = r38._sim_20cm_score_df(sub_pre, sub_pre["orig_score"].to_numpy(float), 76.0)
        sl_pre = sl_pre76[sl_pre76["orig_score"] >= 82.0].copy()
        sl_pre["score"] = sl_pre["orig_score"].astype(float)
        sl_wf = r38._sim_20cm_score_df(df, np.where(df["buy_date"] >= r38.WF_START, sc_base, -999.0), 80.0)
        sl_wf["score"] = sl_wf["_sc_adj"].astype(float)
        sl = pd.concat([sl_pre, sl_wf], ignore_index=True)
    elif mode == "filter_puresort":
        # V23.1 Locked Spec: gate uses (sc_base + delta) >= thr; multi-stock day ranking uses pure sc_base!
        thr_vec = np.where(df["buy_date"] < r38.WF_START, 82.0, 80.0)
        elig = (sc_base + delta) >= thr_vec
        sv = np.where(elig, sc_base, -999.0)
        sl = r38._sim_20cm_score_df(df, sv, 80.0)  # >=80 since pre-WF already >=82
        sl["score"] = sl["_sc_adj"].astype(float)
    elif mode == "additive_sortnew":
        thr_vec = np.where(df["buy_date"] < r38.WF_START, 82.0, 80.0)
        sc_new = sc_base + delta
        sl = r38._sim_20cm_score_df(df, np.where(sc_new >= thr_vec, sc_new, -999.0), 80.0)
        sl["score"] = sl["_sc_adj"].astype(float)
    elif mode == "mild_floor":
        thr_vec = np.where(df["buy_date"] < r38.WF_START, 82.0, 80.0)
        elig = (sc_base >= thr_vec) & (delta >= -6.0)
        sl = r38._sim_20cm_score_df(df, np.where(elig, sc_base, -999.0), 80.0)
        sl["score"] = sl["_sc_adj"].astype(float)
    else:
        raise ValueError(mode)

    sl["tier"] = "20cm_S(>=82)"
    sl = sl[sl["buy_date"].between(cal_5y[0], cal_5y[-1])].copy()
    sl["is_untrig"] = False
    return _convert_pool_rows_v23(sl, cal_5y, "20cm")


def _sim_high_v231_pool(
    df_hi: pd.DataFrame, feat_hi: pd.DataFrame, ut_raw: pd.DataFrame, feat_ut: pd.DataFrame,
    cal_5y: list[str], fm: str, mode: str = "dual_m1bonus",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build exact V23/V23.1 high triggered pool + untriggered waits."""
    df = df_hi.copy().reset_index(drop=True)
    df["c6"] = df["code"].astype(str).str.zfill(6)
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    m_df = df[["buy_date", "c6"]].merge(
        feat_hi[["buy_date", "c6", "dual_mine_ok", "us_drop_veto", "early_launch_veto", "in_pion_sweet", "score_v231"]].drop_duplicates(["buy_date", "c6"]),
        on=["buy_date", "c6"], how="left",
    )
    df["net_ret"] = df[f"net_ret_{fm}"].astype(float)
    df["mtm_use"] = df[f"mtm_5y_{fm}"]

    sc_v21 = df["sc_v21"].to_numpy(float)
    if mode == "base":
        sc_use = sc_v21
        mask_use = None
    elif mode == "dual_m1bonus":
        sc_use = m_df["score_v231"].fillna(-999.0).to_numpy(float)
        mask_use = m_df["dual_mine_ok"].fillna(True).to_numpy(bool)
    elif mode == "early_only_m1bonus":
        ok_no_early = ~m_df["early_launch_veto"].fillna(False).to_numpy(bool)
        bonus = np.where(ok_no_early & (sc_v21 >= 88.0) & m_df["in_pion_sweet"].fillna(False).to_numpy(bool), 6.0, 0.0)
        sc_use = np.where(ok_no_early, sc_v21 + bonus, -999.0)
        mask_use = ok_no_early
    else:
        raise ValueError(mode)

    _, sl = r38.cm.sim_strategy("high", df, sc_use, mask=mask_use, wf_only=False)
    sc_col = sl["_sc_adj"].to_numpy(float) if "_sc_adj" in sl.columns else sl["orig_score"].to_numpy(float)
    sl["score"] = sc_col.astype(float)
    sl["tier"] = [tpe.assign_physical_tier("high", sc) for sc in sl["score"]]
    sl = sl[sl["buy_date"].between(cal_5y[0], cal_5y[-1])].copy()
    sl["is_untrig"] = False
    trig_dts = set(sl["buy_date"])
    p6_hi = _convert_pool_rows_v23(sl, cal_5y, "high")

    # Untriggered conditional waits for high
    sub_u = ut_raw[(ut_raw["strategy"] == "high") & (~ut_raw["buy_date"].isin(trig_dts))].copy()
    sub_u["c6"] = sub_u["code"].astype(str).str.zfill(6)
    sub_u["buy_date"] = sub_u["buy_date"].astype(str).str[:10]
    if mode != "base" and not sub_u.empty:
        mu = sub_u[["buy_date", "c6"]].merge(
            feat_ut[["buy_date", "c6", "dual_mine_ok", "early_launch_veto", "score_v231"]].drop_duplicates(["buy_date", "c6"]),
            on=["buy_date", "c6"], how="left",
        )
        ok_u = mu["dual_mine_ok"].fillna(True).to_numpy(bool) if mode == "dual_m1bonus" else (~mu["early_launch_veto"].fillna(False).to_numpy(bool))
        sub_u["score"] = np.where(ok_u, mu["score_v231"].fillna(sub_u["score"]).to_numpy(float), -999.0)
        sub_u = sub_u[sub_u["score"] >= 88.0].copy()
    else:
        sub_u = sub_u[sub_u["score"] >= 88.0].copy()

    if not sub_u.empty:
        sub_u = sub_u.sort_values(["buy_date", "score", "code"], ascending=[True, False, True]).groupby("buy_date", as_index=False).first()
        sub_u["tier"] = [tpe.assign_physical_tier("high", sc) for sc in sub_u["score"]]
        sub_u["is_untrig"] = True
        sub_u["net_ret"] = 0.0
        sub_u["mtm_use"] = [() for _ in range(len(sub_u))]
        ut_hi = _convert_pool_rows_v23(sub_u[sub_u["buy_date"].between(cal_5y[0], cal_5y[-1])], cal_5y, "high")
    else:
        ut_hi = pd.DataFrame()

    return p6_hi, ut_hi


def _build_fangong_waves_v231(
    d_e3: dict[str, Any], feat_fg: pd.DataFrame, max_dt: str, fee_rt: float,
    use_5f: bool = True,
) -> pd.DataFrame:
    """Exact mirror of `step0_prepare_ten_strategy_assets._build_fangong_waves` with optional 5-factor re-ranking."""
    w2 = pd.read_parquet(FG_DIR / "data/w2_winner_scores.parquet")
    sub = w2[(~w2["is_live_holdout"]) & (w2["p_gate"] == 0) & (w2["in_tape17"])].copy()
    sub["t0_date"] = sub["t0_date"].astype(str).str[:10]
    sub["buy_date"] = sub["buy_date"].astype(str).str[:10]
    sub["c6"] = sub["code6"].astype(str).str.zfill(6)
    sub = sub[sub["buy_date"] <= max_dt].drop_duplicates(["t0_date", "c6"]).copy()

    f_sub = feat_fg[feat_fg["in_tape17"]][["t0_date", "c6", "delta_thm"]].drop_duplicates(["t0_date", "c6"])
    sub = sub.merge(f_sub, on=["t0_date", "c6"], how="left")
    sub["delta_thm"] = sub["delta_thm"].fillna(0.0)
    sub["rk_score"] = sub["M4_PureTape_Integer"].astype(float) + (sub["delta_thm"] if use_5f else 0.0)

    dates = [str(x)[:10] for x in d_e3["dates"]]
    d2i = d_e3["d2i"]
    c2j = d_e3["c2j"]
    max_ti = d2i[max_dt] if max_dt in d2i else (len(dates) - 1)

    rows = []
    for t0 in EXPECTED_TAPE17:
        g = sub[sub["t0_date"] == t0].copy()
        if g.empty:
            continue
        bdt = str(g["buy_date"].iloc[0])
        if bdt > max_dt or bdt not in d2i:
            continue
        i1 = d2i[bdt]
        g["j"] = g["c6"].map(c2j)
        g = g[g["j"].notna()].copy()
        if g.empty:
            continue
        jj = g["j"].astype(int).to_numpy()
        ao1, pac1 = d_e3["adj_open"][i1, jj], d_e3["prev_adj_c"][i1, jj]
        ah1, al1 = d_e3["adj_high"][i1, jj], d_e3["adj_low"][i1, jj]
        op_r = ao1 / pac1 - 1.0
        is20 = d_e3["is_20_mat"][i1, jj]
        is30 = d_e3["is_30_mat"][0, jj]
        st = d_e3["is_st"][i1, jj]
        lim = np.where(is30, 0.30, np.where(is20, 0.20, np.where(st, 0.05, 0.10)))
        one_zt = (np.abs(ah1 - al1) <= np.maximum(ah1 * 1e-4, 1e-4)) & (op_r >= lim - 0.003)
        ok = d_e3["has_trade"][i1, jj] & (~st) & (~one_zt) & np.isfinite(op_r) & (op_r < lim - 0.003) & (op_r >= -0.08) & (op_r <= 0.08) & (ao1 > 0)
        g = g[ok].sort_values(["rk_score", "ticker"], ascending=[False, True], kind="mergesort").head(3)
        if g.empty:
            continue

        legs = []
        for r in g.itertuples(index=False):
            j = int(r.j)
            c6 = str(r.c6).zfill(6)
            p_in = float(d_e3["adj_open"][i1, j])
            t_tgt = min(i1 + 5, max_ti)
            ei = None
            for tk in range(t_tgt, min(t_tgt + 10, max_ti + 1)):
                if not d_e3["has_trade"][tk, j]:
                    continue
                pac_tk = float(d_e3["prev_adj_c"][tk, j])
                ac_tk = float(d_e3["adj_close"][tk, j])
                lim_tk = 0.30 if d_e3["is_30_mat"][0, j] else (0.20 if d_e3["is_20_mat"][tk, j] else (0.05 if d_e3["is_st"][tk, j] else 0.10))
                if pac_tk > 0 and ac_tk > 0 and (ac_tk / pac_tk - 1.0) > (-lim_tk + 0.0025):
                    ei = tk
                    break
            if ei is None:
                for tk in range(max_ti, i1, -1):
                    if d_e3["has_trade"][tk, j] and np.isfinite(d_e3["adj_close"][tk, j]) and d_e3["adj_close"][tk, j] > 0:
                        ei = tk
                        break
            if ei is None:
                ei = min(i1 + 1, max_ti)
            p_out = float(d_e3["adj_close"][ei, j])
            seg_px = []
            prev_p = p_in
            for tk in range(i1, ei + 1):
                cp = float(d_e3["adj_close"][tk, j]) if (tk < ei and d_e3["has_trade"][tk, j] and np.isfinite(d_e3["adj_close"][tk, j]) and d_e3["adj_close"][tk, j] > 0) else (p_out if tk == ei else prev_p)
                seg_px.append((dates[tk], cp / prev_p * ((1.0 - fee_rt) if tk == ei else 1.0)))
                prev_p = cp
            legs.append({
                "code6": c6, "name": str(r.name), "ei": int(ei), "exit_date": dates[ei],
                "exit_hhmm": 1500, "p_in": p_in, "p_out": p_out,
                "net_ret": float((p_out / p_in) * (1.0 - fee_rt) - 1.0),
                "seg_px": seg_px,
            })

        max_ei = max(lg["ei"] for lg in legs)
        k = len(legs)
        leg_curves = []
        for lg in legs:
            v_cur = 1.0 / k
            mp = {dt: m for dt, m in lg["seg_px"]}
            c_dict = {}
            for tk in range(i1, max_ei + 1):
                dt_k = dates[tk]
                if tk <= lg["ei"]:
                    v_cur *= mp.get(dt_k, 1.0)
                c_dict[dt_k] = v_cur
            leg_curves.append(c_dict)

        p_prev = 1.0
        mtm_pairs = []
        for tk in range(i1, max_ei + 1):
            dt_k = dates[tk]
            p_cur = sum(c_dict[dt_k] for c_dict in leg_curves)
            mtm_pairs.append([dt_k, p_cur / p_prev])
            p_prev = p_cur

        rows.append({
            "t0_date": t0, "buy_date": bdt, "buy_hhmm": 925,
            "exit_date": dates[max_ei], "exit_hhmm": 1500,
            "code6": "|".join(lg["code6"] for lg in legs),
            "name": "|".join(lg["name"] for lg in legs),
            "strategy": "jiushi", "tier": "jiushi",
            "score": float(g["rk_score"].mean()),
            "net_ret": float(p_prev - 1.0),
            "legs_json": json.dumps([{kk: vv for kk, vv in lg.items() if kk != "seg_px"} for lg in legs], ensure_ascii=False),
            "mtm_pairs_json": json.dumps(mtm_pairs),
        })
    return pd.DataFrame(rows)


def build_modified_v23_pools(
    v23_base: dict[str, Any], rd38: dict[str, Any], feat_dict: dict[str, pd.DataFrame],
    d_e3: dict[str, Any], mode_20: str, mode_hi: str, use_fg_5f: bool,
    fees: tuple[str, ...] = ("030", "050", "080"),
) -> dict[str, Any]:
    cal_5y = v23_base["cal_5y"]
    df20_raw = rd38["pools_ext"]["20cm"].copy()
    df20_raw["stack_c50"] = rd38["sc20_aligned"]["stack_c50_avg"]
    df20_raw = df20_raw[df20_raw["buy_date"] <= cal_5y[-1]].reset_index(drop=True)

    dfhi_raw = rd38["pools_ext"]["high"].copy()
    dfhi_raw["sc_v21"] = rd38["other5_variants"]["high"]["m1_causal_cold_drop40_t0"]["score"]
    dfhi_raw = dfhi_raw[dfhi_raw["buy_date"] <= cal_5y[-1]].reset_index(drop=True)
    ut_raw = rd38["ut_full_raw"][rd38["ut_full_raw"]["buy_date"] <= cal_5y[-1]].reset_index(drop=True)

    pools_by_fee = {}
    for fm in fees:
        b_blk = v23_base["pools_by_fee"][fm]
        p6_keep = b_blk["pool6"][~b_blk["pool6"]["strategy"].isin(["20cm", "high"])].copy()
        ut_keep = b_blk["ut_df"][~b_blk["ut_df"]["strategy"].isin(["high"])].copy()

        p6_20 = _sim_20cm_v231_pool(df20_raw, feat_dict["20cm"], cal_5y, fm, mode=mode_20)
        p6_hi, ut_hi = _sim_high_v231_pool(dfhi_raw, feat_dict["high"], ut_raw, feat_dict["ut_high"], cal_5y, fm, mode=mode_hi)
        fg_df = _build_fangong_waves_v231(d_e3, feat_dict["fangong"], cal_5y[-1], float(fm) / 10000.0, use_5f=use_fg_5f)

        pools_by_fee[fm] = {
            "pool6": pd.concat([p6_keep, p6_20, p6_hi], ignore_index=True),
            "ut_df": pd.concat([ut_keep, ut_hi], ignore_index=True) if not ut_hi.empty else ut_keep,
            "ep45": b_blk["ep45"].copy(),
            "fangong": fg_df,
        }
    return {"cal_5y": cal_5y, "pools_by_fee": pools_by_fee}


def summarize_fusion(
    sr: dict[str, Any], cal_5y_arr: np.ndarray, c300: np.ndarray, c1k: np.ndarray,
    dr_v230: np.ndarray,
) -> dict[str, Any]:
    wins = {}
    for wn, lo, hi, ex9 in FUSION_WINS:
        m = met.eval_window_metrics(
            sr["dr"], cal_5y_arr, c300, c1k, sr["trades_df"], lo, hi, ex924=ex9,
            dr_v23=dr_v230, hold_mask=sr["hold_mask"], trade_segs=sr["trade_segs"],
        )
        mw = (cal_5y_arr >= lo) & (cal_5y_arr <= hi)
        if ex9:
            mw &= ~((cal_5y_arr >= "2024-09-24") & (cal_5y_arr <= "2024-10-10"))
        pm = met.paired_perm_test(sr["dr"][mw], dr_v230[mw], n_perm=1000)
        wins[wn] = {**m, "paired_t_v230": pm["paired_t"], "perm_p_1s_v230": pm["perm_p_1sided"]}

    tdf = sr["trades_df"]
    strat_bd = {}
    for st_k, grp in tdf.groupby("strategy", sort=True):
        r = grp["net_ret"].to_numpy(float)
        strat_bd[str(st_k)] = {
            "n": int(len(r)), "wr_pct": round(float((r > 0).mean() * 100.0), 2),
            "mean_pct": round(float(r.mean() * 100.0), 2),
            "comp_mult": round(float(np.prod(1.0 + r)), 4),
        }
    return {"windows": wins, "by_strategy": strat_bd, "n_swaps": len(sr["swaps"])}


def main() -> None:
    t0 = time.time()
    print("[Step 4.0] Loading caches (V23 pools, px_compact, rd38, PIT features)...", flush=True)
    px = pickle.load(open(TEN_CACHE / "px_compact_full.pkl", "rb"))
    v23_base = pickle.load(open(TEN_CACHE / "v23_pools_full.pkl", "rb"))
    rd38 = pickle.load(open(RD038_DIR / "_cache/rd038_master_cache.pkl", "rb"))
    feat_full = pickle.load(open(CACHE_DIR / "pit_features_full.pkl", "rb"))

    cal_5y = v23_base["cal_5y"]
    cal_5y_arr = np.array(cal_5y, dtype="<U10")
    bench5 = pd.read_parquet(V23_CACHE_DIR / "cal_benchmarks.parquet")
    c300 = bench5["csi300_cc_ret"].fillna(0.0).to_numpy(np.float64)
    c1k = bench5["csi1000_cc_ret"].fillna(0.0).to_numpy(np.float64)
    dr_v23_ref = np.load(V23_CACHE_DIR / "dr_v23.npy")

    d_full = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    extra_codes = set(px["codes"]) | set(feat_full["fangong"]["c6"]) | set(feat_full["20cm"]["c6"]) | set(feat_full["high"]["c6"]) | set(feat_full["ut_high"]["c6"])
    px = s0_ten._build_compact_px(d_full, extra_codes, "2020-08-24", "2026-12-01")

    # 1. Exact V23.0 baseline parity check
    sr_v230 = sim.run_ten_strategy_single_slot(cal_5y, px, v23_base, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    ref_diff = float(np.max(np.abs(sr_v230["dr"] - dr_v23_ref)))
    assert len(sr_v230["trades_df"]) == 282 and ref_diff < 1e-6, f"V23.0 mismatch: {len(sr_v230['trades_df'])}, {ref_diff}"
    print(f"  [PARITY PASS] V23.0 Baseline: n={len(sr_v230['trades_df'])}, max_diff vs SSOT={ref_diff:.2e}", flush=True)

    # Also verify reconstructing fangong(use_5f=False) reproduces V23.0 identically
    vp_re = build_modified_v23_pools(v23_base, rd38, feat_full, d_full, mode_20="base", mode_hi="base", use_fg_5f=False, fees=("030",))
    sr_re = sim.run_ten_strategy_single_slot(cal_5y, px, vp_re, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    assert float(np.max(np.abs(sr_re["dr"] - dr_v23_ref))) < 1e-6, "Reconstructed V23.0 drift!"
    print(f"  [PARITY PASS] Reconstructed V23.0 (base modes) vs SSOT: max_diff={float(np.max(np.abs(sr_re['dr']-dr_v23_ref))):.2e}", flush=True)

    # 2. Run Ablations & V23.1 Full
    configs = [
        ("V23_0_Base", "base", "base", False),
        ("Swap_20cm_Only", "filter_puresort", "base", False),
        ("Swap_Fangong_Only", "base", "base", True),
        ("Swap_High_Only", "base", "dual_m1bonus", False),
        ("V23_1_Full", "filter_puresort", "dual_m1bonus", True),
        ("Sens_V23_1_20cmMildFloor", "mild_floor", "dual_m1bonus", True),
        ("Sens_V23_1_20cmAddSort", "additive_sortnew", "dual_m1bonus", True),
        ("Sens_V23_1_HighNoUSVeto", "filter_puresort", "early_only_m1bonus", True),
    ]

    print("\n================ V23.0 -> V23.1 SINGLE-SLOT FUSION (30bps) ================", flush=True)
    comp_rows: dict[str, Any] = {}
    trades_cache: dict[str, pd.DataFrame] = {}
    pools_v231_full = None

    for cid, m20, mhi, ufg in configs:
        fees_use = ("030", "050", "080") if cid in ("V23_0_Base", "V23_1_Full") else ("030",)
        vp_c = v23_base if cid == "V23_0_Base" else build_modified_v23_pools(v23_base, rd38, feat_full, d_full, mode_20=m20, mode_hi=mhi, use_fg_5f=ufg, fees=fees_use)
        if cid == "V23_1_Full":
            pools_v231_full = vp_c
        sr = sim.run_ten_strategy_single_slot(cal_5y, px, vp_c, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
        t0_viol = int((sr["trades_df"]["exit_date"] <= sr["trades_df"]["buy_date"]).sum())
        assert t0_viol == 0, f"T+0 violation in {cid}"
        sm = summarize_fusion(sr, cal_5y_arr, c300, c1k, dr_v23_ref)
        comp_rows[cid] = sm
        trades_cache[cid] = sr["trades_df"]

        w5 = sm["windows"]["FULL_5Y"]; wi = sm["windows"]["IS_21_24"]; wo = sm["windows"]["OOS_25_26"]; wv = sm["windows"]["VAULT_25H2_26"]; w6 = sm["windows"]["Y2026"]
        print(
            f"  {cid:24s} | 5Y:n={w5['n']:3d} wr={w5['wr_pct']:5.1f}% nav={w5['nav']:8.1f}x ex3={w5['ex3_mult']:7.1f}x mdd={w5['mdd_pct']:4.1f}% sh={w5['sharpe']:4.2f} cal={w5['calmar']:5.2f} p={w5['perm_p_1s_v230']:.3f}"
            f" | IS:{wi['nav']:6.1f}x | OOS:{wo['nav']:5.2f}x(sh={wo['sharpe']:4.2f},mdd={wo['mdd_pct']:4.1f}%) | VLT:{wv['nav']:5.2f}x | 26:{w6['nav']:4.2f}x"
        )

    # 3. 30 / 50 / 80 bps Slippage Stress on V23.0 vs V23.1 Full
    print("\n================ SLIPPAGE STRESS (30 / 50 / 80 bps) ================", flush=True)
    slip_table = []
    for fm, ex_sw in [("030", 0.0), ("050", 0.0), ("080", 0.0), ("050", 20.0), ("080", 30.0)]:
        lbl_f = f"{fm}bps(+swap{int(ex_sw)})" if ex_sw > 0 else f"{fm}bps"
        sr_b = sim.run_ten_strategy_single_slot(cal_5y, px, v23_base, allowed_v23=set(sim.V23_STRATS), v23_fee_mode=fm, preempt_extra_bps=ex_sw)
        sr_n = sim.run_ten_strategy_single_slot(cal_5y, px, pools_v231_full, allowed_v23=set(sim.V23_STRATS), v23_fee_mode=fm, preempt_extra_bps=ex_sw)
        mb = summarize_fusion(sr_b, cal_5y_arr, c300, c1k, sr_b["dr"])
        mn = summarize_fusion(sr_n, cal_5y_arr, c300, c1k, sr_b["dr"])
        slip_table.append({
            "fee": lbl_f,
            "v230_5y": mb["windows"]["FULL_5Y"]["nav"], "v231_5y": mn["windows"]["FULL_5Y"]["nav"],
            "v230_sh": mb["windows"]["FULL_5Y"]["sharpe"], "v231_sh": mn["windows"]["FULL_5Y"]["sharpe"],
            "v230_mdd": mb["windows"]["FULL_5Y"]["mdd_pct"], "v231_mdd": mn["windows"]["FULL_5Y"]["mdd_pct"],
            "v230_oos": mb["windows"]["OOS_25_26"]["nav"], "v231_oos": mn["windows"]["OOS_25_26"]["nav"],
            "v230_26": mb["windows"]["Y2026"]["nav"], "v231_26": mn["windows"]["Y2026"]["nav"],
            "perm_p_5y": mn["windows"]["FULL_5Y"]["perm_p_1s_v230"],
        })
    print(pd.DataFrame(slip_table).to_string(index=False))

    # 4. Physical 2024-12-31 Truncation Zero-Drift Proof for V23.1 Full
    print("\n================ PHYSICAL 2024-12-31 FUSION TRUNCATION PROOF ================", flush=True)
    import step2_truncation_proof as v22_trunc
    import _v22_engine as v22

    px_tr = pickle.load(open(TEN_CACHE / "px_compact_trunc2024.pkl", "rb"))
    v23_tr = pickle.load(open(TEN_CACHE / "v23_pools_trunc2024.pkl", "rb"))
    feat_tr = pickle.load(open(CACHE_DIR / "pit_features_trunc2024.pkl", "rb"))
    d_tr = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2024-12-31", use_cache=True)
    extra_codes_tr = set(px_tr["codes"]) | set(feat_tr["fangong"]["c6"]) | set(feat_tr["20cm"]["c6"]) | set(feat_tr["high"]["c6"]) | set(feat_tr["ut_high"]["c6"])
    px_tr = s0_ten._build_compact_px(d_tr, extra_codes_tr, "2020-08-24", "2024-12-31")
    cb_tr = v22_trunc.build_trunc_master_cache(rd38)
    # Match m1_causal_cold_drop40_t0 as sc_v21 inside pools_ext["high"]
    rd38_tr = {
        **cb_tr,
        "cal_5y": v23_tr["cal_5y"],
    }
    vp_231_tr = build_modified_v23_pools(v23_tr, rd38_tr, feat_tr, d_tr, mode_20="filter_puresort", mode_hi="dual_m1bonus", use_fg_5f=True, fees=("030",))
    cal_tr = v23_tr["cal_5y"]
    sr_tr = sim.run_ten_strategy_single_slot(cal_tr, px_tr, vp_231_tr, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    sr_fl = sim.run_ten_strategy_single_slot(cal_5y, px, pools_v231_full, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")

    safe_dt = "2024-12-16"
    safe_idx = cal_tr.index(safe_dt)
    max_dr_diff = float(np.max(np.abs(sr_fl["dr"][: safe_idx + 1] - sr_tr["dr"][: safe_idx + 1])))
    f_trd = sr_fl["trades_df"][sr_fl["trades_df"]["exit_date"] <= safe_dt].sort_values(["buy_date", "code6", "strategy"]).reset_index(drop=True)
    t_trd = sr_tr["trades_df"][sr_tr["trades_df"]["exit_date"] <= safe_dt].sort_values(["buy_date", "code6", "strategy"]).reset_index(drop=True)
    assert len(f_trd) == len(t_trd), f"Trunc trade count mismatch {len(f_trd)} vs {len(t_trd)}"
    max_tr_diff = float(np.max(np.abs(f_trd["net_ret"].to_numpy() - t_trd["net_ret"].to_numpy())))
    assert max_dr_diff == 0.0 and max_tr_diff == 0.0, f"Fusion trunc diff: dr={max_dr_diff}, tr={max_tr_diff}"
    print(f"  [TRUNC PASS] V23.1 Full <= 2024-12-16: n_closed={len(t_trd)}, max_dr_diff={max_dr_diff:.1f}, max_tr_diff={max_tr_diff:.1f}", flush=True)

    # 5. Preemption / Crowding Audit (V23.0 vs V23.1 Full)
    print("\n================ CROWDING & TRADE DIFF AUDIT (V23.0 vs V23.1) ================", flush=True)
    t0_df = trades_cache["V23_0_Base"].copy()
    t1_df = trades_cache["V23_1_Full"].copy()
    print("  Per-strategy comparison (V23.0 Base vs V23.1 Full):")
    all_st = sorted(set(t0_df["strategy"]) | set(t1_df["strategy"]))
    for s in all_st:
        b = comp_rows["V23_0_Base"]["by_strategy"].get(s, {"n": 0, "wr_pct": 0, "mean_pct": 0, "comp_mult": 1})
        n = comp_rows["V23_1_Full"]["by_strategy"].get(s, {"n": 0, "wr_pct": 0, "mean_pct": 0, "comp_mult": 1})
        print(f"    {s:7s}: Base n={b['n']:3d} wr={b['wr_pct']:5.1f}% mean={b['mean_pct']:+5.2f}% mult={b['comp_mult']:6.2f}x  -->  V23.1 n={n['n']:3d} wr={n['wr_pct']:5.1f}% mean={n['mean_pct']:+5.2f}% mult={n['comp_mult']:6.2f}x")

    k0 = {(r.buy_date, r.strategy, r.code6): r for r in t0_df.itertuples(index=False)}
    k1 = {(r.buy_date, r.strategy, r.code6): r for r in t1_df.itertuples(index=False)}
    only0 = sorted(set(k0) - set(k1))
    only1 = sorted(set(k1) - set(k0))
    common_ret_chg = [(k, k0[k].net_ret, k1[k].net_ret) for k in sorted(set(k0) & set(k1)) if abs(k0[k].net_ret - k1[k].net_ret) > 1e-6]

    print(f"  Trades ONLY in V23.0 ({len(only0)}) | ONLY in V23.1 ({len(only1)}) | Changed ret on common key ({len(common_ret_chg)}):")
    for k in only0:
        r = k0[k]
        print(f"    [-] {r.buy_date}..{r.exit_date} {r.strategy:6s} {r.code6} {r.name:8s} sc={r.score:5.1f} ret={r.net_ret*100:+6.2f}%")
    for k in only1:
        r = k1[k]
        print(f"    [+] {r.buy_date}..{r.exit_date} {r.strategy:6s} {r.code6} {r.name:8s} sc={r.score:5.1f} ret={r.net_ret*100:+6.2f}%")
    for k, r0, r1 in common_ret_chg:
        print(f"    [~] {k[0]} {k[1]:6s} {k[2]}: {r0*100:+6.2f}% -> {r1*100:+6.2f}%")

    # Save JSON summary
    out_obj = {
        "configs": comp_rows,
        "slippage_stress": slip_table,
        "truncation_proof": {"cutoff": "2024-12-31", "safe_horizon": safe_dt, "n_closed": len(t_trd), "max_dr_diff": max_dr_diff, "max_tr_diff": max_tr_diff, "pass": True},
        "trade_diff": {
            "only_v230": [{"buy_date": k[0], "strategy": k[1], "code6": k[2], "name": k0[k].name, "net_ret": round(float(k0[k].net_ret), 6)} for k in only0],
            "only_v231": [{"buy_date": k[0], "strategy": k[1], "code6": k[2], "name": k1[k].name, "net_ret": round(float(k1[k].net_ret), 6)} for k in only1],
            "ret_changed": [{"buy_date": k[0], "strategy": k[1], "code6": k[2], "ret_v230": round(float(r0), 6), "ret_v231": round(float(r1), 6)} for k, r0, r1 in common_ret_chg],
        },
    }
    (OUT_DIR / "step4_v231_fusion_summary.json").write_text(
        json.dumps(met.sanitize_json(out_obj), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[Step 4 COMPLETE in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()
