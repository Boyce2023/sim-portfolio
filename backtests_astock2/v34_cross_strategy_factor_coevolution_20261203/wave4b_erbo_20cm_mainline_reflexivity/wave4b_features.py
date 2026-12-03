#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
wave4b_features.py — Read-Only Shared Feature Store Attachment for Wave 4B.
Strictly joins:
  - Table 2: sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet (SW2 + SUB_THEME dual layer)
  - Table 1: sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet (whitelisted non-financial cols only)
Computes strictly causal (<= sig_date) quadrant transitions, spiral break recoveries, dual-layer scissors,
and market rotation regimes.
Memory-safe: streams Table 1 via pyarrow iter_batches with system memory pool so Peak RSS stays < 1200 MB.
Hard bans:
  - Zero yfinance (D12).
  - Zero 7 forward label columns (`fwd_*`) ever retained or referenced.
  - Zero financial/valuation/earnings-forecast fields (fund_cnt / top50_pm_cnt whitelisted).
"""
from __future__ import annotations

import gc
import os
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
FS_DIR = SIM_DIR / "data/feature_store"
RES_DIR = SIM_DIR / "backtests_astock/rd_money_info_mainline_resonance_20261203"
RES_CACHE = RES_DIR / "_cache"

FORBIDDEN_FWD_COLS = (
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
)

# Strictly whitelisted non-financial columns from Table 1 (stock_flow_chip_pit.parquet)
SFC_WHITELIST_COLS = [
    "date", "code6", "mkt", "is_st", "listed_days",
    "amt_yi", "turn_pct", "float_mv_yi", "lock_top10_pct", "real_free_mcap_yi",
    "ret_5d", "ret_10d", "ret_20d", "ret_60d",
    "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60",
    "turn_20d_mean", "amt_20d_mean",
    "is_zt", "is_yizi", "streak", "zt_cnt_20d", "zt_cnt_60d",
    "seal_ratio", "first_seal_hhmm", "reopen_cnt",
    "lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi",
    "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
    "margin_elig", "rzye_yi", "rzmre_yi", "rzjme_yi", "rz_amt_share",
    "fund_cnt", "fund_cnt_qoq", "fund_hold_pct_float", "top50_pm_cnt",
]

# Atomic + composite numeric columns from Table 2 (mainline_reflexivity_pit.parquet)
MR_NUMERIC_COLS = [
    "n_const", "amt_yi", "amt_share", "amt_surge_20d",
    "F_amt_share_1d_chg", "F_amt_share_2d_chg",
    "F_up_dn_spread_yi", "F_up_dn_spread_ratio", "F_up_dn_spread_ratio_2d", "F_up_dn_spread_2d_bps",
    "F_rel_spread_ratio", "F_rel_spread_ratio_2d",
    "F_big_core_up", "F_big_core_up5", "F_big_core_dn", "F_big_core_net", "F_big_core_up_2d",
    "F_zt_1d", "F_zt_breadth_2d", "F_20cm_elastic_cnt_2d",
    "F_early_seal_cnt_2d", "F_early_seal_ratio_2d", "F_consec_zt_2d",
    "F_lhb_inst_cnt_2d", "F_lhb_inst_net_2d_yi",
    "F_beacon_20cm_08_cnt_2d", "F_beacon_20cm_05_cnt_2d", "F_beacon_20cm_08_net_2d_yi",
    "margin_avail_flag", "F_margin_net_2d_chg",
    "F_rel_strength_1d", "F_rel_strength_2d",
    "ex_5d_prior", "ex_10d_prior", "theme_r1", "theme_rel_5d", "theme_rel_10d",
    "other_top1_r1", "other_top1_zt_amt_share", "other_top1_yizi_amt_share",
    "ext_zt_amt_share", "ext_yizi_amt_share", "ext_yizi_cnt",
    "flash_avail_flag", "flash_cnt_1d", "F_flash_1d_z60", "F_news_delta_5d", "F_news_delta_7d",
    "F_ir_cnt_5d", "F_ir_z60", "F_broker_z60",
    "us_ret_1d", "F_us_decouple_signal", "F_reg_suppression_5d", "F_rotation_velocity",
    "F_catalyst_waves_10d", "F_news_to_flow_spiral", "F_spiral_break_alert",
    "F_diffusion_new_5d", "F_diffusion_relay_5d",
    "rk_amt_sh_2d_chg", "rk_spread_2d", "rk_rel_2d", "rk_rot_vel",
    "score_track1_info", "score_track2_money", "score_money_no_beacon",
    "score_track3_static", "score_track4_reflex", "score_t4_no_beacon", "score_t4_no_brk_pen",
]

DYN_COLS = [
    "tr_q2_to_q1_1d", "tr_q2_to_q1_2d", "tr_q1_to_q34", "tr_q034_to_q2",
    "q1_streak", "q1_days_10d", "q2_days_10d", "q3_days_10d",
    "brk_3d", "brk_recov", "t4_slope_3d", "t2_slope_3d", "bcn08_5d_sum",
]

QUAD_MAP = {
    "Q0_Neutral": 0,
    "Q1_Resonance": 1,
    "Q2_StealthFlow": 2,
    "Q3_EmptyNoise": 3,
    "Q4_BleedSource": 4,
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _load_mainline_panel(cutoff: str) -> pd.DataFrame:
    """Load strictly PIT mainline_reflexivity_pit panel <= cutoff, drop all 7 forward cols."""
    if cutoff == "2024-12-31":
        if str(RES_DIR) not in sys.path:
            sys.path.insert(0, str(RES_DIR))
        import step2_scorecard_and_ablation as s2  # noqa: E402
        p_tr = pd.read_parquet(RES_CACHE / "panel_pit_trunc2024.parquet")
        df = s2.score_panel_all_tracks(p_tr)
    else:
        df = pd.read_parquet(FS_DIR / "mainline_reflexivity_pit.parquet")
    drop_f = [c for c in FORBIDDEN_FWD_COLS if c in df.columns]
    if drop_f:
        df = df.drop(columns=drop_f)
    df = df[df["trade_date"].astype(str) <= cutoff].copy()
    for c in FORBIDDEN_FWD_COLS:
        assert c not in df.columns, f"FORBIDDEN FORWARD COL PRESENT: {c}"
    return df


def _add_causal_panel_dynamics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly backward-looking transitions, streaks, slopes, and daily market regime."""
    df = df.sort_values(["theme_layer", "theme_id", "trade_date"]).reset_index(drop=True)
    df["quad_id"] = df["quadrant"].map(QUAD_MAP).fillna(0).astype(np.int8)

    g = df.groupby(["theme_layer", "theme_id"], sort=False)
    pq1 = g["quad_id"].shift(1).fillna(0).astype(np.int8)
    pq2 = g["quad_id"].shift(2).fillna(0).astype(np.int8)
    q_cur = df["quad_id"]

    df["tr_q2_to_q1_1d"] = ((pq1 == 2) & (q_cur == 1)).astype(np.float32)
    df["tr_q2_to_q1_2d"] = (((pq1 == 2) | (pq2 == 2)) & (q_cur == 1)).astype(np.float32)
    df["tr_q1_to_q34"] = ((pq1 == 1) & (q_cur.isin([3, 4]))).astype(np.float32)
    df["tr_q034_to_q2"] = ((pq1.isin([0, 3, 4])) & (q_cur == 2)).astype(np.float32)

    is_q1 = (q_cur == 1).to_numpy(np.int8)
    grp_codes = (
        df["theme_layer"].astype(str) + "|" + df["theme_id"].astype(str)
    ).to_numpy()
    streaks = np.zeros(len(df), dtype=np.float32)
    cur_s = 0
    prev_grp = ""
    for i in range(len(df)):
        gc_i = grp_codes[i]
        if gc_i != prev_grp:
            cur_s = 0
            prev_grp = gc_i
        if is_q1[i] == 1:
            cur_s += 1
        else:
            cur_s = 0
        streaks[i] = float(cur_s)
    df["q1_streak"] = streaks

    df["q1_days_10d"] = g["quad_id"].transform(
        lambda s: (s == 1).astype(np.float32).rolling(10, min_periods=1).sum()
    ).astype(np.float32)
    df["q2_days_10d"] = g["quad_id"].transform(
        lambda s: (s == 2).astype(np.float32).rolling(10, min_periods=1).sum()
    ).astype(np.float32)
    df["q3_days_10d"] = g["quad_id"].transform(
        lambda s: (s == 3).astype(np.float32).rolling(10, min_periods=1).sum()
    ).astype(np.float32)

    brk = df["F_spiral_break_alert"].fillna(0.0)
    pbrk1 = g["F_spiral_break_alert"].shift(1).fillna(0.0)
    pbrk2 = g["F_spiral_break_alert"].shift(2).fillna(0.0)
    df["brk_3d"] = g["F_spiral_break_alert"].transform(
        lambda s: s.fillna(0.0).rolling(3, min_periods=1).max()
    ).astype(np.float32)
    df["brk_recov"] = ((brk < 0.5) & ((pbrk1 > 0.5) | (pbrk2 > 0.5)) & (q_cur.isin([1, 2]))).astype(np.float32)

    df["t4_slope_3d"] = (
        df["score_track4_reflex"] - g["score_track4_reflex"].shift(3).fillna(df["score_track4_reflex"])
    ).astype(np.float32)
    df["t2_slope_3d"] = (
        df["score_track2_money"] - g["score_track2_money"].shift(3).fillna(df["score_track2_money"])
    ).astype(np.float32)
    df["bcn08_5d_sum"] = g["F_beacon_20cm_08_cnt_2d"].transform(
        lambda s: s.fillna(0.0).rolling(5, min_periods=1).sum()
    ).astype(np.float32)

    sub_df = df[(df["theme_layer"] == "SUB_THEME") & (df["n_const"] >= 5)]
    reg = sub_df.groupby("trade_date", as_index=False).agg(
        mkt_amt_yi=("mkt_amt_yi", "first"),
        mkt_rot_vel_std=("F_rotation_velocity", "std"),
        mkt_q1_cnt=("quad_id", lambda s: int((s == 1).sum())),
        mkt_q2_cnt=("quad_id", lambda s: int((s == 2).sum())),
        mkt_q3_cnt=("quad_id", lambda s: int((s == 3).sum())),
        mkt_brk_cnt=("F_spiral_break_alert", lambda s: int((s > 0.5).sum())),
        mkt_bcn08_tot=("F_beacon_20cm_08_cnt_2d", "sum"),
        mkt_t4_top5_mean=("score_track4_reflex", lambda s: float(np.mean(np.sort(s.to_numpy())[-5:]))),
    ).sort_values("trade_date").reset_index(drop=True)
    ma20 = reg["mkt_amt_yi"].rolling(20, min_periods=5).mean()
    reg["mkt_amt_ratio_20d"] = (reg["mkt_amt_yi"] / np.maximum(ma20, 1.0)).astype(np.float32)
    reg["mkt_rot_vel_std"] = reg["mkt_rot_vel_std"].fillna(0.0).astype(np.float32)
    return df, reg


def _stream_sfc_for_keys(
    keys_df: pd.DataFrame,
    eff_max: str,
    cols: list[str],
    cal: list[str],
) -> pd.DataFrame:
    """Memory-safe streaming read of Table 1 keeping Peak RSS minimal."""
    need_codes_sorted = sorted(keys_df["code6"].unique())
    code_to_li = {c: i for i, c in enumerate(need_codes_sorted)}
    cal_sub = [d for d in cal if d <= eff_max]
    d2ti = {d: i for i, d in enumerate(cal_sub)}
    T_s = len(cal_sub)
    M_s = len(need_codes_sorted)

    # 1) Rolling 5d/20d inst & LHB count on compact (T_s, M_s) float32 matrices (~25 MB)
    mat_inst = np.zeros((T_s, M_s), dtype=np.float32)
    mat_lhb = np.zeros((T_s, M_s), dtype=np.float32)
    pf = pq.ParquetFile(FS_DIR / "stock_flow_chip_pit.parquet")
    for batch in pf.iter_batches(batch_size=100_000, columns=["date", "code6", "lhb_listed", "lhb_inst_net_yi"]):
        b_filt = batch.filter(pc.less_equal(batch.column(0), eff_max))
        if b_filt.num_rows == 0:
            continue
        d_col = b_filt.column(0).to_pylist()
        c_col = b_filt.column(1).to_pylist()
        lhb_col = b_filt.column(2).to_numpy(zero_copy_only=False)
        inst_col = b_filt.column(3).to_numpy(zero_copy_only=False)
        for idx in range(len(d_col)):
            ci = code_to_li.get(c_col[idx], -1)
            if ci < 0:
                continue
            ti = d2ti.get(d_col[idx], -1)
            if ti < 0:
                continue
            if lhb_col[idx]:
                mat_lhb[ti, ci] = 1.0
            v = inst_col[idx]
            if v == v:
                mat_inst[ti, ci] = float(v)
        del b_filt, d_col, c_col, lhb_col, inst_col

    def _roll_sum_axis0(m: np.ndarray, w: int) -> np.ndarray:
        cs = np.vstack([np.zeros((1, m.shape[1]), dtype=np.float64), np.cumsum(m, axis=0, dtype=np.float64)])
        hi = np.arange(1, m.shape[0] + 1)
        lo = np.maximum(0, hi - w)
        return (cs[hi] - cs[lo]).astype(np.float32)

    r5_inst = _roll_sum_axis0(mat_inst, 5)
    r20_inst = _roll_sum_axis0(mat_inst, 20)
    r5_lhb = _roll_sum_axis0(mat_lhb, 5)
    del mat_inst, mat_lhb

    key_ti = keys_df["date"].map(d2ti).fillna(-1).astype(int).to_numpy()
    key_ci = keys_df["code6"].map(code_to_li).fillna(-1).astype(int).to_numpy()
    valid_k = (key_ti >= 0) & (key_ci >= 0)
    roll_out = pd.DataFrame({
        "stk_inst_5d_yi": np.where(valid_k, r5_inst[np.maximum(key_ti, 0), np.maximum(key_ci, 0)], 0.0).astype(np.float32),
        "stk_inst_20d_yi": np.where(valid_k, r20_inst[np.maximum(key_ti, 0), np.maximum(key_ci, 0)], 0.0).astype(np.float32),
        "stk_lhb_5d_cnt": np.where(valid_k, r5_lhb[np.maximum(key_ti, 0), np.maximum(key_ci, 0)], 0.0).astype(np.float32),
    })
    del r5_inst, r20_inst, r5_lhb

    # 2) Exact (date, code6) point-lookup reading row-group by row-group in small col chunks
    need_pairs: dict[tuple[str, str], int] = {}
    uniq_keys = keys_df.drop_duplicates().reset_index(drop=True)
    for idx_u, (dt_u, c6_u) in enumerate(zip(uniq_keys["date"].tolist(), uniq_keys["code6"].tolist())):
        need_pairs[(dt_u, c6_u)] = idx_u
    need_dates_pa = pa.array(sorted(uniq_keys["date"].unique()))
    need_codes_pa = pa.array(need_codes_sorted)

    val_cols = [c for c in cols if c not in ("date", "code6", "mkt")]
    n_u = len(uniq_keys)
    col_arrays: dict[str, np.ndarray] = {c: np.full(n_u, np.nan, dtype=np.float32) for c in val_cols}

    # Read 14 value columns per chunk so ZSTD row-group decompression never spikes RSS
    for rg_i in range(pf.num_row_groups):
        rg_keys = pf.read_row_group(rg_i, columns=["date", "code6"])
        m_rg = pc.and_(
            pc.less_equal(rg_keys.column(0), eff_max),
            pc.and_(pc.is_in(rg_keys.column(0), value_set=need_dates_pa), pc.is_in(rg_keys.column(1), value_set=need_codes_pa)),
        )
        idx_cand = np.flatnonzero(m_rg.to_numpy(zero_copy_only=False))
        if len(idx_cand) == 0:
            del rg_keys, m_rg
            continue
        d_sub = rg_keys.column(0).take(idx_cand).to_pylist()
        c_sub = rg_keys.column(1).take(idx_cand).to_pylist()
        del rg_keys, m_rg
        hit_pos = []
        hit_u = []
        for k_pos, (dt_b, c6_b) in enumerate(zip(d_sub, c_sub)):
            ui = need_pairs.get((dt_b, c6_b), -1)
            if ui >= 0:
                hit_pos.append(int(idx_cand[k_pos]))
                hit_u.append(ui)
        del d_sub, c_sub, idx_cand
        if not hit_pos:
            continue
        hp_arr = np.asarray(hit_pos, dtype=np.int32)
        hu_arr = np.asarray(hit_u, dtype=np.int32)
        for c0 in range(0, len(val_cols), 14):
            sub_cols = val_cols[c0 : c0 + 14]
            tbl_c = pf.read_row_group(rg_i, columns=sub_cols)
            for ci_col, cn in enumerate(sub_cols):
                arr = tbl_c.column(ci_col).take(hp_arr).to_numpy(zero_copy_only=False)
                col_arrays[cn][hu_arr] = arr.astype(np.float32)
            del tbl_c
        pa.default_memory_pool().release_unused()

    gc.collect()
    uniq_map_idx = np.array([need_pairs[(dt_k, c6_k)] for dt_k, c6_k in zip(keys_df["date"].tolist(), keys_df["code6"].tolist())], dtype=np.int32)
    out_df = pd.DataFrame({f"sfc_{cn}": col_arrays[cn][uniq_map_idx] for cn in val_cols})
    out_df = pd.concat([out_df, roll_out], axis=1)
    return out_df


class Wave4BFeatureContext:
    """Fast PIT Feature Context for Table 2 (SW2 + SUB_THEME) and Table 1 (stock_flow_chip_pit)."""

    def __init__(self, cutoff: str = "2026-12-02", max_date_load: str | None = None) -> None:
        self.cutoff = cutoff
        eff_max = max_date_load if (max_date_load is not None and max_date_load < cutoff) else cutoff
        tag = "20241231" if cutoff == "2024-12-31" else "20261202"
        npz = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
        self.cal = list(npz["cal"])
        self.d2i = {d: i for i, d in enumerate(self.cal)}
        self.codes = list(npz["codes"])
        self.c2j = {c: j for j, c in enumerate(self.codes)}
        self.sw2_list = list(npz["sw2_list"])
        self.sub_ids = list(npz["sub_ids"])
        self.stock_sw2 = np.array(npz["stock_sw2"], copy=True)
        self.sub_mask = np.array(npz["sub_mask"], copy=True)

        df_mr = _load_mainline_panel(eff_max)
        df_mr, reg_df = _add_causal_panel_dynamics(df_mr)

        self.all_mr_cols = MR_NUMERIC_COLS + DYN_COLS
        self.col_to_idx = {c: i for i, c in enumerate(self.all_mr_cols)}
        T_cal = len(self.cal)
        K_sw2 = len(self.sw2_list)
        K_sub = len(self.sub_ids)
        C_num = len(self.all_mr_cols)

        sw2_to_idx = {s: i for i, s in enumerate(self.sw2_list)}
        sub_to_idx = {s: i for i, s in enumerate(self.sub_ids)}
        self.sw2_mat = np.full((T_cal, K_sw2, C_num), np.nan, dtype=np.float32)
        self.sw2_quad = np.zeros((T_cal, K_sw2), dtype=np.int8)
        self.sub_mat = np.full((T_cal, K_sub, C_num), np.nan, dtype=np.float32)
        self.sub_quad = np.zeros((T_cal, K_sub), dtype=np.int8)

        df_mr["ti"] = df_mr["trade_date"].map(self.d2i).fillna(-1).astype(int)
        for layer, tmap, mat, qmat in [
            ("SW2", sw2_to_idx, self.sw2_mat, self.sw2_quad),
            ("SUB_THEME", sub_to_idx, self.sub_mat, self.sub_quad),
        ]:
            d = df_mr[(df_mr["theme_layer"] == layer) & (df_mr["ti"] >= 0)].copy()
            d["ki"] = d["theme_id"].map(tmap).fillna(-1).astype(int)
            d = d[d["ki"] >= 0]
            mat[d["ti"].to_numpy(), d["ki"].to_numpy()] = d[self.all_mr_cols].to_numpy(np.float32)
            qmat[d["ti"].to_numpy(), d["ki"].to_numpy()] = d["quad_id"].to_numpy(np.int8)

        self.reg_df = reg_df.set_index("trade_date")
        self.eff_max = eff_max
        del df_mr, npz
        pa.default_memory_pool().release_unused()
        gc.collect()

    def attach_to_pool(
        self,
        df_pool: pd.DataFrame,
        include_sfc: bool = True,
        sfc_cols: list[str] | None = None,
    ) -> pd.DataFrame:
        """Attach Table 2 dual-layer + transitions + regime + Table 1 stock facts onto pool rows by (sig_date, code)."""
        n = len(df_pool)
        sd_series = df_pool["sig_date"].astype(str)
        c6_series = df_pool["code"].astype(str).str.zfill(6)
        tis = sd_series.map(self.d2i).fillna(-1).astype(int).to_numpy()
        cjs = c6_series.map(self.c2j).fillna(-1).astype(int).to_numpy()
        valid_pos = (tis >= 0) & (cjs >= 0)
        ti_safe = np.maximum(tis, 0)
        cj_safe = np.maximum(cjs, 0)

        sw_ids = np.where(valid_pos, self.stock_sw2[ti_safe, cj_safe], -1)
        valid_sw = valid_pos & (sw_ids >= 0)
        sw_vals = np.where(valid_sw[:, None], self.sw2_mat[ti_safe, np.maximum(sw_ids, 0)], np.nan)
        sw_q = np.where(valid_sw, self.sw2_quad[ti_safe, np.maximum(sw_ids, 0)], 0)

        masks = np.where(valid_pos, self.sub_mask[ti_safe, cj_safe], np.uint64(0))
        has_sub = masks > 0

        C_num = len(self.all_mr_cols)
        best_sub_vals = np.full((n, C_num), np.nan, dtype=np.float32)
        best_sub_q = np.zeros(n, dtype=np.int8)
        best_t4 = np.full(n, -1e9, dtype=np.float32)

        idx_t4 = self.col_to_idx["score_track4_reflex"]
        idx_brk = self.col_to_idx["F_spiral_break_alert"]
        idx_b08 = self.col_to_idx["F_beacon_20cm_08_cnt_2d"]
        idx_b08n = self.col_to_idx["F_beacon_20cm_08_net_2d_yi"]
        idx_b05 = self.col_to_idx["F_beacon_20cm_05_cnt_2d"]
        idx_el20 = self.col_to_idx["F_20cm_elastic_cnt_2d"]
        idx_q2q1 = self.col_to_idx["tr_q2_to_q1_2d"]
        idx_brk_rec = self.col_to_idx["brk_recov"]

        any_q1 = np.zeros(n, dtype=np.int8)
        any_q2 = np.zeros(n, dtype=np.int8)
        all_q3 = np.ones(n, dtype=np.int8)
        any_q4 = np.zeros(n, dtype=np.int8)
        any_brk = (np.nan_to_num(sw_vals[:, idx_brk], nan=0.0) > 0.5).astype(np.int8)
        any_q2q1 = (np.nan_to_num(sw_vals[:, idx_q2q1], nan=0.0) > 0.5).astype(np.int8)
        any_brk_rec = (np.nan_to_num(sw_vals[:, idx_brk_rec], nan=0.0) > 0.5).astype(np.int8)

        max_b08 = np.zeros(n, dtype=np.float32)
        max_b08n = np.zeros(n, dtype=np.float32)
        max_b05 = np.zeros(n, dtype=np.float32)
        max_el20 = np.zeros(n, dtype=np.float32)

        for si in range(len(self.sub_ids)):
            hit = ((masks >> np.uint64(si)) & np.uint64(1)) != 0
            if not hit.any():
                continue
            hi = np.flatnonzero(hit)
            sv = self.sub_mat[tis[hi], si]
            sq = self.sub_quad[tis[hi], si]
            t4v = np.nan_to_num(sv[:, idx_t4], nan=-999.0)
            better = t4v > best_t4[hi]
            bi = hi[better]
            best_t4[bi] = t4v[better]
            best_sub_vals[bi] = sv[better]
            best_sub_q[bi] = sq[better]

            any_q1[hi] |= (sq == 1).astype(np.int8)
            any_q2[hi] |= (sq == 2).astype(np.int8)
            all_q3[hi] &= (sq == 3).astype(np.int8)
            any_q4[hi] |= (sq == 4).astype(np.int8)
            any_brk[hi] |= (np.nan_to_num(sv[:, idx_brk], nan=0.0) > 0.5).astype(np.int8)
            any_q2q1[hi] |= (np.nan_to_num(sv[:, idx_q2q1], nan=0.0) > 0.5).astype(np.int8)
            any_brk_rec[hi] |= (np.nan_to_num(sv[:, idx_brk_rec], nan=0.0) > 0.5).astype(np.int8)

            max_b08[hi] = np.maximum(max_b08[hi], np.nan_to_num(sv[:, idx_b08], nan=0.0))
            max_b08n[hi] = np.maximum(max_b08n[hi], np.nan_to_num(sv[:, idx_b08n], nan=0.0))
            max_b05[hi] = np.maximum(max_b05[hi], np.nan_to_num(sv[:, idx_b05], nan=0.0))
            max_el20[hi] = np.maximum(max_el20[hi], np.nan_to_num(sv[:, idx_el20], nan=0.0))

        all_q3[~has_sub] = (sw_q[~has_sub] == 3).astype(np.int8)
        any_q1[~has_sub] = (sw_q[~has_sub] == 1).astype(np.int8)
        any_q2[~has_sub] = (sw_q[~has_sub] == 2).astype(np.int8)
        any_q4[~has_sub] = (sw_q[~has_sub] == 4).astype(np.int8)

        out: dict[str, Any] = {}
        for idx_c, cn in enumerate(self.all_mr_cols):
            swv = sw_vals[:, idx_c]
            bsv = np.where(has_sub & np.isfinite(best_sub_vals[:, idx_c]), best_sub_vals[:, idx_c], swv)
            out[f"mr_sw2_{cn}"] = swv
            out[f"mr_bsub_{cn}"] = bsv
            out[f"mr_dual_{cn}"] = 0.65 * bsv + 0.35 * np.where(np.isfinite(swv), swv, bsv)

        out["mr_scis_t4"] = out["mr_bsub_score_track4_reflex"] - out["mr_sw2_score_track4_reflex"]
        out["mr_scis_t2"] = out["mr_bsub_score_track2_money"] - out["mr_sw2_score_track2_money"]
        out["mr_scis_rel5"] = out["mr_bsub_theme_rel_5d"] - out["mr_sw2_theme_rel_5d"]
        out["mr_scis_amtsrg"] = out["mr_bsub_amt_surge_20d"] - out["mr_sw2_amt_surge_20d"]

        out["mr_has_sub"] = has_sub.astype(np.int8)
        out["mr_sw2_quad"] = sw_q
        out["mr_bsub_quad"] = np.where(has_sub, best_sub_q, sw_q)
        out["mr_any_q1"] = any_q1
        out["mr_any_q2"] = any_q2
        out["mr_all_q3"] = all_q3
        out["mr_any_q4"] = any_q4
        out["mr_any_brk"] = any_brk
        out["mr_any_q2q1"] = any_q2q1
        out["mr_any_brk_rec"] = any_brk_rec
        out["mr_max_b08_2d"] = np.maximum(max_b08, np.nan_to_num(out["mr_sw2_F_beacon_20cm_08_cnt_2d"], nan=0.0))
        out["mr_max_b08_net"] = np.maximum(max_b08n, np.nan_to_num(out["mr_sw2_F_beacon_20cm_08_net_2d_yi"], nan=0.0))
        out["mr_max_b05_2d"] = np.maximum(max_b05, np.nan_to_num(out["mr_sw2_F_beacon_20cm_05_cnt_2d"], nan=0.0))
        out["mr_max_el20_2d"] = np.maximum(max_el20, np.nan_to_num(out["mr_sw2_F_20cm_elastic_cnt_2d"], nan=0.0))

        feat_df = pd.DataFrame(out, index=df_pool.index)

        reg_map = self.reg_df.reindex(sd_series.values)
        for rc in self.reg_df.columns:
            feat_df[rc] = reg_map[rc].to_numpy(np.float32)

        if include_sfc:
            cols_use = sfc_cols or SFC_WHITELIST_COLS
            keys_df = pd.DataFrame({"date": sd_series.values, "code6": c6_series.values})
            merged_sfc = _stream_sfc_for_keys(keys_df, self.eff_max, cols_use, self.cal)
            merged_sfc.index = df_pool.index
            feat_df = pd.concat([feat_df, merged_sfc], axis=1)

        return feat_df

    def lookup_any_spiral_break(self, date_str: str, code6: str) -> bool:
        """Exact causal PIT check whether stock's SW2 or any SUB_THEME triggered SpiralBreak on date_str."""
        ti = self.d2i.get(str(date_str)[:10], -1)
        cj = self.c2j.get(str(code6).zfill(6), -1)
        if ti < 0 or cj < 0:
            return False
        idx_brk = self.col_to_idx["F_spiral_break_alert"]
        swi = int(self.stock_sw2[ti, cj])
        if swi >= 0 and np.nan_to_num(self.sw2_mat[ti, swi, idx_brk], nan=0.0) > 0.5:
            return True
        msk = self.sub_mask[ti, cj]
        if msk > 0:
            for si in range(len(self.sub_ids)):
                if ((msk >> np.uint64(si)) & np.uint64(1)) != 0:
                    if np.nan_to_num(self.sub_mat[ti, si, idx_brk], nan=0.0) > 0.5:
                        return True
        return False


def attach_features_to_df(
    df_pool: pd.DataFrame,
    cutoff: str = "2026-12-02",
    max_date_load: str | None = None,
    include_sfc: bool = True,
    sfc_cols: list[str] | None = None,
) -> pd.DataFrame:
    ctx = Wave4BFeatureContext(cutoff=cutoff, max_date_load=max_date_load)
    feats = ctx.attach_to_pool(df_pool, include_sfc=include_sfc, sfc_cols=sfc_cols)
    return pd.concat([df_pool.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)
