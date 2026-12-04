#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 3: Evaluate all 168 factors & state machine across IS vs OOS, build final permanent PIT table."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

V2_DIR = Path(__file__).resolve().parent
V1_DIR = V2_DIR.parent / "zsxq_pit_upgrade_20261204"
for _p in (str(V2_DIR), str(V1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import zsxq_common as zc  # noqa: E402
import step2_build_pit_feature_stores as s2  # noqa: E402
import step3_eval_5_hypotheses as s3  # noqa: E402
import w0_3_theme_dictionary as td  # noqa: E402
import zsxq_v2_common as zv2  # noqa: E402
import step2_state_machine_and_150_factors as v2s2  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

IS_END = "2026-02-28"
OOS_START = "2026-03-01"

FAMILY_NAMES = {
    "F1": "1_信息扎实度与数字密度",
    "F2": "2_市场反馈与反身性认账",
    "F3": "3_信息疲劳与衰减周期",
    "F4": "4_时间序列状态机",
    "F5": "5_海外映射与时段交互",
    "F6": "6_财报与大数字事件",
    "F7": "7_渠道协同与时差",
    "F8": "8_资金信息交互与拥挤避雷",
}


def _eval_one_factor_fast(
    f_mat: np.ndarray,
    fwd_mats: dict[int, np.ndarray],
    fwd_rank_mats: dict[int, np.ndarray],
    is_mask: np.ndarray,
    oos_mask: np.ndarray,
) -> dict:
    """Evaluate daily cross-sectional Rank IC and Top-Bottom spread across 5d/10d/20d in IS and OOS."""
    T, K = f_mat.shape
    df_f = pd.DataFrame(f_mat)
    # Mask rows with zero variance
    r_sd = np.nanstd(f_mat, axis=1)
    active_row = np.isfinite(r_sd) & (r_sd > 1e-8)

    # Precompute daily Top & Bottom boolean masks (handles both dense & sparse factors)
    top_m = np.zeros((T, K), dtype=bool)
    bot_m = np.zeros((T, K), dtype=bool)
    n_act_days = 0
    for t in np.flatnonzero(active_row):
        row = f_mat[t]
        fin = np.isfinite(row)
        if fin.sum() < 30:
            continue
        vals = row[fin]
        vmin = vals.min()
        frac_min = float((vals <= vmin + 1e-9).mean())
        if frac_min >= 0.40:
            above = fin & (row > vmin + 1e-9)
            n_ab = int(above.sum())
            if n_ab < 3:
                continue
            if n_ab > 38:
                thr = np.nanpercentile(row[above], 100.0 * (1.0 - 38.0 / n_ab))
                top_m[t] = above & (row >= thr)
            else:
                top_m[t] = above
            bot_m[t] = fin & (row <= vmin + 1e-9)
        else:
            q80, q20 = np.nanpercentile(vals, [80.0, 20.0])
            t_k = fin & (row >= q80)
            b_k = fin & (row <= q20)
            if t_k.sum() >= 3 and b_k.sum() >= 3:
                top_m[t] = t_k
                bot_m[t] = b_k
        if top_m[t].any() and bot_m[t].any():
            n_act_days += 1

    f_rank = df_f.rank(axis=1, method="average", na_option="keep").to_numpy(np.float64)
    f_rank -= np.nanmean(f_rank, axis=1, keepdims=True)
    f_norm = np.sqrt(np.nansum(f_rank * f_rank, axis=1))
    res = {"active_days": n_act_days}

    for h in (5, 10, 20):
        y_raw = fwd_mats[h]
        y_rk = fwd_rank_mats[h]
        valid_r = active_row & (f_norm > 1e-8) & (np.sum(np.isfinite(y_raw), axis=1) >= 30)
        # Daily Spearman IC (exact on non-NaN rows; minor missingness ignored cleanly)
        num = np.nansum(f_rank * y_rk, axis=1)
        den = f_norm * np.sqrt(np.nansum(y_rk * y_rk, axis=1))
        ic_d = np.where(valid_r & (den > 1e-8), num / np.maximum(den, 1e-9), np.nan)

        # Daily Top, Bot, LS excess returns
        t_ok = top_m & np.isfinite(y_raw)
        b_ok = bot_m & np.isfinite(y_raw)
        has_tb = (t_ok.sum(axis=1) >= 3) & (b_ok.sum(axis=1) >= 3)
        top_d = np.where(has_tb, np.where(t_ok, y_raw, 0.0).sum(axis=1) / np.maximum(t_ok.sum(axis=1), 1), np.nan)
        bot_d = np.where(has_tb, np.where(b_ok, y_raw, 0.0).sum(axis=1) / np.maximum(b_ok.sum(axis=1), 1), np.nan)
        ls_d = top_d - bot_d

        for sp, sm in (("IS", is_mask), ("OOS", oos_mask)):
            ic_s = ic_d[sm & np.isfinite(ic_d)]
            ls_s = ls_d[sm & np.isfinite(ls_d)]
            tp_s = top_d[sm & np.isfinite(ls_d)]
            bt_s = bot_d[sm & np.isfinite(ls_d)]
            res[f"{sp}_{h}d_n_days"] = int(len(ls_s))
            if len(ic_s) >= 10:
                ic_mu = float(ic_s.mean())
                ic_sd = float(ic_s.std(ddof=1)) if len(ic_s) > 1 else 1.0
                res[f"{sp}_{h}d_IC"] = round(ic_mu, 5)
                res[f"{sp}_{h}d_ICIR"] = round(ic_mu / max(ic_sd, 1e-6), 4)
                res[f"{sp}_{h}d_IC_pos_pct"] = round(float((ic_s > 0).mean() * 100.0), 2)
            else:
                res[f"{sp}_{h}d_IC"] = np.nan
                res[f"{sp}_{h}d_ICIR"] = np.nan
                res[f"{sp}_{h}d_IC_pos_pct"] = np.nan
            if len(ls_s) >= 10:
                ls_mu = float(ls_s.mean() * 100.0)
                ls_sd = float(ls_s.std(ddof=1) * 100.0) if len(ls_s) > 1 else 1.0
                res[f"{sp}_{h}d_Top_ex_pct"] = round(float(tp_s.mean() * 100.0), 3)
                res[f"{sp}_{h}d_Bot_ex_pct"] = round(float(bt_s.mean() * 100.0), 3)
                res[f"{sp}_{h}d_LS_ex_pct"] = round(ls_mu, 3)
                res[f"{sp}_{h}d_LS_wr_pct"] = round(float((ls_s > 0).mean() * 100.0), 2)
                res[f"{sp}_{h}d_LS_sharpe"] = round(ls_mu / max(ls_sd, 1e-6) * np.sqrt(252.0 / h), 2)
            else:
                res[f"{sp}_{h}d_Top_ex_pct"] = np.nan
                res[f"{sp}_{h}d_Bot_ex_pct"] = np.nan
                res[f"{sp}_{h}d_LS_ex_pct"] = np.nan
                res[f"{sp}_{h}d_LS_wr_pct"] = np.nan
                res[f"{sp}_{h}d_LS_sharpe"] = np.nan
    return res
def _eval_lifecycle_states(
    df_all: pd.DataFrame,
    dates: list[str],
    fwd_cs: dict[int, np.ndarray],
    fwd_rel: dict[int, np.ndarray],
    d2idx: dict[str, int],
    k2idx: dict[tuple[str, str], int],
) -> pd.DataFrame:
    """Evaluate all 6 lifecycle states + upgrade trigger across IS / OOS / ALL (vs CSI300 & vs Equal-Weight Market)."""
    ti = df_all["trade_date"].astype(str).map(d2idx).to_numpy(np.int32)
    ki = np.array([k2idx[(l, t)] for l, t in zip(df_all["theme_layer"], df_all["theme_id"])], dtype=np.int32)
    dts = df_all["trade_date"].astype(str).to_numpy()
    lcs = df_all["lifecycle_state"].astype(str).to_numpy()
    layers = df_all["theme_layer"].astype(str).to_numpy()
    upg = df_all["sm_state_upgrade"].to_numpy(np.int8) == 1

    states = list(v2s2.LIFECYCLE_LABELS.values()) + ["UPGRADE_0or1_to_BurstOrRelay"]
    rows: list[dict] = []
    for layer_f in ("ALL", "SW2", "SUB_THEME"):
        m_lay = np.ones(len(df_all), dtype=bool) if layer_f == "ALL" else (layers == layer_f)
        for st_nm in states:
            m_st = upg if st_nm == "UPGRADE_0or1_to_BurstOrRelay" else (lcs == st_nm)
            for sp in ("IS", "OOS", "ALL"):
                m_sp = np.ones(len(df_all), dtype=bool) if sp == "ALL" else ((dts <= IS_END) if sp == "IS" else (dts >= OOS_START))
                m = m_lay & m_st & m_sp
                t_m, k_m, d_m = ti[m], ki[m], dts[m]
                row = {"layer": layer_f, "lifecycle_state": st_nm, "split": sp, "n_obs": int(m.sum())}
                for h in (1, 2, 5, 10, 20):
                    cs_v = fwd_cs[h][t_m, k_m]
                    rl_v = fwd_rel[h][t_m, k_m]
                    ok = np.isfinite(cs_v) & np.isfinite(rl_v)
                    if ok.sum() >= 10:
                        dew = pd.DataFrame({"d": d_m[ok], "r": rl_v[ok]}).groupby("d", sort=False)["r"].mean()
                        row[f"{h}d_n"] = int(ok.sum())
                        row[f"{h}d_n_days"] = int(len(dew))
                        row[f"{h}d_csi_ex_pct"] = round(float(cs_v[ok].mean() * 100.0), 3)
                        row[f"{h}d_rel_mkt_pct"] = round(float(rl_v[ok].mean() * 100.0), 3)
                        row[f"{h}d_daily_rel_pct"] = round(float(dew.mean() * 100.0), 3)
                        row[f"{h}d_rel_wr_pct"] = round(float((rl_v[ok] > 0).mean() * 100.0), 2)
                    else:
                        row[f"{h}d_n"] = int(ok.sum())
                        row[f"{h}d_n_days"] = 0
                        row[f"{h}d_csi_ex_pct"] = np.nan
                        row[f"{h}d_rel_mkt_pct"] = np.nan
                        row[f"{h}d_daily_rel_pct"] = np.nan
                        row[f"{h}d_rel_wr_pct"] = np.nan
                rows.append(row)
    return pd.DataFrame(rows)
def main() -> int:
    t0 = time.time()
    all168_pq = zv2.V2_DIR / "_v2_all168_pit.parquet"
    df_full = pd.read_parquet(all168_pq)
    df_ev = df_full[df_full["eod_avail_flag"] == 1].reset_index(drop=True)
    dates = sorted(df_ev["trade_date"].astype(str).unique().tolist())
    T = len(dates)
    d2idx = {d: i for i, d in enumerate(dates)}

    hub = s3.load_eval_hub()
    sw2_list = sorted(df_ev[df_ev["theme_layer"] == "SW2"]["theme_id"].astype(str).unique().tolist())
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    panels = zv2.build_theme_return_panels(hub, sw2_list, sub_ids, "2026-12-03")
    keys = panels["keys"]
    k2idx = panels["k2i"]
    K = len(keys)

    # Align forward returns open[t+1] -> close[t+h] onto [T, K]
    fwd_cs: dict[int, np.ndarray] = {}
    fwd_rel: dict[int, np.ndarray] = {}
    fwd_rank: dict[int, np.ndarray] = {}
    hub_d2i = hub["d2i"]
    for h in (1, 2, 5, 10, 20):
        mat = np.full((T, K), np.nan, dtype=np.float64)
        src = panels["th_open_h"][h - 1]
        for t, dt_s in enumerate(dates):
            hi = hub_d2i.get(dt_s, -1)
            if hi >= 0 and hi + 1 < hub["T"]:
                mat[t] = src[hi + 1]
        fwd_cs[h] = mat
        mu_d = np.nanmean(mat, axis=1, keepdims=True)
        fwd_rel[h] = mat - mu_d
        rk = pd.DataFrame(mat).rank(axis=1, method="average", na_option="keep").to_numpy(np.float64)
        rk -= np.nanmean(rk, axis=1, keepdims=True)
        fwd_rank[h] = rk

    # State machine lifecycle evaluation
    df_life = _eval_lifecycle_states(df_ev, dates, fwd_cs, fwd_rel, d2idx, k2idx)
    df_life.to_csv(zv2.V2_DIR / "state_machine_lifecycle.csv", index=False)

    # Evaluate all 168 factors
    factor_cols = [c for c in df_full.columns if c.startswith(("F1_", "F2_", "F3_", "F4_", "F5_", "F6_", "F7_", "F8_"))]
    assert len(factor_cols) >= 150, f"Expected >=150 factors, got {len(factor_cols)}"

    ti_arr = df_ev["trade_date"].astype(str).map(d2idx).to_numpy(np.int32)
    ki_arr = np.array([k2idx[(l, t)] for l, t in zip(df_ev["theme_layer"], df_ev["theme_id"])], dtype=np.int32)
    dts_arr = np.array(dates, dtype=object)
    is_mask = dts_arr <= IS_END
    oos_mask = dts_arr >= OOS_START

    atlas_rows: list[dict] = []
    for fc in factor_cols:
        mat_f = np.full((T, K), np.nan, dtype=np.float64)
        mat_f[ti_arr, ki_arr] = df_ev[fc].to_numpy(np.float64)
        st = _eval_one_factor_fast(mat_f, fwd_cs, fwd_rank, is_mask, oos_mask)
        fam_k = fc[:2]
        st["factor"] = fc
        st["family"] = FAMILY_NAMES.get(fam_k, fam_k)
        # Strictly IS-determined expected sign
        is_ic10 = st.get("IS_10d_IC", np.nan)
        is_ic5 = st.get("IS_5d_IC", np.nan)
        ref_ic = is_ic10 if np.isfinite(is_ic10) else (is_ic5 if np.isfinite(is_ic5) else 0.0)
        is_dir = 1 if ref_ic >= 0 else -1
        st["is_dir"] = is_dir
        for h in (5, 10, 20):
            for sp in ("IS", "OOS"):
                ic_v = st.get(f"{sp}_{h}d_IC", np.nan)
                ir_v = st.get(f"{sp}_{h}d_ICIR", np.nan)
                ls_v = st.get(f"{sp}_{h}d_LS_ex_pct", np.nan)
                st[f"{sp}_{h}d_IC_al"] = round(float(is_dir * ic_v), 5) if np.isfinite(ic_v) else np.nan
                st[f"{sp}_{h}d_ICIR_al"] = round(float(is_dir * ir_v), 4) if np.isfinite(ir_v) else np.nan
                st[f"{sp}_{h}d_LS_al"] = round(float(is_dir * ls_v), 3) if np.isfinite(ls_v) else np.nan
        # Dual-period consistency (10d & 5d aligned positive in OOS)
        o_ic10, o_ls10 = st.get("OOS_10d_IC_al", np.nan), st.get("OOS_10d_LS_al", np.nan)
        o_ic5, o_ls5 = st.get("OOS_5d_IC_al", np.nan), st.get("OOS_5d_LS_al", np.nan)
        i_ls10 = st.get("IS_10d_LS_al", np.nan)
        dual_ok = (
            np.isfinite(o_ic10) and np.isfinite(o_ls10) and np.isfinite(i_ls10)
            and (o_ic10 > 0.01) and (o_ls10 > 0.05) and (i_ls10 > 0.05)
            and (np.isfinite(o_ic5) and o_ic5 > 0.0)
        )
        st["dual_consistent"] = bool(dual_ok)
        # Pure IS score (for blind IS Top-20 selection check)
        i_ir10 = st.get("IS_10d_ICIR_al", 0.0) if np.isfinite(st.get("IS_10d_ICIR_al", np.nan)) else 0.0
        i_ir5 = st.get("IS_5d_ICIR_al", 0.0) if np.isfinite(st.get("IS_5d_ICIR_al", np.nan)) else 0.0
        st["is_only_rank_score"] = round(0.5 * i_ir10 + 0.3 * i_ir5 + 0.2 * (i_ls10 if np.isfinite(i_ls10) else 0.0), 4)
        # Dual score for ranking dual-verified Top 30
        o_ir10 = st.get("OOS_10d_ICIR_al", 0.0) if np.isfinite(st.get("OOS_10d_ICIR_al", np.nan)) else 0.0
        o_ir20 = st.get("OOS_20d_ICIR_al", 0.0) if np.isfinite(st.get("OOS_20d_ICIR_al", np.nan)) else 0.0
        st["dual_robust_score"] = round(
            min(i_ir10, o_ir10) + 0.3 * o_ir20 + 0.2 * min(i_ls10 if np.isfinite(i_ls10) else 0.0, o_ls10 if np.isfinite(o_ls10) else 0.0),
            4,
        ) if dual_ok else -999.0
        # Honest OOS failure detector: strong in IS, flips negative or collapses in OOS
        is_strong = (abs(ref_ic) >= 0.025) or (np.isfinite(i_ls10) and i_ls10 >= 0.25)
        oos_fail = bool(is_strong and ((not np.isfinite(o_ic10)) or o_ic10 <= 0.0 or (not np.isfinite(o_ls10)) or o_ls10 <= 0.0))
        st["is_oos_fail"] = oos_fail
        atlas_rows.append(st)
    df_atlas = pd.DataFrame(atlas_rows)
    df_atlas = df_atlas.sort_values(["dual_robust_score", "OOS_10d_ICIR_al"], ascending=[False, False]).reset_index(drop=True)
    df_atlas["rank_dual"] = np.arange(1, len(df_atlas) + 1)
    top30_dual = df_atlas[df_atlas["dual_consistent"]].head(30)["factor"].tolist()
    if len(top30_dual) < 30:
        extra = [x for x in df_atlas["factor"].tolist() if x not in top30_dual]
        top30_dual.extend(extra[: 30 - len(top30_dual)])
    df_atlas["is_top30_dual"] = df_atlas["factor"].isin(top30_dual)

    is_top20_df = df_atlas.sort_values("is_only_rank_score", ascending=False).head(20)
    top20_is_cols = list(zip(is_top20_df["factor"].tolist(), is_top20_df["is_dir"].tolist()))
    df_atlas["is_top20_is_only"] = df_atlas["factor"].isin([x[0] for x in top20_is_cols])
    df_atlas.to_csv(zv2.V2_DIR / "factor_atlas_150plus.csv", index=False)

    # Evaluate blind IS-only Top-20 Composite across full panel (cross-sectional z per day & layer)
    def _add_is_blind_composite(df_in: pd.DataFrame) -> pd.Series:
        acc = np.zeros(len(df_in), dtype=np.float64)
        for lay in ("SW2", "SUB_THEME"):
            m_l = (df_in["theme_layer"] == lay).to_numpy()
            sub = df_in.loc[m_l]
            dt_codes = sub["trade_date"].astype(str).to_numpy()
            comp_l = np.zeros(len(sub), dtype=np.float64)
            # Vectorized per-date cross-sectional z-score
            for col_nm, sgn in top20_is_cols:
                s_v = sub[col_nm].astype(np.float64)
                mu = s_v.groupby(sub["trade_date"]).transform("mean").to_numpy()
                sd = s_v.groupby(sub["trade_date"]).transform("std").fillna(1.0).to_numpy()
                sd = np.where(sd > 1e-6, sd, 1.0)
                comp_l += float(sgn) * np.clip((s_v.to_numpy() - mu) / sd, -3.0, 3.0)
            acc[m_l] = np.round(comp_l / max(len(top20_is_cols), 1), 5)
        return pd.Series(acc, index=df_in.index, dtype=np.float32)

    df_full["v2_is_blind_composite"] = _add_is_blind_composite(df_full)
    # Evaluate blind composite on OOS vs IS
    ev_blind = df_full[df_full["eod_avail_flag"] == 1].reset_index(drop=True)
    mat_b = np.full((T, K), np.nan, dtype=np.float64)
    mat_b[ti_arr, ki_arr] = ev_blind["v2_is_blind_composite"].to_numpy(np.float64)
    blind_stats = _eval_one_factor_fast(mat_b, fwd_cs, fwd_rank, is_mask, oos_mask)

    # Build final permanent table: state machine + Top 30 dual factors + composites
    sm_cols = [
        "trade_date", "theme_layer", "theme_id", "theme_name", "eod_avail_flag", "preopen_avail_flag",
        "lifecycle_state", "sm_S_3d", "sm_S_10d", "sm_S_30d", "sm_S_hard_10d", "sm_S_confirm_10d",
        "sm_S_negdiv_5d", "sm_days_since_burst", "sm_active_streak", "sm_lifecycle_code",
        "sm_state_upgrade", "sm_confirm_day", "sm_neg_div_day",
    ]
    keep_f = []
    for c in top30_dual + ["F8_22_composite_v2_alpha_score"]:
        if c not in keep_f:
            keep_f.append(c)
    final_cols = sm_cols + keep_f + ["v2_is_blind_composite"]
    df_perm = df_full[final_cols].sort_values(["trade_date", "theme_layer", "theme_id"]).reset_index(drop=True)

    zv2.OUT_V2_PQ.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = zv2.OUT_V2_PQ.with_suffix(".parquet.tmp")
    df_perm.to_parquet(tmp_out, index=False, compression="zstd")
    os.replace(tmp_out, zv2.OUT_V2_PQ)

    # Zero-drift 2026-02-28 truncation proof on the exact final permanent table
    trunc_all_pq = zv2.V2_DIR / "_trunc_2026-02-28_final_tmp.parquet"
    v2s2.build_v2_feature_store("2026-02-28", trunc_all_pq)
    df_tr_full = pd.read_parquet(trunc_all_pq)
    df_tr_full["v2_is_blind_composite"] = _add_is_blind_composite(df_tr_full)
    df_tr_perm = df_tr_full[final_cols].sort_values(["trade_date", "theme_layer", "theme_id"]).reset_index(drop=True)
    trunc_perm_pq = zv2.V2_DIR / "_trunc_2026-02-28_perm.parquet"
    df_tr_perm.to_parquet(trunc_perm_pq, index=False, compression="zstd")
    diff_perm = s2._diff_panels(zv2.OUT_V2_PQ, trunc_perm_pq, ["trade_date", "theme_layer", "theme_id"], "2026-02-28")
    trunc_all_pq.unlink(missing_ok=True)
    trunc_perm_pq.unlink(missing_ok=True)

    audit_path = zv2.V2_DIR / "trunc_audit.json"
    audit_obj = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    audit_obj["diff_final_v2_pit"] = diff_perm
    audit_obj["final_perm_rows"] = int(len(df_perm))
    audit_obj["final_perm_cols"] = int(len(df_perm.columns))
    audit_path.write_text(json.dumps(audit_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    s3_meta = {
        "n_factors_evaluated": int(len(df_atlas)),
        "n_dual_consistent": int(df_atlas["dual_consistent"].sum()),
        "n_oos_fails": int(df_atlas["is_oos_fail"].sum()),
        "blind_is_top20_composite": blind_stats,
        "top30_dual_factors": top30_dual,
        "is_top20_cols": top20_is_cols,
        "diff_final_v2_pit": diff_perm,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (zv2.V2_DIR / "step3_meta.json").write_text(json.dumps(s3_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Step3 DONE]", json.dumps({"n_dual": s3_meta["n_dual_consistent"], "n_fail": s3_meta["n_oos_fails"], "blind": blind_stats, "diff": diff_perm}, ensure_ascii=False), flush=True)
    assert diff_perm["pass"], f"Final permanent table truncation check FAILED: {diff_perm}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
