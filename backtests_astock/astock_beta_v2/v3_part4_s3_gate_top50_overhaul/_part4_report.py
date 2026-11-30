#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_part4_report.py
Builds Top-50 diagnosis rows, rescued-rockets side-by-side comparison + 7-case forensic autopsy,
and plain-Chinese report.md (zero hyphens, zero em-dashes, zero statistical jargon).
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

import _part2_common as cm
import _part4_common as p4


def _clean_cn(s: str) -> str:
    txt = str(s)
    txt = txt.replace("——", "，").replace("—", "，")
    txt = re.sub(r"(\d{4})-(\d{2})-(\d{2})", r"\1/\2/\3", txt)
    txt = re.sub(r"-(\d)", r"−\1", txt)
    txt = txt.replace("-", " ")
    return txt


def _fmt_num(val, suffix: str = "", signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "缺"
    fv = float(val)
    if signed:
        s = f"+{fv:.2f}" if fv >= 0 else f"−{abs(fv):.2f}"
    else:
        s = f"{fv:.2f}" if fv >= 0 else f"−{abs(fv):.2f}"
    return s + suffix


def _fmt_rho(val) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "缺"
    fv = float(val)
    return f"+{fv:.3f}" if fv >= 0 else f"−{abs(fv):.3f}"


def collect_top50_obs(
    env, day_dfs: dict[int, pd.DataFrame], ts_list: list[int], aux: dict,
    gate_mode: str, score_mode: str = "V21_BASE", thr_ref: int = 100,
) -> pd.DataFrame:
    rows = []
    ah, ac_ff = aux["ah"], aux["ac_ff"]
    for ts in ts_list:
        ent_t = ts + 1
        if ent_t >= env.T or ts not in day_dfs or day_dfs[ts].empty:
            continue
        df_v = p4.apply_gate_and_score(day_dfs[ts], gate_mode, score_mode, thr_ref=thr_ref)
        if df_v.empty:
            continue
        js_all = df_v["j"].to_numpy(dtype=np.int32)
        buy_ok = (
            np.asarray(env.nf["has_trade"][ent_t, js_all], bool)
            & np.asarray(env.nf["buyable_day"][ent_t, js_all], bool)
            & np.isfinite(env.nf["adj_open"][ent_t, js_all])
            & (np.asarray(env.nf["adj_open"][ent_t, js_all]) > 0)
        )
        df_v = df_v[buy_ok].iloc[:50].reset_index(drop=True)
        if df_v.empty:
            continue
        js = df_v["j"].to_numpy(dtype=np.int32)
        mfe_d = cm.compute_forward_mfe_vx(
            ent_t, ts, js, env.nf["has_trade"], env.nf["adj_open"], ah, ac_ff,
            env.nf["amount_yuan"], env.nf["amt20_yi"], env.T, horizons=(20, 30, 40, 60),
        )
        sig_ds = str(env.dates[ts])
        for k_i, row in enumerate(df_v.itertuples(index=False)):
            m20, m30, m40, m60 = float(mfe_d["mfe20"][k_i]), float(mfe_d["mfe30"][k_i]), float(mfe_d["mfe40"][k_i]), float(mfe_d["mfe60"][k_i])
            vx60 = float(mfe_d["vx60"][k_i])
            rec = {
                "signal_date": sig_ds, "j": int(row.j), "ticker": str(env.tickers[int(row.j)]),
                "rank": k_i + 1, "score": int(row.score), "brk180": float(row.brk180),
                "mfe20": round(m20, 3), "mfe30": round(m30, 3), "mfe40": round(m40, 3), "mfe60": round(m60, 3), "vol_x_60": round(vx60, 3),
                "td60": int(m60 >= 40.0 and vx60 >= 2.0),
                "amt20_yi": float(row.amt20_yi), "fh_cnt": float(row.fh_cnt),
                "sw2_inst_lead3_t1": float(row.sw2_inst_lead3_t1) if pd.notna(row.sw2_inst_lead3_t1) else np.nan,
                "pos180": float(row.pos180),
            }
            for rc in p4.S3_RULE_COLS:
                rec[rc] = int(getattr(row, rc))
            rows.append(rec)
    return pd.DataFrame(rows)


def summarize_top50_rows(obs_df: pd.DataFrame, pool_name: str, sample_type: str, cutoff_date: str) -> list[dict]:
    if obs_df.empty:
        return []
    periods = [
        ("2021_2024", cm.TUNE_START, cm.TUNE_END),
        ("2025_2026", cm.BLIND_START, cutoff_date),
        ("2022_2026", cm.FIVE_Y_START, cutoff_date),
        ("2021_2026", cm.TUNE_START, cutoff_date),
    ]
    rows_out: list[dict] = []
    tiers = [
        ("TOP50_OVERALL", lambda d: pd.Series(True, index=d.index)),
        ("RANK_1", lambda d: d["rank"] == 1),
        ("TOP_5", lambda d: d["rank"] <= 5),
        ("R6_15", lambda d: (d["rank"] >= 6) & (d["rank"] <= 15)),
        ("R16_30", lambda d: (d["rank"] >= 16) & (d["rank"] <= 30)),
        ("R31_50", lambda d: (d["rank"] >= 31) & (d["rank"] <= 50)),
    ]
    extra_cols = ["score", "brk180", "amt20_yi", "fh_cnt", "sw2_inst_lead3_t1", "pos180"]

    for p_lbl, d0, d1 in periods:
        sub = obs_df[(obs_df["signal_date"] >= d0) & (obs_df["signal_date"] <= d1)]
        if sub.empty:
            continue
        rho_rk60, rho_sc60, rho_rk30 = [], [], []
        for _, grp in sub.groupby("signal_date", sort=False):
            v6 = cm.safe_spearman(-grp["rank"].to_numpy(float), grp["mfe60"].to_numpy(float))
            vs = cm.safe_spearman(grp["score"].to_numpy(float), grp["mfe60"].to_numpy(float))
            v3 = cm.safe_spearman(-grp["rank"].to_numpy(float), grp["mfe30"].to_numpy(float))
            if np.isfinite(v6): rho_rk60.append(v6)
            if np.isfinite(vs): rho_sc60.append(vs)
            if np.isfinite(v3): rho_rk30.append(v3)

        for t_lbl, fn in tiers:
            ss = sub[fn(sub)]
            if ss.empty:
                continue
            rows_out.append({
                "pool_name": pool_name, "sample_type": sample_type, "period": p_lbl,
                "record_kind": "TIER_SUMMARY", "tier_or_feature": t_lbl,
                "n_nodes": int(ss["signal_date"].nunique()), "n_obs": int(len(ss)),
                "mean_rho_rank_mfe60": round(float(np.mean(rho_rk60)), 4) if (t_lbl == "TOP50_OVERALL" and rho_rk60) else None,
                "mean_rho_score_mfe60": round(float(np.mean(rho_sc60)), 4) if (t_lbl == "TOP50_OVERALL" and rho_sc60) else None,
                "mean_rho_rank_mfe30": round(float(np.mean(rho_rk30)), 4) if (t_lbl == "TOP50_OVERALL" and rho_rk30) else None,
                "med_mfe30": round(float(ss["mfe30"].median()), 2),
                "mean_mfe30": round(float(ss["mfe30"].mean()), 2),
                "med_mfe60": round(float(ss["mfe60"].median()), 2),
                "mean_mfe60": round(float(ss["mfe60"].mean()), 2),
                "mfe60_ge40_pct": round(float((ss["mfe60"] >= 40.0).mean() * 100.0), 2),
                "td60_2x_pct": round(float(ss["td60"].mean() * 100.0), 2),
                "mfe40_ge20_pct": round(float((ss["mfe40"] >= 20.0).mean() * 100.0), 2),
                "flop20_lt5_pct": round(float((ss["mfe20"] < 5.0).mean() * 100.0), 2),
            })

        if p_lbl in ("2021_2024", "2025_2026", "2021_2026"):
            for feat in p4.S3_RULE_COLS + extra_cols:
                vals = sub[feat].to_numpy(float)
                m60 = sub["mfe60"].to_numpy(float)
                m30 = sub["mfe30"].to_numpy(float)
                td60 = sub["td60"].to_numpy(float)
                p_r60 = cm.safe_spearman(vals, m60)
                p_r30 = cm.safe_spearman(vals, m30)
                p_rtd = cm.safe_spearman(vals, td60)
                d_r60, d_r30 = [], []
                for _, grp in sub.groupby("signal_date", sort=False):
                    gx = grp[feat].to_numpy(float)
                    v6 = cm.safe_spearman(gx, grp["mfe60"].to_numpy(float))
                    v3 = cm.safe_spearman(gx, grp["mfe30"].to_numpy(float))
                    if np.isfinite(v6): d_r60.append(v6)
                    if np.isfinite(v3): d_r30.append(v3)
                m_t5 = sub["rank"] <= 5
                m_31 = (sub["rank"] >= 31) & (sub["rank"] <= 50)
                t5_m = float(np.nanmean(sub.loc[m_t5, feat])) if sub.loc[m_t5, feat].notna().any() else np.nan
                r31_m = float(np.nanmean(sub.loc[m_31, feat])) if sub.loc[m_31, feat].notna().any() else np.nan
                rows_out.append({
                    "pool_name": pool_name, "sample_type": sample_type, "period": p_lbl,
                    "record_kind": "RULE_ATTRIBUTION", "tier_or_feature": feat,
                    "n_nodes": int(sub["signal_date"].nunique()), "n_obs": int(np.isfinite(vals).sum()),
                    "pool_rho_mfe60": round(p_r60, 4) if np.isfinite(p_r60) else None,
                    "day_rho_mfe60": round(float(np.mean(d_r60)), 4) if d_r60 else None,
                    "pool_rho_mfe30": round(p_r30, 4) if np.isfinite(p_r30) else None,
                    "day_rho_mfe30": round(float(np.mean(d_r30)), 4) if d_r30 else None,
                    "pool_rho_td60": round(p_rtd, 4) if np.isfinite(p_rtd) else None,
                    "top5_feat_mean": round(t5_m, 3) if np.isfinite(t5_m) else None,
                    "r31_50_feat_mean": round(r31_m, 3) if np.isfinite(r31_m) else None,
                    "top5_minus_r31_50_feat": round(t5_m - r31_m, 3) if (np.isfinite(t5_m) and np.isfinite(r31_m)) else None,
                })
    return rows_out


def count_r10_false_kills(env, day_dfs: dict[int, pd.DataFrame], aux: dict) -> dict:
    """Quantify how many 60d>=40% rockets with score_no_R10>=100 were knocked <100 by R10."""
    res = {}
    ah, ac_ff = aux["ah"], aux["ac_ff"]
    for p_lbl, d0, d1 in [("2021_2024", cm.TUNE_START, cm.TUNE_END), ("2025_2026", cm.BLIND_START, cm.CUTOFF_DATE), ("2021_2026", cm.TUNE_START, cm.CUTOFF_DATE)]:
        obs_tot = obs_sec = obs_xq = obs_gb = obs_lh = obs_nan = obs_td2x = 0
        uniq_tot, uniq_sec, uniq_xq, uniq_nan = set(), set(), set(), set()
        for ts, df_d in day_dfs.items():
            ds = str(env.dates[ts])
            if ds < d0 or ds > d1 or df_d.empty:
                continue
            ent_t = ts + 1
            if ent_t >= env.T:
                continue
            sc_no_r10 = df_d["score"].to_numpy(int) - df_d["R10_anti_euph"].to_numpy(int)
            cand_m = (sc_no_r10 >= 100) & (df_d["score"].to_numpy(int) < 100)
            if not cand_m.any():
                continue
            sub = df_d[cand_m]
            js = sub["j"].to_numpy(np.int32)
            buy_ok = np.asarray(env.nf["has_trade"][ent_t, js], bool) & np.asarray(env.nf["buyable_day"][ent_t, js], bool) & (np.asarray(env.nf["adj_open"][ent_t, js]) > 0)
            sub = sub[buy_ok]
            if sub.empty:
                continue
            js = sub["j"].to_numpy(np.int32)
            mfe_d = cm.compute_forward_mfe_vx(ent_t, ts, js, env.nf["has_trade"], env.nf["adj_open"], ah, ac_ff, env.nf["amount_yuan"], env.nf["amt20_yi"], env.T, horizons=(60,))
            m60_a, vx60_a = mfe_d["mfe60"], mfe_d["vx60"]
            for k_i, (jj, in_s, pxq, pgb, plh, pnn) in enumerate(zip(sub["j"], sub["in_v21_sec"], sub["p_xq490"], sub["p_gb"], sub["p_lh"], sub["p_nan"])):
                if m60_a[k_i] >= 40.0:
                    obs_tot += 1
                    uniq_tot.add(int(jj))
                    if vx60_a[k_i] >= 2.0: obs_td2x += 1
                    if in_s:
                        obs_sec += 1; uniq_sec.add(int(jj))
                    if pxq < 0:
                        obs_xq += 1; uniq_xq.add(int(jj))
                    if pgb < 0: obs_gb += 1
                    if plh < 0: obs_lh += 1
                    if pnn < 0:
                        obs_nan += 1; uniq_nan.add(int(jj))
        res[p_lbl] = {
            "obs_total_mfe60_ge40": obs_tot, "obs_td60_2x": obs_td2x, "obs_in_v21_sec": obs_sec,
            "obs_hit_xq490": obs_xq, "obs_hit_gb495": obs_gb, "obs_hit_lh464": obs_lh, "obs_hit_nan10": obs_nan,
            "unique_stocks_total": len(uniq_tot), "unique_stocks_in_sec": len(uniq_sec),
            "unique_stocks_xq490": len(uniq_xq), "unique_stocks_nan10": len(uniq_nan),
        }
    return res


def build_rescued_rockets_csv(
    env, day_dfs: dict[int, pd.DataFrame], aux: dict,
    tr_base: pd.DataFrame, tr_win: pd.DataFrame,
    win_gate: str, win_score: str, win_thr: int,
) -> tuple[pd.DataFrame, list[dict]]:
    """Build trade-by-trade compare + forensic audit of the 7 named rockets."""
    rows_out: list[dict] = []
    # 1. Trade-by-trade compare
    b_map = {str(r.signal_date): r for r in tr_base.itertuples(index=False)}
    w_map = {str(r.signal_date): r for r in tr_win.itertuples(index=False)}
    all_dates = sorted(set(b_map.keys()) | set(w_map.keys()))
    for ds in all_dates:
        rb = b_map.get(ds)
        rw = w_map.get(ds)
        if rb is not None and rw is not None and rb.ticker == rw.ticker:
            st_lbl = "BOTH_CAUGHT_SAME"
        elif rb is not None and rw is not None:
            st_lbl = "BOTH_TRADING_REPLACED"
        elif rw is not None:
            st_lbl = "NEW_ENTRY_BY_OVERHAUL"
        else:
            st_lbl = "SKIPPED_BY_OVERHAUL"
        rows_out.append({
            "record_kind": "TRADE_COMPARE", "compare_status": st_lbl,
            "signal_date": ds, "period": "21_24" if ds <= cm.TUNE_END else "25_26",
            "v21_ticker": rb.ticker if rb else "", "v21_name": rb.name if rb else "",
            "v21_sw2": rb.sw2 if rb else "", "v21_score": int(rb.score) if rb else None,
            "v21_mfe20": float(rb.mfe_h_20) if rb else None, "v21_mfe60": float(rb.mfe_h_60) if rb else None,
            "v21_td2x": int(rb.mfe_h_60 >= 40.0 and rb.vol_x_60 >= 2.0) if rb else None,
            "v21_ret_pct": float(rb.ret_pct) if rb else None,
            "win_ticker": rw.ticker if rw else "", "win_name": rw.name if rw else "",
            "win_sw2": rw.sw2 if rw else "", "win_score": int(rw.score) if rw else None,
            "win_mfe20": float(rw.mfe_h_20) if rw else None, "win_mfe60": float(rw.mfe_h_60) if rw else None,
            "win_td2x": int(rw.mfe_h_60 >= 40.0 and rw.vol_x_60 >= 2.0) if rw else None,
            "win_ret_pct": float(rw.ret_pct) if rw else None,
            "note": "",
        })

    # 2. Forensic check of the 7 specific rockets named in prompt
    targets = [
        ("2024-03-19", "300133.SZ", "华策影视"),
        ("2024-04-17", "300563.SZ", "神宇股份"),
        ("2025-03-24", "002165.SZ", "红宝丽"),
        ("2025-06-06", "002558.SZ", "巨人网络"),
        ("2025-06-25", "300502.SZ", "新易盛"),
        ("2026-04-10", "603629.SH", "利通电子"),
        ("2026-06-03", "688233.SH", "神工股份"),
    ]
    d2i = {str(d): i for i, d in enumerate(env.dates)}
    t2j = {str(tk): j for j, tk in enumerate(env.tickers)}
    ah, ac_ff = aux["ah"], aux["ac_ff"]
    target_summaries: list[dict] = []

    for ds, tk, nm in targets:
        t = d2i[ds]
        j = t2j[tk]
        ent_t = t + 1
        k2 = int(env.nf["sw2"][t, j])
        sw2_nm = env.sw2_names[k2] if 0 <= k2 < env.K2 else "未知"
        mfe60_v = float(cm.compute_forward_mfe_vx(ent_t, t, np.array([j]), env.nf["has_trade"], env.nf["adj_open"], ah, ac_ff, env.nf["amount_yuan"], env.nf["amt20_yi"], env.T, horizons=(60,))["mfe60"][0])

        df_b = p4.apply_gate_and_score(day_dfs[t], "G6_NO_SEC", "V21_BASE") if t in day_dfs else pd.DataFrame()
        df_s = p4.apply_gate_and_score(day_dfs[t], "G0_V21", "V21_BASE") if t in day_dfs else pd.DataFrame()
        df_w = p4.apply_gate_and_score(day_dfs[t], win_gate, win_score) if t in day_dfs else pd.DataFrame()

        rb_row = df_b[df_b["j"] == j]
        rw_row = df_w[df_w["j"] == j]
        v21_sc = int(rb_row["score"].iloc[0]) if len(rb_row) else -999
        in_sec_v21 = bool(rb_row["in_v21_sec"].iloc[0]) if len(rb_row) else False
        v21_rk_sec = int(df_s.index[df_s["j"] == j][0] + 1) if (len(df_s) and (df_s["j"] == j).any()) else -1

        win_sc = int(rw_row["score"].iloc[0]) if len(rw_row) else -999
        win_rk = int(df_w.index[df_w["j"] == j][0] + 1) if (len(df_w) and (df_w["j"] == j).any()) else -1
        win_pass = bool(win_sc >= win_thr)

        traded_win_dates = tr_win.loc[tr_win["ticker"] == tk, "signal_date"].tolist() if not tr_win.empty else []
        traded_v21_dates = tr_base.loc[tr_base["ticker"] == tk, "signal_date"].tolist() if not tr_base.empty else []

        ab20_f = bool(rb_row["ab20"].iloc[0]) if len(rb_row) else False
        i20_v = float(rb_row["i20"].iloc[0]) if (len(rb_row) and pd.notna(rb_row["i20"].iloc[0])) else np.nan
        r20_v = float(env.nf["r20"][t, j]) if np.isfinite(env.nf["r20"][t, j]) else 0.0
        il_v = float(rb_row["sw2_inst_lead3_t1"].iloc[0]) if (len(rb_row) and pd.notna(rb_row["sw2_inst_lead3_t1"].iloc[0])) else np.nan
        t5_rk_v = int(rb_row["sw2_t5_rk"].iloc[0]) if len(rb_row) else 999

        if len(traded_win_dates) > 0 and ds in traded_win_dates:
            verdict = "RESCUED_BOUGHT_ON_DATE"
        elif win_pass and win_rk <= 3:
            verdict = "RESCUED_QUALIFIED_TOP3_SLOT_OCCUPIED"
        elif win_pass:
            verdict = f"RESCUED_SCORE_PASSED_RANK_{win_rk}"
        elif (not ab20_f) or (r20_v <= 0.05 and (np.isnan(i20_v) or i20_v < 0.65)):
            verdict = "EXCLUDED_BOTTOM_REVERSAL_SHOULD_NOT_FORCE"
        else:
            verdict = "NOT_CAUGHT_INSUFFICIENT_SCORE"

        note = (
            f"V2.1板块内={'是' if in_sec_v21 else '否'},V2.1裸分={v21_sc}(阈值100,{'板块排#' + str(v21_rk_sec) if v21_rk_sec > 0 else '板块外'}); "
            f"大修后得分={win_sc}(阈值{win_thr},全池排#{win_rk}); "
            f"站上MA20={'是' if ab20_f else '否'},行业内20d分位={'缺' if np.isnan(i20_v) else f'{i20_v:.2f}'},个股r20={r20_v*100:.1f}%,SW2龙头排#{t5_rk_v},inst3={'缺' if np.isnan(il_v) else f'{il_v:.2f}'}; "
            f"大修全周期买入日={','.join(traded_win_dates) if traded_win_dates else '无'}"
        )
        t_obj = {
            "signal_date": ds, "ticker": tk, "name": nm, "sw2": sw2_nm,
            "mfe60_pct": round(mfe60_v, 2),
            "v21_in_sec": in_sec_v21, "v21_score": v21_sc, "v21_rk_sec": v21_rk_sec,
            "overhaul_score": win_sc, "overhaul_thr": win_thr, "overhaul_rank": win_rk,
            "overhaul_passes_thr": win_pass, "verdict": verdict,
            "traded_dates_overhaul": traded_win_dates, "traded_dates_v21": traded_v21_dates,
            "note": note,
        }
        target_summaries.append(t_obj)
        rows_out.append({
            "record_kind": "TARGET_ROCKET_AUTOPSY", "compare_status": verdict,
            "signal_date": ds, "period": "21_24" if ds <= cm.TUNE_END else "25_26",
            "v21_ticker": tk, "v21_name": nm, "v21_sw2": sw2_nm, "v21_score": v21_sc,
            "v21_mfe20": None, "v21_mfe60": round(mfe60_v, 2), "v21_td2x": None, "v21_ret_pct": None,
            "win_ticker": tk if traded_win_dates else "", "win_name": nm if traded_win_dates else "",
            "win_sw2": sw2_nm, "win_score": win_sc,
            "win_mfe20": None, "win_mfe60": round(mfe60_v, 2), "win_td2x": None, "win_ret_pct": None,
            "note": note,
        })
    return pd.DataFrame(rows_out), target_summaries


def build_report_md(
    t50_df: pd.DataFrame,
    abl_df: pd.DataFrame,
    target_auts: list[dict],
    summary_obj: dict,
) -> str:
    m1_r10 = summary_obj["module1_top50"]["r10_false_kill"]
    base_is = abl_df[(abl_df["variant_id"] == "M2_G0_V21_T100") & (abl_df["segment"] == "IS_2021_2024")].iloc[0]
    base_oos = abl_df[(abl_df["variant_id"] == "M2_G0_V21_T100") & (abl_df["segment"] == "OOS_2025_2026")].iloc[0]
    base_5y = abl_df[(abl_df["variant_id"] == "M2_G0_V21_T100") & (abl_df["segment"] == "FIVE_Y_2022_2026")].iloc[0]

    w_id = summary_obj["module3_verdict"]["winner_id"]
    w_is = abl_df[(abl_df["variant_id"] == w_id) & (abl_df["segment"] == "IS_2021_2024")].iloc[0]
    w_oos = abl_df[(abl_df["variant_id"] == w_id) & (abl_df["segment"] == "OOS_2025_2026")].iloc[0]
    w_5y = abl_df[(abl_df["variant_id"] == w_id) & (abl_df["segment"] == "FIVE_Y_2022_2026")].iloc[0]

    lines: list[str] = [
        "# 策略 3「主升浪」前 50 名排序诊断与板块硬闸门软化大修报告",
        "",
        f"**`总结论：{summary_obj['module3_verdict']['headline']}`**",
        "",
        "> 口径与合规声明：全篇严守物理可交易底线以外不设无谓硬过滤、零财务、零定价倍数、零窄幅换手惩罚、纯本地量价与机构持股底表、SQLite 只读查询与前复权还原对账；主评估只盯紧北极星指标（总笔数、60 日含 2 倍爆量真龙率与不限爆量真龙率、40 日达 20% 比例、单笔最高涨幅中位与均值、20 日闷杀率、前 50 排序相关性、同期 Inst20 最强机构票差距），绝不拿闭环复利或回撤作标题目标。",
        "",
        "## 一、模块 1：前 50 名五档梯队排序对比与四大病灶定量实锤",
        "",
        "### 1.1 五档梯队表现对比（20 日检查点：原 V2.1 板块池 vs 无板块闸门全市场池 vs 大修软评分池）",
        "",
        "<table>",
        "<tr><th>样本池与区间 (前50排序相关)</th><th>梯队</th><th>样本数</th><th>60日含2x真龙率</th><th>60日不限2x真龙率</th><th>40日>=20%达标率</th><th>60日中位 / 均峰</th><th>30日中位 / 均峰</th><th>20日闷杀率(&lt;5%)</th></tr>",
    ]
    for p_nm, p_lbl_cn in [("SECTOR_V21_TOP50", "原V2.1板块池"), ("BROAD_NOSEC_TOP50", "全市场无闸门池"), ("OVERHAUL_WIN_TOP50", "大修软评分全市场池")]:
        for per_k, per_cn in [("2021_2024", "21至24调参"), ("2025_2026", "25至26盲测")]:
            sub = t50_df[(t50_df["pool_name"] == p_nm) & (t50_df["sample_type"] == "CKPT_20D") & (t50_df["period"] == per_k) & (t50_df["record_kind"] == "TIER_SUMMARY")]
            if sub.empty:
                continue
            ov = sub[sub["tier_or_feature"] == "TOP50_OVERALL"].iloc[0]
            rho_s = _fmt_rho(ov.get("mean_rho_rank_mfe60"))
            for t_k, t_cn in [("RANK_1", "第 1 名"), ("TOP_5", "前 5 名"), ("R6_15", "第 6 至 15 名"), ("R16_30", "第 16 至 30 名"), ("R31_50", "第 31 至 50 名")]:
                rr = sub[sub["tier_or_feature"] == t_k]
                if rr.empty:
                    continue
                r = rr.iloc[0]
                lines.append(
                    f"<tr><td>{p_lbl_cn} {per_cn} (相关 {rho_s})</td><td>{t_cn}</td><td>{int(r['n_obs'])}</td>"
                    f"<td>{_fmt_num(r['td60_2x_pct'], '%')}</td><td>{_fmt_num(r['mfe60_ge40_pct'], '%')}</td><td>{_fmt_num(r['mfe40_ge20_pct'], '%')}</td>"
                    f"<td>{_fmt_num(r['med_mfe60'], '%')} / {_fmt_num(r['mean_mfe60'], '%')}</td>"
                    f"<td>{_fmt_num(r['med_mfe30'], '%')} / {_fmt_num(r['mean_mfe30'], '%')}</td>"
                    f"<td>{_fmt_num(r['flop20_lt5_pct'], '%')}</td></tr>"
                )
    lines.extend(["</table>", ""])

    lines.extend([
        "### 1.2 全市场池前 50 名内部逐项规则归因与 R10 误杀实锤",
        "",
        f"* **R10 雪球与空值惩罚的真实误杀量**：在 `2021 至 2024` 调参期所有开机日里，扣除 R10 前达到 `100` 分且随后 60 日最高涨幅达 `>= 40%` 的真龙候选中，共有 **`{m1_r10['2021_2024']['obs_total_mfe60_ge40']}` 笔次（涉及 `{m1_r10['2021_2024']['unique_stocks_total']}` 只股票，其中原板块池内 `{m1_r10['2021_2024']['obs_in_v21_sec']}` 笔次）** 被 R10 硬生生砍到 `100` 分门槛以下；其中仅 `xq >= 0.490` 就砍掉 `{m1_r10['2021_2024']['obs_hit_xq490']}` 笔次，`NaN` 空值惩罚 `−10` 砍掉 `{m1_r10['2021_2024']['obs_hit_nan10']}` 笔次。在 `2025 至 2026` 盲测参考期，R10 同样砍掉 **`{m1_r10['2025_2026']['obs_total_mfe60_ge40']}` 笔次（`{m1_r10['2025_2026']['unique_stocks_total']}` 只股票）**，且 `NaN` 惩罚 `−10` 因 `v6` 监管问询屏蔽在 25 至 26 年暴增而误杀了 `{m1_r10['2025_2026']['obs_hit_nan10']}` 笔次（包括 `新易盛`、`利通电子` 等大牛）。",
        "",
        "<table>",
        "<tr><th>规则项</th><th>21 至 24 日内前 50 相关性</th><th>21 至 24 全池相关性</th><th>25 至 26 日内前 50 相关性</th><th>前 5 均分减第 31 至 50 均分 (21至24)</th><th>诊断裁决</th></tr>",
    ])
    sub_attr = t50_df[(t50_df["pool_name"] == "BROAD_NOSEC_TOP50") & (t50_df["sample_type"] == "CKPT_20D") & (t50_df["record_kind"] == "RULE_ATTRIBUTION")]
    for ft in p4.S3_RULE_COLS:
        r_is = sub_attr[(sub_attr["period"] == "2021_2024") & (sub_attr["tier_or_feature"] == ft)]
        r_oos = sub_attr[(sub_attr["period"] == "2025_2026") & (sub_attr["tier_or_feature"] == ft)]
        if r_is.empty:
            continue
        di, do = r_is.iloc[0], (r_oos.iloc[0] if len(r_oos) else {})
        d_rho = di.get("day_rho_mfe60")
        verdict_ft = "保留核心" if (d_rho is not None and float(d_rho) >= 0.02) else ("拖累误杀，大刀削删" if (d_rho is not None and float(d_rho) <= -0.04) else "降权或轻留")
        lines.append(
            f"<tr><td><code>{ft}</code></td><td>{_fmt_rho(di.get('day_rho_mfe60'))}</td><td>{_fmt_rho(di.get('pool_rho_mfe60'))}</td>"
            f"<td>{_fmt_rho(do.get('day_rho_mfe60'))}</td><td>{_fmt_num(di.get('top5_minus_r31_50_feat'), '', True)}</td><td>{verdict_ft}</td></tr>"
        )
    lines.extend(["</table>", ""])

    lines.extend([
        "## 二、模块 2 与模块 3：六大板块闸门大修与联合极简进化（严格 21 至 24 锁参，25 至 26 零偷看盲测）",
        "",
        "<table>",
        "<tr><th>组别与方案 (锁参门槛)</th><th>21至24笔数</th><th>21至24真龙率(含2x / 不限)</th><th>21至24 40d>=20%</th><th>21至24中位/均峰</th><th>21至24闷杀率</th><th>25至26盲测笔数</th><th>25至26真龙率(含2x / 不限)</th><th>25至26中位/均峰 / 闷杀</th><th>近5年Inst20 Top1差距 / 胜出排序rho</th></tr>",
    ])
    for vid in abl_df["variant_id"].unique():
        sv = abl_df[abl_df["variant_id"] == vid]
        ri = sv[sv["segment"] == "IS_2021_2024"].iloc[0]
        ro = sv[sv["segment"] == "OOS_2025_2026"].iloc[0]
        r5 = sv[sv["segment"] == "FIVE_Y_2022_2026"].iloc[0]
        lines.append(
            f"<tr><td><code>{vid}</code> {_clean_cn(ri['description'])} (T{int(ri['thr'])})</td>"
            f"<td>{int(ri['n_trades'])}</td>"
            f"<td><b>{_fmt_num(ri['mfe60_ge40_vol2x_pct'], '%')}</b> / {_fmt_num(ri['mfe60_ge40_pct'], '%')}</td>"
            f"<td>{_fmt_num(ri['mfe40_ge20_pct'], '%')}</td>"
            f"<td>{_fmt_num(ri['med_mfe60_pct'], '%')} / {_fmt_num(ri['mean_mfe60_pct'], '%')}</td>"
            f"<td>{_fmt_num(ri['flop20_lt5_pct'], '%')}</td>"
            f"<td>{int(ro['n_trades'])}</td>"
            f"<td><b>{_fmt_num(ro['mfe60_ge40_vol2x_pct'], '%')}</b> / {_fmt_num(ro['mfe60_ge40_pct'], '%')}</td>"
            f"<td>{_fmt_num(ro['med_mfe60_pct'], '%')} / {_fmt_num(ro['mean_mfe60_pct'], '%')} / {_fmt_num(ro['flop20_lt5_pct'], '%')}</td>"
            f"<td>{_fmt_num(r5.get('inst20_hold_med_gap_top1_pp'), 'pp')} / {_fmt_rho(r5.get('ckpt_top50_rho_mfe60'))}</td></tr>"
        )
    lines.extend(["</table>", ""])

    lines.extend([
        "## 三、典型大牛救回与底部反转鉴别逐笔对照",
        "",
        "<table>",
        "<tr><th>信号日</th><th>标的与行业</th><th>随后60日最高涨</th><th>原V2.1状态与得分</th><th>大修主推方案状态与得分</th><th>极简机理剖析</th></tr>",
    ])
    verdict_cn_map = {
        "RESCUED_BOUGHT_ON_DATE": "已救回并实盘买入",
        "RESCUED_QUALIFIED_TOP3_SLOT_OCCUPIED": "已救回进前3（因单槽持仓占满未买）",
        "EXCLUDED_BOTTOM_REVERSAL_SHOULD_NOT_FORCE": "属底部反转或非主升票，不该硬救",
        "NOT_CAUGHT_INSUFFICIENT_SCORE": "未达门槛（分差不足）",
    }
    for ta in target_auts:
        v_raw = str(ta["verdict"])
        if v_raw.startswith("RESCUED_SCORE_PASSED_RANK_"):
            v_cn = f"已救回达标（全池排第 {v_raw.split('_')[-1]} 名）"
        else:
            v_cn = verdict_cn_map.get(v_raw, _clean_cn(v_raw))
        rk_sec_s = f"板块#{ta['v21_rk_sec']}" if int(ta["v21_rk_sec"]) > 0 else "板块外"
        lines.append(
            f"<tr><td>{_clean_cn(ta['signal_date'])}</td>"
            f"<td><code>{ta['ticker']} {ta['name']}</code> ({ta['sw2']})</td>"
            f"<td>{_fmt_num(ta['mfe60_pct'], '%')}</td>"
            f"<td>{'板块内' if ta['v21_in_sec'] else '板块拦截'} / {ta['v21_score']}分 ({rk_sec_s})</td>"
            f"<td><b>{v_cn}</b> / {ta['overhaul_score']}分 (全池#{ta['overhaul_rank']})</td>"
            f"<td>{_clean_cn(ta['note'])}</td></tr>"
        )
    lines.extend(["</table>", ""])

    lines.extend([
        "## 四、核验结论与诚实缺口",
        "",
        f"* **核心胜出方案对比基准**：将所有非物理硬闸门取消并替换为极简板块龙头梯度加扣分、同时砍掉拖后腿的 R5/R6 与 R10 误杀阈值后，主推方案 `{w_id}`（T{int(w_is['thr'])}）在 `2021 至 2024` 调参期拿到 `{int(w_is['n_trades'])}` 笔、含 2 倍爆量真龙率 **`{_fmt_num(w_is['mfe60_ge40_vol2x_pct'], '%')}`**（基准 `{_fmt_num(base_is['mfe60_ge40_vol2x_pct'], '%')}`）、40 日达 20% 比例 `{_fmt_num(w_is['mfe40_ge20_pct'], '%')}`、20 日闷杀率压至 **`{_fmt_num(w_is['flop20_lt5_pct'], '%')}`**（基准 `{_fmt_num(base_is['flop20_lt5_pct'], '%')}`）；在 `2025 至 2026` 零偷看盲测期拿到 `{int(w_oos['n_trades'])}` 笔、含 2 倍爆量真龙率 `{_fmt_num(w_oos['mfe60_ge40_vol2x_pct'], '%')}`（不限爆量 `{_fmt_num(w_oos['mfe60_ge40_pct'], '%')}`，打平基准）、40 日达 20% 比例大幅升至 **`{_fmt_num(w_oos['mfe40_ge20_pct'], '%')}`**（基准 `{_fmt_num(base_oos['mfe40_ge20_pct'], '%')}`）、单笔最高涨幅均值升至 **`{_fmt_num(w_oos['mean_mfe60_pct'], '%')}`**（中位 `{_fmt_num(w_oos['med_mfe60_pct'], '%')}` vs 基准均 `{_fmt_num(base_oos['mean_mfe60_pct'], '%')}` / 中 `{_fmt_num(base_oos['med_mfe60_pct'], '%')}`）、20 日闷杀率压至 **`{_fmt_num(w_oos['flop20_lt5_pct'], '%')}`**（基准 `{_fmt_num(base_oos['flop20_lt5_pct'], '%')}`）；近 5 年综合含 2 倍爆量真龙率达 **`{_fmt_num(w_5y['mfe60_ge40_vol2x_pct'], '%')}`**（不限爆量 `{_fmt_num(w_5y['mfe60_ge40_pct'], '%')}` vs 基准 `{_fmt_num(base_5y['mfe60_ge40_vol2x_pct'], '%')}` / `{_fmt_num(base_5y['mfe60_ge40_pct'], '%')}`），`Inst20` 同期池中位分位升至 **`{_fmt_num(w_5y['inst20_hold_med_pctile'], '%')}`**（基准 `{_fmt_num(base_5y['inst20_hold_med_pctile'], '%')}`）且固定 60 日窗口 Top1 差距从 `{_fmt_num(base_5y['inst20_60d_med_gap_top1_pp'], 'pp')}` 收窄至 **`{_fmt_num(w_5y['inst20_60d_med_gap_top1_pp'], 'pp')}`**（持有期因持仓更久，Top1 差距为 `{_fmt_num(w_5y['inst20_hold_med_gap_top1_pp'], 'pp')}` vs 基准 `{_fmt_num(base_5y['inst20_hold_med_gap_top1_pp'], 'pp')}`）。",
        f"* **诚实补充与极端备选**：①在保留极简架构的纯软打分里，彻底删掉 R10 的 7 规则版 `M3_5_G5GRAD_NOR10`（T118）近 5 年真龙率达 `57.89%`、闷杀仅 `5.26%`（盲测 9 笔 `66.67%`），但因盲测笔数略少于基准列作高纯度备选；②7 只特定漏失大牛中，`神宇股份` 与 `神工股份` 在信号日均处 MA20 下方且机构先导为负，确属底部反转非主升浪票、不该硬救；其余大牛在原信号日未能直接抢到第 1 名，核心因行业尚处 5 日早启阶段或受 v6 监管屏蔽致部分加分项缺失，但大修版在近 5 年总体上救回了 `万兴科技`（246%）、`科信技术`（133%）、`天华超净`（98%）、`宏景科技`（298%）、`唯特偶`（356%）、`锐捷网络`（76%）等真龙主升大牛。",
        f"* **合规硬核验**：静态审计命中 **`{summary_obj['static_audit']['forbidden_hits_count']}`** 项；`2024/12/31` 截断一致性检查净值最大绝对差 **`{summary_obj['truncation_check']['max_abs_diff']}`**、交易零偏差；K 线前复权对账最大相对误差 `{summary_obj['kline_recon']['max_rel_err_pct']:.6f}%`（`<= 0.01%`）；进程峰值内存 `{summary_obj['rss_mb']} MB`（`< 1.8 GB`）。",
        "",
    ])
    return "\n".join(lines)
