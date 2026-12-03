#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_zflib_inst_chip.py — Whitelisted V3.3 Institutional Chip-Crowding PIT Module (D11).
Strictly obeys 2026-11-28 & 2026-12-03 compliance rules:
  - ALLOWED: fund_cnt, fund_cnt_qoq, top50_pm n_top_pm_hold / new_or_heavy_add / sum_weight_chg_pp
  - FORBIDDEN (0 tolerance): PE, PB, PS, ROE, ROA, EPS, FCF, income/BS/CF, preann/earn_pre, hold_pct_float
  - Strictly PIT-causal via pit_avail_date <= sig_date (prev_year_top50_pit only). Zero yfinance.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
FH_PARQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
PM_PARQ = DATA_DIR / "v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet"

INST_CHIP_CATALOG: list[dict[str, str]] = [
    {"factor": "d11_fund_cnt", "dim": "D11_v33_inst_chip_coev", "source_strategy": "V3.3(S1-S4)", "desc": "PIT公募持仓家数(fund_cnt)"},
    {"factor": "d11_fund_cnt_qoq", "dim": "D11_v33_inst_chip_coev", "source_strategy": "V3.3(S1-S4)", "desc": "PIT公募持仓家数环比增减(fund_cnt_qoq)"},
    {"factor": "d11_fh_sweet_qoq", "dim": "D11_v33_inst_chip_coev", "source_strategy": "V3.3(S1-S4)", "desc": "V3.3公募甜蜜区增持铃铛(log1p~2.3×QoQ+)"},
    {"factor": "d11_pm_hold", "dim": "D11_v33_inst_chip_coev", "source_strategy": "V3.3(S1-S4)", "desc": "PIT Top50基金经理持仓人数(prev_year_top50_pit)"},
    {"factor": "d11_pm_new_or_add", "dim": "D11_v33_inst_chip_coev", "source_strategy": "V3.3(S1-S4)", "desc": "PIT Top50基金经理新进/重仓加仓人数"},
    {"factor": "d11_pm_chg_pp", "dim": "D11_v33_inst_chip_coev", "source_strategy": "V3.3(S1-S4)", "desc": "PIT Top50基金经理净增仓权重变动(pp)"},
    {"factor": "d11_pm_prev4q_max", "dim": "D11_v33_inst_chip_coev", "source_strategy": "V3.3(S1-S4)", "desc": "前4季Top50最大抱团人数记忆"},
    {"factor": "d11_pm_newface_anti_old", "dim": "D11_v33_inst_chip_coev", "source_strategy": "V3.3(S1-S4)", "desc": "V3.3顶流新面孔破冰(1..6人加仓且前4季<=7)"},
    {"factor": "d11_pm_old_crowded_trap", "dim": "D11_v33_inst_chip_coev", "source_strategy": "V3.3_Reverse", "desc": "反指：老机构高抱团拥挤/退潮出货(pm_prev4q>=8或fund>=60且QoQ<0)"},
    {"factor": "d11_inst_clean_x_csec", "dim": "D11_v33_inst_chip_coev", "source_strategy": "Cross_Strat", "desc": "二阶交互：低机构拥挤或新面孔破冰×低换手吸筹弹性"},
]


def load_inst_chip_matrices(dates: np.ndarray, codes: np.ndarray, end_cutoff: str) -> dict[str, np.ndarray]:
    """Build strictly PIT-aligned (T, N) float32 institutional chip matrices."""
    T, N = len(dates), len(codes)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    d_arr = np.asarray(dates, dtype="<U10")

    pm_hold = np.zeros((T, N), dtype=np.float32)
    pm_na = np.zeros((T, N), dtype=np.float32)
    pm_wc = np.zeros((T, N), dtype=np.float32)
    pm_p4 = np.zeros((T, N), dtype=np.float32)

    if PM_PARQ.exists():
        pm = pd.read_parquet(
            PM_PARQ,
            columns=["pool_type", "pit_avail_date", "quarter", "stock_code", "n_top_pm_hold", "n_top_pm_new_or_heavy_add", "sum_weight_chg_pp"],
        )
        pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
        pm["avail"] = pd.to_datetime(pm["pit_avail_date"]).dt.strftime("%Y-%m-%d")
        pm = pm[pm["avail"] <= end_cutoff].copy()
        pm["j"] = pm["stock_code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
        pm = pm[pm["j"] >= 0].sort_values(["avail", "quarter", "j"]).reset_index(drop=True)
        if not pm.empty:
            q_list = [(av, qtr, grp) for (av, qtr), grp in pm.groupby(["avail", "quarter"], sort=True)]
            q_cnt = len(q_list)
            qh = np.zeros((q_cnt, N), dtype=np.float32)
            qna = np.zeros((q_cnt, N), dtype=np.float32)
            qwc = np.zeros((q_cnt, N), dtype=np.float32)
            q_avs: list[str] = []
            for qi, (av, _, grp) in enumerate(q_list):
                q_avs.append(av)
                js = grp["j"].to_numpy(np.int32)
                qh[qi, js] = grp["n_top_pm_hold"].fillna(0).to_numpy(np.float32)
                qna[qi, js] = grp["n_top_pm_new_or_heavy_add"].fillna(0).to_numpy(np.float32)
                qwc[qi, js] = grp["sum_weight_chg_pp"].fillna(0).to_numpy(np.float32)
            qh_prev4 = np.zeros_like(qh)
            for qi in range(q_cnt):
                qh_prev4[qi] = np.max(qh[max(0, qi - 4) : qi], axis=0) if qi > 0 else 0.0
            av_idx = np.searchsorted(d_arr, np.array(q_avs, dtype="<U10"), side="left")
            for qi in range(q_cnt):
                s_i = int(av_idx[qi])
                e_i = int(av_idx[qi + 1]) if qi + 1 < q_cnt else T
                if s_i < T and e_i > s_i:
                    pm_hold[s_i:e_i] = qh[qi][None, :]
                    pm_na[s_i:e_i] = qna[qi][None, :]
                    pm_wc[s_i:e_i] = qwc[qi][None, :]
                    pm_p4[s_i:e_i] = qh_prev4[qi][None, :]
            first_ai = int(av_idx[0]) if q_cnt > 0 else T
            for qi in range(q_cnt - 1, -1, -1):
                if q_avs[qi] <= str(d_arr[0]) and first_ai > 0:
                    pm_hold[:first_ai] = qh[qi][None, :]
                    pm_na[:first_ai] = qna[qi][None, :]
                    pm_wc[:first_ai] = qwc[qi][None, :]
                    pm_p4[:first_ai] = qh_prev4[qi][None, :]
                    break
        del pm

    fh_cnt = np.zeros((T, N), dtype=np.float32)
    fh_cq = np.zeros((T, N), dtype=np.float32)
    if FH_PARQ.exists():
        pf = pq.ParquetFile(FH_PARQ)
        chunks = []
        for b in pf.iter_batches(batch_size=300_000, columns=["code", "report_date", "pit_avail_date", "fund_cnt", "fund_cnt_qoq"]):
            dfb = b.to_pandas()
            dfb["avail"] = dfb["pit_avail_date"].astype(str).str[:10]
            dfb = dfb[dfb["avail"] <= end_cutoff]
            if not dfb.empty:
                chunks.append(dfb)
        fh = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        del chunks
        if not fh.empty:
            fh["j"] = fh["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
            fh = fh[fh["j"] >= 0].sort_values(["j", "avail", "report_date"]).reset_index(drop=True)
            for j_v, grp in fh.groupby("j", sort=False):
                j_i = int(j_v)
                avs = grp["avail"].to_numpy("<U10")
                idxs = np.searchsorted(d_arr, avs, side="left")
                fc_v = grp["fund_cnt"].fillna(0).to_numpy(np.float32)
                fq_v = grp["fund_cnt_qoq"].fillna(0).to_numpy(np.float32)
                for k_i in range(len(idxs)):
                    s_i = int(idxs[k_i])
                    e_i = int(idxs[k_i + 1]) if k_i + 1 < len(idxs) else T
                    if s_i < T and e_i > s_i:
                        fh_cnt[s_i:e_i, j_i] = fc_v[k_i]
                        fh_cq[s_i:e_i, j_i] = fq_v[k_i]
                pre_m = avs <= str(d_arr[0])
                if pre_m.any() and not (len(idxs) > 0 and idxs[0] == 0):
                    last_pre = int(np.flatnonzero(pre_m)[-1])
                    end_0 = int(idxs[0]) if len(idxs) else T
                    if end_0 > 0:
                        fh_cnt[:end_0, j_i] = fc_v[last_pre]
                        fh_cq[:end_0, j_i] = fq_v[last_pre]
        del fh

    f_pm_nf = np.where((pm_hold >= 1.0) & (pm_hold <= 6.0) & ((pm_na >= 1.0) | (pm_wc > 0.0)) & (pm_p4 <= 7.0), 1.0, 0.0).astype(np.float32)
    f_fh_sq = (np.where(fh_cnt > 0.0, np.exp(-0.5 * ((np.log1p(fh_cnt) - 2.3) / 1.0) ** 2), 0.0) * (1.0 + np.clip(fh_cq, 0.0, 20.0) / 20.0)).astype(np.float32)
    old_crowd = np.where((pm_p4 >= 8.0) | ((pm_hold >= 7.0) & (pm_wc <= 0.0)) | ((fh_cnt >= 60.0) & (fh_cq < 0.0)), 1.0, 0.0).astype(np.float32)
    gc.collect()
    return {
        "d11_fund_cnt": fh_cnt,
        "d11_fund_cnt_qoq": fh_cq,
        "d11_fh_sweet_qoq": f_fh_sq,
        "d11_pm_hold": pm_hold,
        "d11_pm_new_or_add": pm_na,
        "d11_pm_chg_pp": pm_wc,
        "d11_pm_prev4q_max": pm_p4,
        "d11_pm_newface_anti_old": f_pm_nf,
        "d11_pm_old_crowded_trap": old_crowd,
    }


def attach_inst_chip_cols_fast(df: pd.DataFrame, end_cutoff: str | None = None) -> pd.DataFrame:
    """Attach the 10 whitelisted V3.3 institutional chip-crowding columns directly onto any candidate DataFrame."""
    out = df.copy()
    if out.empty:
        for row in INST_CHIP_CATALOG:
            out[row["factor"]] = 0.0
        return out
    cutoff = end_cutoff or str(out["sig_date" if "sig_date" in out.columns else "date"].max())
    d_col = "sig_date" if "sig_date" in out.columns else "date"
    uniq_dates = np.array(sorted(out[d_col].astype(str).unique()), dtype="<U10")
    uniq_codes = np.array(sorted(out["code"].astype(str).str.zfill(6).unique()), dtype=str)
    mats = load_inst_chip_matrices(uniq_dates, uniq_codes, end_cutoff=cutoff)
    d2i = {str(d): i for i, d in enumerate(uniq_dates)}
    c2j = {str(c): j for j, c in enumerate(uniq_codes)}
    ti = out[d_col].astype(str).map(d2i).to_numpy(np.int32)
    tj = out["code"].astype(str).str.zfill(6).map(c2j).to_numpy(np.int32)
    for k, m in mats.items():
        out[k] = m[ti, tj].astype(np.float32)
    eff = pd.to_numeric(out.get("d10_ret_per_rturn_x_clv", 0.0), errors="coerce").fillna(0.0).to_numpy(np.float32)
    # 2nd-order interaction: low-crowding / fresh-PM sweet spot × low-turnover absorption efficiency
    clean_bonus = np.where(
        out["d11_pm_newface_anti_old"].to_numpy() > 0.5,
        1.5,
        np.where((out["d11_fund_cnt"].to_numpy() <= 15.0) & (out["d11_pm_old_crowded_trap"].to_numpy() < 0.5), 1.0 + out["d11_fh_sweet_qoq"].to_numpy() * 0.5, 0.3),
    )
    out["d11_inst_clean_x_csec"] = (clean_bonus * np.clip(eff / 0.015, 0.0, 2.0)).astype(np.float32)
    return out
