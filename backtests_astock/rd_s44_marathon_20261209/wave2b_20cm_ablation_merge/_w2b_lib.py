#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b_lib.py — Wave 2B 20cm ablation, Wave1 clue enrichment & D15 evaluation helpers."""
from __future__ import annotations

import bisect
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
MARATHON_DIR = OUT_DIR.parent
W1C_DIR = MARATHON_DIR / "wave1c_abn_and_s4_refine"
W1B_DIR = MARATHON_DIR / "wave1b_kol_regime_structure"
W1A_DIR = MARATHON_DIR / "wave1a_kol_auction_micro"
S7C_DIR = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
DULI_DIR = SIM / "backtests_astock/rd_duli20cm_resonance_deep_dev_20261203"
PB20_DIR = SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
E5M_DIR = SIM / "backtests_astock/rd_20cm_l1_l2_independent_5m_exit_20261204"
ICE_DIR = SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209"
BW_DIR = SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204"
PWL_DIR = SIM / "backtests_astock/rd_20cm_unified_pwl_20261204"
W2_DIR = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"

for _p in (SIM / "scripts", W1C_DIR, W1B_DIR, S7C_DIR, PB20_DIR, U31_DIR, DULI_DIR, E5M_DIR, ICE_DIR, BW_DIR, PWL_DIR, W2_DIR, OUT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _wave1c_lib as wlib  # noqa: E402
import _u31_sim_lib as sl_u  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _u31_data_lib as pdl_u  # noqa: E402

EPOCHS_5Y = [
    ("Y21_24", "2021-01-04", "2024-12-31"),
    ("Y2025", "2025-01-01", "2025-12-31"),
    ("IS_21_25", "2021-01-04", "2025-12-31"),
    ("OOS_2026", "2026-01-01", "2026-12-03"),
    ("LAST_2Y", "2025-02-13", "2026-12-03"),
    ("FULL_5Y", "2021-01-04", "2026-12-03"),
]


def calc_slot1_5y_metrics(
    cands: pd.DataFrame,
    all_dts: list[str],
    adjc: dict[tuple[str, str], float],
    csi300: dict[str, float],
    csi1000: dict[str, float],
    epochs: list[tuple[str, str, str]] = EPOCHS_5Y,
    keep_picked: bool = False,
) -> dict[str, Any]:
    """D15-compliant 1-slot MTM evaluation across 5Y epochs at 80bps & 30bps."""
    out: dict[str, Any] = {}
    for ep, lo, hi in epochs:
        cal = [d for d in all_dts if lo <= d <= hi]
        cs = cands[(cands["dt"] >= lo) & (cands["dt"] <= hi)].copy() if not cands.empty else cands
        r80 = sl_u.simulate_unified_slots(cs, cal, adjc, csi300, csi1000, n_slots=1, fee_bps=80.0, mode="fifo")
        r30 = sl_u.simulate_unified_slots(cs, cal, adjc, csi300, csi1000, n_slots=1, fee_bps=30.0, mode="fifo")
        ew80 = sl_u.calc_daily_ew_stats(cs, fee_bps=80.0)
        pk80 = r80["picked_df"]
        arr80 = pk80["net_ret"].to_numpy(float) if not pk80.empty else np.array([], float)
        ex3_x80 = float(np.prod(1.0 + np.sort(arr80)[:-3])) if len(arr80) > 3 else 1.0
        rec = {
            "n": int(r80["n"]), "wr80%": round(float(r80["wr_pct"]), 1),
            "avg80%": round(float(r80["mean_pct"]), 2), "avg30%": round(float(r30["mean_pct"]), 2),
            "nav80x": round(float(r80["nav"]), 4), "nav30x": round(float(r30["nav"]), 4),
            "ex3_80x": round(ex3_x80, 4),
            "mdd80%": round(float(r80["mdd_pct"]), 2), "cal80": round(float(r80["calmar"]), 2),
            "c300_ex80_pp": round(float(r80["csi300_excess_pp"]), 1),
            "ew80_n": int(ew80["n"]), "ew80_avg%": round(float(ew80["mean_pct"]), 2),
        }
        if keep_picked:
            rec["_picked80"] = pk80
        out[ep] = rec
    return out


def attach_5y_c2_and_sfc(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Bulk-compute strictly <= sig_date C2 (fund_same_chg, hn_chg_pct, brok_orgs90, sv_org_60d) & SFC extras."""
    u_pairs = sorted({(str(sd)[:10], str(c6).zfill(6)) for sd, c6 in pairs if sd and str(sd)[:4].isdigit() and c6})
    need_by_c6: dict[str, list[str]] = defaultdict(list)
    for sd, c6 in u_pairs:
        need_by_c6[c6].append(sd)
    t_codes = sorted(need_by_c6.keys())
    res: dict[tuple[str, str], dict[str, float]] = {
        p: {"fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0, "sv_org_60d": 0.0,
            "prev_turn_pct": np.nan, "prev_amt_yi": np.nan, "prev_amt_ratio_20d": np.nan, "rzye_chg20": 0.0}
        for p in u_pairs
    }
    # 1. SFC extras on sig_date (T-1)
    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "turn_pct", "amt_yi", "amt_20d_mean", "rzye_yi"],
        filters=[("code6", "in", t_codes)],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort")
    sfc["rzye_prev20"] = sfc.groupby("code6")["rzye_yi"].shift(20)
    sfc["rzye_chg20"] = np.where(sfc["rzye_prev20"] > 0.1, sfc["rzye_yi"] / sfc["rzye_prev20"] - 1.0, 0.0)
    for r in sfc.itertuples(index=False):
        k = (r.date, r.code6)
        if k in res:
            a20 = float(r.amt_20d_mean) if pd.notna(r.amt_20d_mean) and r.amt_20d_mean > 0 else np.nan
            res[k]["prev_turn_pct"] = float(r.turn_pct) if pd.notna(r.turn_pct) else np.nan
            res[k]["prev_amt_yi"] = float(r.amt_yi) if pd.notna(r.amt_yi) else np.nan
            res[k]["prev_amt_ratio_20d"] = float(r.amt_yi) / a20 if (pd.notna(r.amt_yi) and pd.notna(a20)) else np.nan
            res[k]["rzye_chg20"] = float(r.rzye_chg20) if pd.notna(r.rzye_chg20) else 0.0

    # 2. Fund same-scope delta (H1/FY vs H1/FY, Q1/Q3 vs Q1/Q3, strictly <= sig_date)
    fh = pd.read_parquet(SIM / "data/a_fund_holdings_pit_2015_2026.parquet", columns=["code", "report_date", "pit_avail_date", "fund_cnt"])
    fh["c6"] = fh["code"].astype(str).str[-6:].str.zfill(6)
    fh = fh[fh["c6"].isin(t_codes)].copy()
    fh["av"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["rd"] = fh["report_date"].astype(str).str[:10]
    fh["is_full"] = fh["rd"].str[5:7].isin(["06", "12"])
    fh = fh.sort_values(["c6", "rd", "av"])
    for c6, g in fh.groupby("c6", sort=False):
        for sd in need_by_c6[c6]:
            sub = g[g["av"] <= sd]
            if sub.empty:
                continue
            lat = sub.iloc[-1]
            prev = sub[(sub["is_full"] == lat["is_full"]) & (sub["rd"] < lat["rd"])]
            if not prev.empty and pd.notna(lat["fund_cnt"]) and pd.notna(prev.iloc[-1]["fund_cnt"]):
                res[(sd, c6)]["fund_same_chg"] = float(lat["fund_cnt"]) - float(prev.iloc[-1]["fund_cnt"])

    # 3. Holder num chg pct (strictly pit_avail_date <= sig_date)
    hn = pd.read_parquet(SIM / "data/attention_pit/holder_num_pit_2021_2026.parquet", columns=["code6", "pit_avail_date", "end_date", "holder_num_chg_pct"])
    hn["c6"] = hn["code6"].astype(str).str[-6:].str.zfill(6)
    hn = hn[hn["c6"].isin(t_codes)].copy()
    hn["av"] = hn["pit_avail_date"].astype(str).str[:10]
    hn["ed"] = hn["end_date"].astype(str).str[:10]
    hn = hn.sort_values(["c6", "ed", "av"])
    for c6, g in hn.groupby("c6", sort=False):
        for sd in need_by_c6[c6]:
            sub = g[g["av"] <= sd]
            if not sub.empty and pd.notna(sub.iloc[-1]["holder_num_chg_pct"]):
                res[(sd, c6)]["hn_chg_pct"] = float(sub.iloc[-1]["holder_num_chg_pct"])

    # 4. Broker reports 90d org count & Inst survey 60d org count
    br = pd.read_parquet(SIM / "data/a_broker_reports_5y_pit.parquet", columns=["publish_date", "code", "org_name"])
    br["c6"] = br["code"].astype(str).str.replace(r"\D", "", regex=True).str[-6:].str.zfill(6)
    br = br[br["c6"].isin(t_codes)].copy()
    br["pd"] = br["publish_date"].astype(str).str[:10]
    for c6, g in br.groupby("c6", sort=False):
        pds = g["pd"].to_numpy()
        orgs = g["org_name"].astype(str).to_numpy()
        for sd in need_by_c6[c6]:
            lo90 = (pd.Timestamp(sd) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
            m = (pds >= lo90) & (pds <= sd)
            if m.any():
                res[(sd, c6)]["brok_orgs90"] = float(len(set(orgs[m])))

    sv = pd.read_parquet(SIM / "data/attention_pit/inst_survey_pit_2021_2026.parquet", columns=["code6", "pit_avail_date", "survey_date", "org_cnt"])
    sv["c6"] = sv["code6"].astype(str).str[-6:].str.zfill(6)
    sv = sv[sv["c6"].isin(t_codes)].copy()
    sv["av"] = sv["pit_avail_date"].astype(str).str[:10]
    sv["sd"] = sv["survey_date"].astype(str).str[:10]
    sv["oc"] = pd.to_numeric(sv["org_cnt"], errors="coerce").fillna(0.0)
    for c6, g in sv.groupby("c6", sort=False):
        avs, sds, ocs = g["av"].to_numpy(), g["sd"].to_numpy(), g["oc"].to_numpy()
        for sd in need_by_c6[c6]:
            lo59 = (pd.Timestamp(sd) - pd.Timedelta(days=59)).strftime("%Y-%m-%d")
            m = (avs <= sd) & (sds >= lo59) & (sds <= sd)
            if m.any():
                res[(sd, c6)]["sv_org_60d"] = float(ocs[m].sum())

    rows = [{"sig_date": k[0], "c6": k[1], **v} for k, v in res.items()]
    return pd.DataFrame(rows)


def sim_extra_20cm_exits(
    df: pd.DataFrame,
    daily_idx: dict[str, Any],
    mkt_risk: dict[str, bool],
    stk_inst: dict[tuple[str, str], float],
    bars_map: dict[tuple[str, str], np.ndarray] | None = None,
) -> pd.DataFrame:
    """Compute alternative daily & 5m exits (30bps & 80bps) cleanly on df."""
    out = df.copy()
    modes = ["t1_close", "simple2", "t3_close", "d3_ztride", "d4_close", "d4_ztride", "ma5_trail", "peak20_dd9_ma5"]
    cols_r: dict[str, list[float]] = {}
    cols_ed: dict[str, list[str]] = {}
    for m in modes:
        cols_r[f"ex_{m}_r80"], cols_r[f"ex_{m}_r30"], cols_ed[f"ex_{m}_ed"] = [], [], []
    cols_r["ex_v11_r80"], cols_r["ex_v11_r30"], cols_ed["ex_v11_ed"] = [], [], []
    if bars_map is not None:
        cols_r["ex_1345_r80"], cols_r["ex_1345_r30"], cols_ed["ex_1345_ed"] = [], [], []

    for dt_s, c6 in zip(out["dt"].astype(str).str[:10], out["c6"].astype(str).str.zfill(6)):
        dc = daily_idx.get(c6)
        ok = dc is not None and dt_s in dc["d2i"]
        for m in modes:
            if not ok:
                cols_r[f"ex_{m}_r80"].append(np.nan); cols_r[f"ex_{m}_r30"].append(np.nan); cols_ed[f"ex_{m}_ed"].append(dt_s)
                continue
            b0 = dc["d2i"][dt_s]
            n = len(dc["dates"])
            if m in ("d3_ztride", "d4_ztride") and bool(dc["is_zt"][b0]):
                ex30 = sel.sim_20cm_exit(dc, dt_s, mode="simple2", fee=0.0030, entry_type="open")
            elif m == "d3_ztride":
                ex30 = sel.sim_20cm_exit(dc, dt_s, mode="t3_close", fee=0.0030, entry_type="open")
            elif m == "d4_ztride":
                # D4 = b0 + 3 (note sel.sim_20cm_exit t3_close is b0+3, i.e., D4!)
                ex30 = sel.sim_20cm_exit(dc, dt_s, mode="t3_close", fee=0.0030, entry_type="open")
            elif m == "d4_close":
                ex30 = sel.sim_20cm_exit(dc, dt_s, mode="t3_close", fee=0.0030, entry_type="open")
            elif m == "t3_close":
                # D3 = b0 + 2 (2 trading days after D1 open)
                k2 = min(b0 + 2, n - 1)
                kd = k2
                while kd < n - 1 and bool(dc["is_dt_exact"][kd]):
                    kd += 1
                b_px = float(dc["ao"][b0])
                s_px = float(dc["ao"][kd]) if (kd > k2 and not bool(dc["is_yizi_dt"][kd])) else float(dc["ac"][kd])
                r30 = (s_px / b_px) * (1.0 - 0.0030) - 1.0 if b_px > 0 else np.nan
                ex30 = {"exit_date": dc["dates"][kd], "net_ret": r30}
            else:
                ex30 = sel.sim_20cm_exit(dc, dt_s, mode=m, fee=0.0030, entry_type="open")
            r30_v = float(ex30["net_ret"])
            r80_v = (1.0 + r30_v) / 0.997 * 0.992 - 1.0 if np.isfinite(r30_v) else np.nan
            cols_r[f"ex_{m}_r30"].append(r30_v); cols_r[f"ex_{m}_r80"].append(r80_v); cols_ed[f"ex_{m}_ed"].append(str(ex30["exit_date"])[:10])
        if not ok:
            cols_r["ex_v11_r80"].append(np.nan); cols_r["ex_v11_r30"].append(np.nan); cols_ed["ex_v11_ed"].append(dt_s)
        else:
            ed_v, r30_v = pdl_u.sim_v11_4branch_exit(dc, dt_s, mkt_risk, stk_inst, c6, fee=0.0030, tp_buf=0.0030)
            r80_v = (1.0 + r30_v) / 0.997 * 0.992 - 1.0 if np.isfinite(r30_v) else np.nan
            cols_r["ex_v11_r30"].append(float(r30_v)); cols_r["ex_v11_r80"].append(float(r80_v)); cols_ed["ex_v11_ed"].append(str(ed_v)[:10])
        if bars_map is not None:
            if (not ok) or (dc["d2i"][dt_s] + 1 >= len(dc["dates"])):
                cols_r["ex_1345_r80"].append(np.nan); cols_r["ex_1345_r30"].append(np.nan); cols_ed["ex_1345_ed"].append(dt_s)
            else:
                b0 = dc["d2i"][dt_s]; n = len(dc["dates"]); b_px = float(dc["ao"][b0])
                k = b0 + 1
                if bool(dc["is_zt"][b0]):
                    while k < n - 1 and (k - b0) < 10 and bool(dc["is_zt"][k]):
                        k += 1
                dk = dc["dates"][k]; pre_c = float(dc["close"][k - 1]); zt_px = round(pre_c * 1.20, 2); dt_px = round(pre_c * 0.80, 2)
                arr = bars_map.get((c6, dk))
                used_5m = False
                if arr is not None and len(arr) >= 2 and not bool(dc["is_yizi_dt"][k]):
                    pre_bars = arr[arr[:, 0] <= 1345]
                    if len(pre_bars) > 0:
                        px_45 = float(pre_bars[-1, 4])
                        if (px_45 < zt_px - 0.011) and (px_45 > dt_px + 0.011):
                            s_adj = px_45 * float(dc["adjf"][k])
                            r30_v = (s_adj / b_px) * 0.997 - 1.0
                            r80_v = (s_adj / b_px) * 0.992 - 1.0
                            cols_r["ex_1345_r30"].append(r30_v); cols_r["ex_1345_r80"].append(r80_v); cols_ed["ex_1345_ed"].append(dk)
                            used_5m = True
                if not used_5m:
                    ex30 = sel.sim_20cm_exit(dc, dt_s, mode="simple2", fee=0.0030, entry_type="open")
                    r30_v = float(ex30["net_ret"])
                    r80_v = (1.0 + r30_v) / 0.997 * 0.992 - 1.0 if np.isfinite(r30_v) else np.nan
                    cols_r["ex_1345_r30"].append(r30_v); cols_r["ex_1345_r80"].append(r80_v); cols_ed["ex_1345_ed"].append(str(ex30["exit_date"])[:10])
    for k, v in {**cols_r, **cols_ed}.items():
        out[k] = v
    return out
