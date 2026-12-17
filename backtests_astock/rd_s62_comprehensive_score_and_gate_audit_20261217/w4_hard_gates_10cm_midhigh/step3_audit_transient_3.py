#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_audit_transient_3.py — Strict effective-period-ONLY LOO gate audit for s_5ban, s_duli_kayidong, s_duli_4b (NO 5Y/M2)."""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
for p in (
    CUR,
    SIM / "scripts",
    SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge",
    SIM / "backtests_astock/rd_prewave_abn_t1t3_dev_20261215",
    SIM / "backtests_astock/rd_duli_kayidong_transient_20261215",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _w4_common as wc  # noqa: E402
import dual_core_temp_radar as dctr  # noqa: E402
import step1b_extract_tier0 as st0  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402
import _lib_prewave as lp  # noqa: E402
import _lib_sim as ls  # noqa: E402
import _lib_transient as lt  # noqa: E402
import s44_rules_engine as eng  # noqa: E402


def _eval_transient_slots(df: pd.DataFrame, cal_all: list[str], c3_ret: dict[str, float],
                          windows: list[tuple[str, str, str]], dt_col: str = "buy_date",
                          rank_col: str = "score") -> dict[str, dict[str, Any]]:
    """Single-slot non-overlapping chronological simulation + raw stats for transient windows (NO 5Y/M2)."""
    out: dict[str, dict[str, Any]] = {}
    t_sorted = df.sort_values([dt_col, rank_col, "code6"], ascending=[True, False, True], kind="mergesort") if not df.empty else df
    for wn, lo, hi in windows:
        cal_w = [d for d in cal_all if lo <= d <= hi]
        c3x = float(np.prod([1.0 + float(c3_ret.get(d, 0.0)) for d in cal_w])) if cal_w else 1.0
        sub = t_sorted[(t_sorted[dt_col] >= lo) & (t_sorted[dt_col] <= hi)] if not t_sorted.empty else pd.DataFrame()
        raw_s = wc.summarize_trades(sub["net_ret_080"].to_numpy(float) if not sub.empty else np.array([]))
        # Single-slot non-overlapping selection (cannot re-enter until exit_date < next buy_date or exit_hhmm==925 & next buy_hhmm>=925? Strict exit_date < buy_date)
        picked = []
        busy_until = ""
        for r in sub.itertuples(index=False):
            bd = str(getattr(r, dt_col))[:10]
            if bd <= busy_until:
                continue
            picked.append(r)
            busy_until = str(r.exit_date)[:10]
        ps = wc.summarize_trades(np.array([float(r.net_ret_080) for r in picked], dtype=float) if picked else np.array([]))
        # Daily NAV from mtm_pairs_080 / mtm_pairs_json
        d2i = {d: i for i, d in enumerate(cal_w)}
        m80 = np.ones(len(cal_w), dtype=np.float64)
        m120 = np.ones(len(cal_w), dtype=np.float64)
        for r in picked:
            pjson = getattr(r, "mtm_pairs_080_json", None) or getattr(r, "mtm_pairs_json", None)
            pairs = json.loads(pjson) if isinstance(pjson, str) else (pjson or [])
            vp = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in pairs if str(ds)[:10] in d2i]
            r80 = float(r.net_ret_080)
            r120 = wc.ret80_to_120(r80)
            rat = (1.0 + r120) / max(1e-8, 1.0 + r80)
            for ki, (ti, mv) in enumerate(vp):
                m80[ti] *= mv
                m120[ti] *= (mv * rat if ki == len(vp) - 1 else mv)
        nav80 = float(np.prod(m80)) if len(m80) else 1.0
        nav120 = float(np.prod(m120)) if len(m120) else 1.0
        cv120 = np.cumprod(m120)
        pk120 = np.maximum.accumulate(np.concatenate([[1.0], cv120]))[1:]
        mdd120 = float(np.min(cv120 / pk120 - 1.0) * 100.0) if len(cv120) else 0.0
        out[wn] = {
            "raw": raw_s, "slot": ps,
            "slot_nav80x": round(nav80, 4), "slot_nav120x": round(nav120, 4),
            "mdd120%": round(mdd120, 2), "c300x": round(c3x, 4),
            "ex300_120pp": round((nav120 - c3x) * 100.0, 2),
        }
    return out


def _pack_tr_row(strat: str, nm: str, desc: str, res_v: dict, res_b: dict,
                 windows: list[tuple[str, str, str]], blk_df: pd.DataFrame | None = None,
                 dt_col: str = "buy_date") -> dict[str, Any]:
    row: dict[str, Any] = {"strategy": strat, "variant": nm, "desc": desc}
    for wn, lo, hi in windows:
        v, b = res_v[wn], res_b[wn]
        row[f"{wn}_n_raw"] = v["raw"]["n"]
        row[f"{wn}_n_slot"] = v["slot"]["n"]
        row[f"{wn}_wr80"] = v["slot"]["wr80%"]
        row[f"{wn}_wr120"] = v["slot"]["wr120%"]
        row[f"{wn}_avg80"] = v["slot"]["avg80%"]
        row[f"{wn}_avg120"] = v["slot"]["avg120%"]
        row[f"{wn}_raw_avg80"] = v["raw"]["avg80%"]
        row[f"{wn}_nav80x"] = v["slot_nav80x"]
        row[f"{wn}_nav120x"] = v["slot_nav120x"]
        row[f"{wn}_d_nav120x"] = round(v["slot_nav120x"] / max(1e-9, b["slot_nav120x"]), 4)
        row[f"{wn}_mdd120"] = v["mdd120%"]
        row[f"{wn}_ex300_120pp"] = v["ex300_120pp"]
        row[f"{wn}_exTop2_avg80"] = v["slot"]["exTop2_avg80%"]
        if blk_df is not None:
            sub = blk_df[(blk_df[dt_col] >= lo) & (blk_df[dt_col] <= hi)] if not blk_df.empty else pd.DataFrame()
            bs = wc.summarize_trades(sub["net_ret_080"].to_numpy(float) if not sub.empty else np.array([]))
            row[f"blk_{wn}_n"] = bs["n"]
            row[f"blk_{wn}_wr80"] = bs["wr80%"]
            row[f"blk_{wn}_avg80"] = bs["avg80%"]
            row[f"blk_{wn}_l8_80"] = bs["l8_80%"]
    return row


def _extract_5ban_2026(sfc: pd.DataFrame, mkt_t_map: dict[str, float], max_gap: float = 0.055) -> pd.DataFrame:
    sub = sfc[sfc["mkt"].isin(["SH10", "SZ10"])].copy()
    c5_codes = sub.loc[(sub["date"] >= "2026-01-01") & (sub["streak"] >= 5) & (~sub["is_st"]), "code6"].unique()
    sub = sub[sub["code6"].isin(c5_codes)]
    idx_maps = dctr._load_indices()
    resets_map = dctr._load_severe_resets("2026-12-16")

    rows_5b: list[dict[str, Any]] = []
    for c6, g in sub.groupby("code6", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        dates, names, mkts = g["date"].to_numpy(), g["name"].to_numpy(), g["mkt"].to_numpy()
        opens, highs, closes = g["open"].to_numpy(float), g["high"].to_numpy(float), g["close"].to_numpy(float)
        adj_c, qfs, open_rets = g["adj_close"].to_numpy(float), g["qfq_factor"].to_numpy(float), g["open_ret"].to_numpy(float)
        amts, rfm = g["amt_yi"].to_numpy(float), g["real_free_mcap_yi"].to_numpy(float)
        t_nom, locks = g["turn_pct"].to_numpy(float), g["lock_top10_pct"].to_numpy(float)
        is_st, is_zt, is_yz, is_dt = g["is_st"].to_numpy(bool), g["is_zt"].to_numpy(bool), g["is_yizi"].to_numpy(bool), g["is_dt"].to_numpy(bool)
        streaks = g["streak"].to_numpy(np.int32)
        risk10, let10, halt10 = g["reg_risk_10d"].to_numpy(np.int32), g["reg_letter_10d"].to_numpy(np.int32), g["halt_10d"].to_numpy(np.int32)
        zdjk = g["zdjk_active"].to_numpy(bool)
        ex_short = "SH" if mkts[0] == "SH10" else "SZ"
        idx_m = idx_maps.get("sh000002" if ex_short == "SH" else "sz399107", {})
        r_dates = resets_map.get(c6, [])
        i = 0
        while i < n:
            if str(dates[i]) < "2026-01-01":
                i += 1
                continue
            if streaks[i] == 5 and (not is_st[i]):
                j = i + 1
                entry_idx = sig_idx = None
                while j < n:
                    if is_st[j]:
                        break
                    if (not is_yz[j]) and np.isfinite(open_rets[j]) and (open_rets[j] <= max_gap + 1e-8) and opens[j] > 0:
                        entry_idx, sig_idx = j, j - 1
                        break
                    if is_zt[j]:
                        j += 1
                    else:
                        break
                end_walk = entry_idx if entry_idx is not None else j
                while end_walk < n and streaks[end_walk] >= 5:
                    end_walk += 1
                if entry_idx is not None and sig_idx is not None:
                    e_adj = float(opens[entry_idx] / dctr._safe_qfq(qfs[entry_idx]))
                    hit = None
                    for k in range(entry_idx + 1, min(n, entry_idx + 4)):
                        p95 = dctr._calc_95_line(dates, closes, qfs, k, idx_m, r_dates, frozen_idx=k - 1)
                        if p95 is not None and highs[k] >= p95 + 0.01 - 1e-6:
                            fill_raw = max(opens[k], p95 + 0.01)
                            hit = (fill_raw / dctr._safe_qfq(qfs[k]), k, str(dates[k]), f"Day{k - entry_idx + 1}_DEV95")
                            break
                    if hit is None and entry_idx + 3 < n:
                        r4_i = entry_idx + 3
                        if not is_dt[r4_i]:
                            hit = (float(adj_c[r4_i]), r4_i, str(dates[r4_i]), "Day4_Close")
                        else:
                            for k_def in range(r4_i + 1, n):
                                if not (np.isfinite(adj_c[k_def - 1]) and np.isfinite(opens[k_def]) and opens[k_def] > 0):
                                    continue
                                dt_px = np.floor(adj_c[k_def - 1] * dctr._safe_qfq(qfs[k_def]) * 0.90 * 100.0 + 0.5) / 100.0
                                if not (is_dt[k_def] and opens[k_def] <= dt_px + 0.011 and (not np.isfinite(highs[k_def]) or highs[k_def] <= dt_px + 0.011)):
                                    hit = (float(opens[k_def] / dctr._safe_qfq(qfs[k_def])), k_def, str(dates[k_def]), "dt_defer_open")
                                    break
                    x_idx = hit[1] if hit else (n - 1)
                    ex_px = hit[0] if hit else float(adj_c[-1])
                    net_080 = (ex_px / e_adj) * (1.0 - 0.0080) - 1.0 if e_adj > 0 else np.nan
                    segs80 = st0._build_5b_mtm(dates, adj_c, entry_idx, x_idx, e_adj, ex_px, 0.0080)
                    lo5 = max(0, i - 4)
                    yz5 = is_yz[lo5 : i + 1]
                    reg_flag = int(dctr._reg_veto_row(int(risk10[sig_idx]), int(let10[sig_idx]), int(halt10[sig_idx]), bool(zdjk[sig_idx])))
                    rt_val = (amts[sig_idx] / rfm[sig_idx] * 100.0) if (np.isfinite(rfm[sig_idx]) and rfm[sig_idx] > 0) else t_nom[sig_idx]
                    rows_5b.append({
                        "code6": c6, "name": str(names[sig_idx]), "mkt": ex_short,
                        "signal_date": str(dates[sig_idx])[:10], "buy_date": str(dates[entry_idx])[:10],
                        "exit_date": str(dates[x_idx])[:10], "exit_reason": hit[3] if hit else "Pending_MTM",
                        "is_settled": hit is not None, "sig_streak": int(streaks[sig_idx]),
                        "yizi_cnt_5b": int(yz5.sum()), "entry_gap_pct": round(float(open_rets[entry_idx] * 100.0), 2),
                        "amt_yi_sig": round(float(amts[sig_idx]), 2), "score": float(amts[sig_idx]),
                        "real_turn_sig": round(float(rt_val), 2), "lock_pct_sig": round(float(locks[sig_idx]), 2) if np.isfinite(locks[sig_idx]) else np.nan,
                        "reg_any_flag": reg_flag, "mkt_t": float(mkt_t_map.get(str(dates[sig_idx])[:10], 0.0)),
                        "net_ret_080": float(net_080), "mtm_pairs_080_json": json.dumps(segs80),
                    })
                i = max(i + 1, end_walk)
            else:
                i += 1
    df5 = pd.DataFrame(rows_5b).sort_values(["buy_date", "amt_yi_sig", "code6"], ascending=[True, False, True]).reset_index(drop=True)
    hist: dict[str, list[tuple[str, float, int]]] = {"SZ": [], "SH": []}
    sw_list = []
    for r in df5.itertuples(index=False):
        settled = [x for x in sorted(hist[r.mkt], key=lambda x: x[0]) if x[0] < r.buy_date]
        sub_m = settled[-3:]
        if len(sub_m) < 2:
            on = False
        else:
            reg_c = sum(x[2] for x in sub_m)
            loss2 = all(x[1] < 0 for x in sub_m[-2:])
            loss3 = len(sub_m) == 3 and sum(1 for x in sub_m if x[1] > 0) <= 1 and float(np.mean([x[1] for x in sub_m])) < 0
            on = not (reg_c >= 2 or loss2 or loss3)
        sw_list.append(bool(on))
        if r.is_settled:
            hist[r.mkt].append((r.exit_date, float(r.net_ret_080), int(r.reg_any_flag)))
    df5["sw_26"] = sw_list
    tox = wc.classify_tox_notices_pit(list(zip(df5["signal_date"], df5["code6"])))
    df5 = df5.merge(tox, left_on=["signal_date", "code6"], right_on=["sig_date", "code6"], how="left")
    return df5


def audit_s5ban(cal_all: list[str], c3_ret: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly effective period 2026-07-01..2026-12-16 (small sample, NO 5Y/M2)."""
    t0 = time.time()
    cols = ["date", "code6", "name", "mkt", "is_st", "open", "high", "close", "adj_close", "qfq_factor",
            "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "lock_top10_pct",
            "is_zt", "is_yizi", "is_dt", "streak", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active"]
    sfc = pq.read_table(wc.SFC_PQ, columns=cols, filters=[("date", ">=", "2026-01-01")]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    shsz = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"])]
    mkt_t_map = (shsz.groupby("date")["amt_yi"].sum() / 10000.0).to_dict()

    df5 = _extract_5ban_2026(sfc, mkt_t_map, max_gap=0.055)
    df5_w = _extract_5ban_2026(sfc, mkt_t_map, max_gap=0.095)

    win5 = [("2026H2_07plus", "2026-07-01", "2026-12-16"), ("2026_10plus", "2026-10-01", "2026-12-16")]
    base_m = (df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & df5["sw_26"] & df5["mkt_t"].between(1.3, 2.2 - 1e-9)
    res_b = _eval_transient_slots(df5.loc[base_m], cal_all, c3_ret, win5)

    specs = [
        ("00_BASE_S61_PROD", "现役S6.1 (SZ, reg0, sw_26, mkt_t in [1.3T,2.2T), gap<=5.5%)", df5, base_m, None),
        ("G1_ADD_yizi_le2", "加 yizi_cnt_5b <= 2 (S6.0/W2C推荐)", df5, base_m & (df5["yizi_cnt_5b"] <= 2), df5.loc[base_m & (df5["yizi_cnt_5b"] > 2)]),
        ("G2_DROP_13T_lo", "拆除 1.3T 下界 (<2.2T)", df5, (df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & df5["sw_26"] & (df5["mkt_t"] < 2.2), df5.loc[(df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & df5["sw_26"] & (df5["mkt_t"] < 1.3)]),
        ("G3_DROP_22T_hi", "拆除 2.2T 上界 (>=1.3T)", df5, (df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & df5["sw_26"] & (df5["mkt_t"] >= 1.3), df5.loc[(df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & df5["sw_26"] & (df5["mkt_t"] >= 2.2)]),
        ("G4_DROP_AllMkt", "拆除 [1.3T,2.2T) 全市场放行", df5, (df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & df5["sw_26"], df5.loc[(df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & df5["sw_26"] & (~df5["mkt_t"].between(1.3, 2.2 - 1e-9))]),
        ("G5_MKT_12_22", "扰动 [1.2T, 2.2T)", df5, (df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & df5["sw_26"] & df5["mkt_t"].between(1.2, 2.2 - 1e-9), None),
        ("G6_MKT_13_20", "扰动 [1.3T, 2.0T)", df5, (df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & df5["sw_26"] & df5["mkt_t"].between(1.3, 2.0 - 1e-9), None),
        ("G7_MKT_13_25", "扰动 [1.3T, 2.5T)", df5, (df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & df5["sw_26"] & df5["mkt_t"].between(1.3, 2.5 - 1e-9), None),
        ("G8_DROP_SZ_only", "放开沪市主板 (SZ+SH)", df5, (df5["reg_any_flag"] == 0) & df5["sw_26"] & df5["mkt_t"].between(1.3, 2.2 - 1e-9), df5.loc[(df5["mkt"] == "SH") & (df5["reg_any_flag"] == 0) & df5["sw_26"] & df5["mkt_t"].between(1.3, 2.2 - 1e-9)]),
        ("G9_DROP_sw26", "拆除 SZ/SH 因果开关", df5, (df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & df5["mkt_t"].between(1.3, 2.2 - 1e-9), df5.loc[(df5["mkt"] == "SZ") & (df5["reg_any_flag"] == 0) & (~df5["sw_26"]) & df5["mkt_t"].between(1.3, 2.2 - 1e-9)]),
        ("G10_DROP_reg0", "拆除 reg_any_flag==0 监管门", df5, (df5["mkt"] == "SZ") & df5["sw_26"] & df5["mkt_t"].between(1.3, 2.2 - 1e-9), df5.loc[(df5["mkt"] == "SZ") & (df5["reg_any_flag"] > 0) & df5["sw_26"] & df5["mkt_t"].between(1.3, 2.2 - 1e-9)]),
        ("G11_GAP_95", "放开开盘 <=5.5% -> <=9.5%非一字", df5_w, (df5_w["mkt"] == "SZ") & (df5_w["reg_any_flag"] == 0) & df5_w["sw_26"] & df5_w["mkt_t"].between(1.3, 2.2 - 1e-9), None),
        ("G12_ADD_tox_evil", "叠加 90日毒丸(立案/减持/退市/问询)", df5, base_m & (~df5["tox_true_evil"].fillna(False)), df5.loc[base_m & df5["tox_true_evil"].fillna(False)]),
        ("G13_ADD_lock50", "叠加 锁仓>=50%硬门", df5, base_m & (df5["lock_pct_sig"].fillna(0) >= 50.0), df5.loc[base_m & (df5["lock_pct_sig"].fillna(0) < 50.0)]),
    ]
    rows = []
    for nm, desc, d_use, m_use, blk in specs:
        rv = _eval_transient_slots(d_use.loc[m_use], cal_all, c3_ret, win5)
        rows.append(_pack_tr_row("s_5ban", nm, desc, rv, res_b, win5, blk))
    print(f"[s_5ban DONE in {time.time()-t0:.1f}s] base_07plus_n={res_b['2026H2_07plus']['slot']['n']}", flush=True)
    return pd.DataFrame(rows), df5



def audit_duli_kayidong(cal_all: list[str], c3_ret: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly effective period 2026-10-01..2026-12-14 (small sample, NO 5Y/M2)."""
    t0 = time.time()
    bms, c3_px, _, _ = lp.load_indices()
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in cal_all], dtype=np.float64) for k in ("60", "00")}
    pool = pd.read_parquet(lt.PREV_PW / "_cache/prewave_mother_pool.parquet")
    pool_26 = pool[pool["t1_date"] >= "2026-10-01"].copy().reset_index(drop=True)
    tox = wc.classify_tox_notices_pit(list(zip(pool_26["sig_date"].astype(str), pool_26["code6"].astype(str).str.zfill(6))))
    pool_26["code6"] = pool_26["code6"].astype(str).str.zfill(6)
    pool_26 = pool_26.merge(tox, on=["sig_date", "code6"], how="left")

    oh = pd.read_parquet(lt.PREV_PW / "_cache/prewave_cand_ohlc.parquet")
    oh_26 = oh[oh["date"] >= "2026-09-01"].copy().reset_index(drop=True)
    stk_map = ls.build_stk_dict(oh_26, cal_all)

    def _sim_pool(mask: pd.Series, exit_cfg: dict[str, Any]) -> pd.DataFrame:
        sub = pool_26.loc[mask].copy()
        recs = []
        for r in sub.itertuples(index=False):
            if not r.t1_is_next_td:
                continue
            if r.t1_is_st or (r.t1_is_yizi and r.t1_is_zt) or r.t1_is_dt or r.t1_open_ret >= 0.095:
                continue
            stk = stk_map.get(r.code6)
            if not stk or r.t1_date not in stk["d2i"]:
                continue
            ex = ls.sim_trade_daily(stk, stk["d2i"][r.t1_date], False, imaps[r.code6[:2]], exit_cfg)
            if not ex.get("ok"):
                continue
            recs.append({
                **ex, "sig_date": r.sig_date, "code6": r.code6, "name": r.name,
                "score": float(r.t_amt_yi), "mkt_t": float(r.mkt_t),
                "streak": int(r.streak), "pre_stk": int(r.pre_stk), "gap_days": int(r.gap_days),
                "sp10_t": float(r.sp10_t), "sp30_t": float(r.sp30_t),
                "tox_true_evil": bool(getattr(r, "tox_true_evil", False)),
            })
        if not recs:
            return pd.DataFrame()
        return pd.DataFrame(recs).sort_values(["buy_date", "score", "code6"], ascending=[True, False, True]).drop_duplicates(["buy_date", "code6"]).reset_index(drop=True)

    win_kd = [("2026_10plus", "2026-10-01", "2026-12-16")]
    cfg_p02 = {"hold_cap": 2, "zt_ride": False, "abn_dev": 0.95, "weak_open_cut": -0.05}
    cfg_wc5 = {"hold_cap": 2, "zt_ride": False, "weak_open_cut": -0.05}

    m_mkt = pool_26["mkt_t"].between(1.3, 2.2 - 1e-9)
    m_stk = pool_26["streak"].isin([3, 4, 5])
    m_pw = pool_26["wave_class"] == "PreWave_1_8d"
    m_sp10 = (pool_26["sp10_t"] > 0.0) & (pool_26["sp10_t"] <= 12.0)
    m_sp30 = pool_26["sp30_t"] > 18.0
    m_reg = (~pool_26["t_zdjk_pit"].fillna(False)) & (pool_26["t_reg_letter_pit"].fillna(0) == 0) & (pool_26["t_halt_pit"].fillna(0) == 0)
    base_m = m_mkt & m_stk & m_pw & m_sp10 & m_sp30 & m_reg

    df_base = _sim_pool(base_m, cfg_p02)
    res_b = _eval_transient_slots(df_base, cal_all, c3_ret, win_kd)

    # Full simulated superset for fast blocked breakdown
    m_sup = (pool_26["streak"].between(3, 6)) & (pool_26["wave_class"].isin(["PreWave_1_8d", "Far_Washout_9_11d"]))
    df_sup = _sim_pool(m_sup, cfg_p02)

    specs = [
        ("00_BASE_P02_abn95", "现役P0.2 ([1.3T,2.2T), stk3..5, PW_1_8d, sp10<=12, sp30>18, reg0, abn95+WC5)", base_m, cfg_p02),
        ("00b_T2_Fix_WC5_exit", "研究对照退出: T2_Fix_WC5 (无95止盈)", base_m, cfg_wc5),
        ("G1_DROP_13T_lo", "拆除 1.3T 下界 (<2.2T)", (pool_26["mkt_t"] < 2.2) & m_stk & m_pw & m_sp10 & m_sp30 & m_reg, cfg_p02),
        ("G2_DROP_22T_hi", "拆除 2.2T 上界 (>=1.3T)", (pool_26["mkt_t"] >= 1.3) & m_stk & m_pw & m_sp10 & m_sp30 & m_reg, cfg_p02),
        ("G3_DROP_AllMkt", "拆除 [1.3T,2.2T) 全市场放行", m_stk & m_pw & m_sp10 & m_sp30 & m_reg, cfg_p02),
        ("G4_MKT_12_22", "扰动 [1.2T, 2.2T)", pool_26["mkt_t"].between(1.2, 2.2 - 1e-9) & m_stk & m_pw & m_sp10 & m_sp30 & m_reg, cfg_p02),
        ("G5_MKT_13_25", "扰动 [1.3T, 2.5T)", pool_26["mkt_t"].between(1.3, 2.5 - 1e-9) & m_stk & m_pw & m_sp10 & m_sp30 & m_reg, cfg_p02),
        ("G6_PW12_only", "收严前波 pre_stk in [1,2]", m_mkt & m_stk & m_pw & pool_26["pre_stk"].isin([1, 2]) & m_sp10 & m_sp30 & m_reg, cfg_p02),
        ("G7_PW_gap11", "放宽前波隔日 1..8d -> 1..11d", m_mkt & m_stk & pool_26["wave_class"].isin(["PreWave_1_8d", "Far_Washout_9_11d"]) & m_sp10 & m_sp30 & m_reg, cfg_p02),
        ("G8_STK_3_6", "放宽连板 3..5 -> 3..6板", m_mkt & pool_26["streak"].between(3, 6) & m_pw & m_sp10 & m_sp30 & m_reg, cfg_p02),
        ("G9_SP10_15", "放宽 sp10 <= 12% -> <= 15%", m_mkt & m_stk & m_pw & (pool_26["sp10_t"] > 0.0) & (pool_26["sp10_t"] <= 15.0) & m_sp30 & m_reg, cfg_p02),
        ("G10_DROP_sp10", "拆除 sp10 <= 12% (只留>0)", m_mkt & m_stk & m_pw & (pool_26["sp10_t"] > 0.0) & m_sp30 & m_reg, cfg_p02),
        ("G11_DROP_sp30", "拆除 sp30 > 18%", m_mkt & m_stk & m_pw & m_sp10 & m_reg, cfg_p02),
        ("G12_DROP_reg", "拆除 zdjk/letter/halt 监管门", m_mkt & m_stk & m_pw & m_sp10 & m_sp30, cfg_p02),
        ("G13_ADD_tox_evil", "叠加 90日毒丸过滤(立案/减持/退市/问询)", base_m & (~pool_26["tox_true_evil"].fillna(False)), cfg_p02),
    ]
    rows = []
    base_keys = set(zip(df_base["buy_date"], df_base["code6"])) if not df_base.empty else set()
    for nm, desc, mm, cfg in specs:
        dv = _sim_pool(mm, cfg)
        rv = _eval_transient_slots(dv, cal_all, c3_ret, win_kd)
        dv_keys = set(zip(dv["buy_date"], dv["code6"])) if not dv.empty else set()
        extra_keys = dv_keys - base_keys
        drop_keys = base_keys - dv_keys
        blk_df = dv[[(b, c) in extra_keys for b, c in zip(dv["buy_date"], dv["code6"])]] if extra_keys and not dv.empty else (
                 df_base[[(b, c) in drop_keys for b, c in zip(df_base["buy_date"], df_base["code6"])]] if drop_keys and not df_base.empty else None)
        rows.append(_pack_tr_row("s_duli_kayidong", nm, desc, rv, res_b, win_kd, blk_df))
    print(f"[s_duli_kayidong DONE in {time.time()-t0:.1f}s] base_10plus_n={res_b['2026_10plus']['slot']['n']}", flush=True)
    return pd.DataFrame(rows), df_sup


def audit_duli4b(cal_all: list[str], c3_ret: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly effective period 2026-10-01..2026-12-16 (spec start 2026-10-15; small sample, NO 5Y/M2)."""
    t0 = time.time()
    cols = ["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close",
            "adj_close", "qfq_factor", "open_ret", "ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
            "is_zt", "is_yizi", "is_dt", "streak", "reg_letter_10d", "halt_10d", "zdjk_active"]
    sfc = pq.read_table(wc.SFC_PQ, columns=cols, filters=[("date", ">=", "2026-08-15")]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    shsz = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"])]
    mkt_daily = shsz.groupby("date")["amt_yi"].sum().sort_index()
    mkt_t_map = (mkt_daily / 10000.0).to_dict()
    mkt_r20_map = (mkt_daily / mkt_daily.shift(1).rolling(20, min_periods=10).mean()).to_dict()

    ten = sfc[sfc["mkt"].isin(["SH10", "SZ10"])].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    c4_codes = ten.loc[(ten["date"] >= "2026-09-15") & (ten["streak"] == 4) & (~ten["is_st"]), "code6"].unique()
    ten = ten[ten["code6"].isin(c4_codes)]

    rows = []
    for c6, g in ten.groupby("code6", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        for i in range(1, n - 1):
            if str(g.at[i, "date"]) < "2026-10-01":
                continue
            if bool(g.at[i, "is_st"]) or bool(g.at[i - 1, "is_st"]):
                continue
            if int(g.at[i - 1, "streak"]) != 4 or (not bool(g.at[i - 1, "is_zt"])):
                continue
            if bool(g.at[i - 1, "zdjk_active"]) or int(g.at[i - 1, "halt_10d"]) > 0:
                continue
            pc = float(g.at[i, "pre_close"])
            if not (np.isfinite(pc) and pc > 0 and float(g.at[i, "close"]) > 0):
                continue
            op_ret = float(g.at[i, "open"]) / pc - 1.0
            hi_ret = float(g.at[i, "high"]) / pc - 1.0
            cl_ret = float(g.at[i, "close"]) / pc - 1.0
            rfm = float(g.at[i, "real_free_mcap_yi"])
            rt = (float(g.at[i, "amt_yi"]) / rfm * 100.0) if (np.isfinite(rfm) and rfm > 0) else float(g.at[i, "turn_pct"])
            # T+1 exit (both T+1 close and ZT ride)
            buy_adj = float(g.at[i, "adj_close"])
            if buy_adj <= 0 or (i + 1 >= n):
                continue
            # T+1 close (defer DT)
            k1 = i + 1
            while k1 < n - 1 and (bool(g.at[k1, "is_dt"]) and bool(g.at[k1, "is_yizi"]) or float(g.at[k1, "close"]) <= 0):
                k1 += 1
            ex_c1 = float(g.at[k1, "adj_close"])
            r_t1_80 = (ex_c1 / buy_adj) * (1.0 - 0.0080) - 1.0
            # ZT ride: if T+1 closes ZT, hold until non-ZT close
            kz = i + 1
            while kz < n - 1 and bool(g.at[kz, "is_zt"]):
                kz += 1
            while kz < n - 1 and (bool(g.at[kz, "is_dt"]) and bool(g.at[kz, "is_yizi"]) or float(g.at[kz, "close"]) <= 0):
                kz += 1
            ex_cz = float(g.at[kz, "adj_close"])
            r_ztr_80 = (ex_cz / buy_adj) * (1.0 - 0.0080) - 1.0

            def _segs(ex_i: int, ex_p: float) -> str:
                ps = [[str(g.at[i, "date"])[:10], 1.0]]
                pv = buy_adj
                for tk in range(i + 1, ex_i + 1):
                    if tk < ex_i:
                        cp = float(g.at[tk, "adj_close"])
                        ps.append([str(g.at[tk, "date"])[:10], float(cp / pv)])
                        pv = cp
                    else:
                        ps.append([str(g.at[tk, "date"])[:10], float((ex_p * (1.0 - 0.0080)) / pv)])
                return json.dumps(ps)

            t1_dt = str(g.at[i - 1, "date"])[:10]
            rows.append({
                "sig_date": t1_dt, "buy_date": str(g.at[i, "date"])[:10],
                "exit_date": str(g.at[kz, "date"])[:10], "exit_date_t1": str(g.at[k1, "date"])[:10],
                "code6": c6, "name": str(g.at[i, "name"]), "score": float(rt),
                "op_ret": op_ret * 100.0, "hi_ret": hi_ret * 100.0, "cl_ret": cl_ret * 100.0,
                "real_turn": float(rt), "t1_mkt_t": float(mkt_t_map.get(t1_dt, 0.0)),
                "mkt_ratio_20d": float(mkt_r20_map.get(t1_dt, 1.0)),
                "reg_letter_prev": int(g.at[i - 1, "reg_letter_10d"]),
                "reg_letter_cur": int(g.at[i, "reg_letter_10d"]),
                "zdjk_cur": bool(g.at[i, "zdjk_active"]),
                "net_ret_080": float(r_ztr_80), "r_t1_80": float(r_t1_80),
                "mtm_pairs_080_json": _segs(kz, ex_cz),
            })

    d4 = pd.DataFrame(rows).sort_values(["buy_date", "real_turn", "code6"], ascending=[True, False, True]).reset_index(drop=True)
    # Attach strict PIT A3/A4 spaces & tox on T-1 (sig_date)
    sp10_m, sp30_m = {}, {}
    for sd, grp in d4.groupby("sig_date", sort=False):
        ab = eng.compute_abn_spaces_batch(grp["code6"].unique().tolist(), sd)
        for c6, rec in ab.items():
            sp10_m[(sd, c6)], sp30_m[(sd, c6)] = float(rec["space_10d100"]), float(rec["space_30d200"])
    d4["sp10_t1"] = [sp10_m.get((sd, c6), 100.0) for sd, c6 in zip(d4["sig_date"], d4["code6"])]
    d4["sp30_t1"] = [sp30_m.get((sd, c6), 200.0) for sd, c6 in zip(d4["sig_date"], d4["code6"])]
    tox = wc.classify_tox_notices_pit(list(zip(d4["sig_date"], d4["code6"])))
    d4 = d4.merge(tox, on=["sig_date", "code6"], how="left")

    m_op = d4["op_ret"] < 5.0
    m_hi = d4["hi_ret"] < 9.5
    m_cl = (d4["cl_ret"] > -9.5) & (d4["cl_ret"] < 0.0)
    m_rt = d4["real_turn"] >= 40.0
    m_reg = (d4["reg_letter_prev"] == 0) & (~d4["zdjk_cur"])
    m_a34 = (d4["sp10_t1"] > 0.0) & (d4["sp30_t1"] > 15.0)
    m_tox = ~d4["tox_true_evil"].fillna(False)
    m_amt = d4["t1_mkt_t"].between(1.30, 1.85)
    m_vr = d4["mkt_ratio_20d"] <= 1.15
    base_m = m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_tox & m_amt & m_vr

    win4 = [("2026_1015plus", "2026-10-15", "2026-12-16"), ("2026_10plus", "2026-10-01", "2026-12-16")]
    res_b = _eval_transient_slots(d4.loc[base_m], cal_all, c3_ret, win4)

    specs = [
        ("00_BASE_PROD_ZTR", "现役V1.1全门([1.30T,1.85T], vr<=1.15, rt>=40, 绿收, a34, notox, ZTRide)", base_m, None),
        ("G1_DROP_amt_rng", "拆除 [1.30T,1.85T] 成交额区间 (仅留vr<=1.15)", m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_tox & m_vr, m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_tox & m_vr & (~m_amt)),
        ("G2_DROP_185T_hi", "拆除 1.85T 上界 (>=1.30T & vr<=1.15)", m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_tox & (d4["t1_mkt_t"] >= 1.30) & m_vr, m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_tox & (d4["t1_mkt_t"] > 1.85) & m_vr),
        ("G3_DROP_130T_lo", "拆除 1.30T 下界 (<=1.85T & vr<=1.15)", m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_tox & (d4["t1_mkt_t"] <= 1.85) & m_vr, m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_tox & (d4["t1_mkt_t"] < 1.30) & m_vr),
        ("G4_DROP_vr115", "拆除 vol_ratio<=1.15 (仅留[1.30T,1.85T])", m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_tox & m_amt, m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_tox & m_amt & (~m_vr)),
        ("G5_DROP_ALL_MACRO", "同时拆除 [1.30T,1.85T] 与 vr<=1.15 (全市场宏观放行)", m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_tox, m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_tox & (~(m_amt & m_vr))),
        ("G6_VR_125", "放宽 vol_ratio <= 1.15 -> <= 1.25", m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_tox & m_amt & (d4["mkt_ratio_20d"] <= 1.25), None),
        ("G7_AMT_120_200", "放宽成交额区间 [1.20T, 2.00T]", m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_tox & d4["t1_mkt_t"].between(1.20, 2.00) & m_vr, None),
        ("G8_DROP_rt40", "放宽 real_turn >= 40% -> >= 25%", m_op & m_hi & m_cl & (d4["real_turn"] >= 25.0) & m_reg & m_a34 & m_tox & m_amt & m_vr, m_op & m_hi & m_cl & d4["real_turn"].between(25.0, 40.0, inclusive="left") & m_reg & m_a34 & m_tox & m_amt & m_vr),
        ("G9_DROP_hi95", "拆除 冲5板未封限制 hi<9.5%", m_op & m_cl & m_rt & m_reg & m_a34 & m_tox & m_amt & m_vr, m_op & (~m_hi) & m_cl & m_rt & m_reg & m_a34 & m_tox & m_amt & m_vr),
        ("G10_DROP_green", "拆除 收绿限制 (允许收红未涨停)", m_op & m_hi & (d4["cl_ret"] > -9.5) & (d4["cl_ret"] < 9.5) & m_rt & m_reg & m_a34 & m_tox & m_amt & m_vr, m_op & m_hi & (d4["cl_ret"] >= 0.0) & (d4["cl_ret"] < 9.5) & m_rt & m_reg & m_a34 & m_tox & m_amt & m_vr),
        ("G11_DROP_a34", "拆除 A3/A4 异动空间门", m_op & m_hi & m_cl & m_rt & m_reg & m_tox & m_amt & m_vr, m_op & m_hi & m_cl & m_rt & m_reg & (~m_a34) & m_tox & m_amt & m_vr),
        ("G12_DROP_tox", "拆除 90日毒丸门", m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & m_amt & m_vr, m_op & m_hi & m_cl & m_rt & m_reg & m_a34 & (~m_tox) & m_amt & m_vr),
    ]
    rows = []
    for nm, desc, mm, bm in specs:
        rv = _eval_transient_slots(d4.loc[mm], cal_all, c3_ret, win4)
        rows.append(_pack_tr_row("s_duli_4b", nm, desc, rv, res_b, win4, d4.loc[bm] if bm is not None else None))
    print(f"[s_duli_4b DONE in {time.time()-t0:.1f}s] base_1015_n={res_b['2026_1015plus']['slot']['n']}", flush=True)
    return pd.DataFrame(rows), d4


def main() -> None:
    t0 = time.time()
    _, c3_px, c3_ret, _ = lp.load_indices()
    cal_all = sorted(c3_px.keys())

    df_5b_r, pool_5b = audit_s5ban(cal_all, c3_ret)
    df_kd_r, pool_kd = audit_duli_kayidong(cal_all, c3_ret)
    df_4b_r, pool_4b = audit_duli4b(cal_all, c3_ret)

    df_all = pd.concat([df_5b_r, df_kd_r, df_4b_r], ignore_index=True)
    df_all.to_csv(wc.OUT_DIR / "w4_transient3_gates.csv", index=False)
    pickle.dump({"s_5ban": pool_5b, "s_duli_kayidong": pool_kd, "s_duli_4b": pool_4b}, open(wc.CACHE_DIR / "w4_transient3_pools.pkl", "wb"))

    print(f"\n[Step 3 ALL DONE in {time.time()-t0:.1f}s]")
    print("=== s_5ban (2026-07+ Small Sample) ===")
    print(df_5b_r[["variant", "2026H2_07plus_n_slot", "2026H2_07plus_wr80", "2026H2_07plus_avg80", "2026H2_07plus_nav120x", "2026H2_07plus_mdd120", "blk_2026H2_07plus_n", "blk_2026H2_07plus_avg80"]].to_string(index=False))
    print("=== s_duli_kayidong (2026-10+ Small Sample) ===")
    print(df_kd_r[["variant", "2026_10plus_n_slot", "2026_10plus_wr80", "2026_10plus_avg80", "2026_10plus_nav120x", "2026_10plus_mdd120", "blk_2026_10plus_n", "blk_2026_10plus_avg80"]].to_string(index=False))
    print("=== s_duli_4b (2026-10-15+ Small Sample) ===")
    print(df_4b_r[["variant", "2026_1015plus_n_slot", "2026_1015plus_wr80", "2026_1015plus_avg80", "2026_1015plus_nav120x", "2026_1015plus_mdd120", "blk_2026_1015plus_n", "blk_2026_1015plus_avg80"]].to_string(index=False))


if __name__ == "__main__":
    main()
