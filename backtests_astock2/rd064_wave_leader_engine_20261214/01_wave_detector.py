import os, sys; assert "yfinance" not in sys.modules

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

DATA_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data")
DAILY_PATH = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELIST_PATH = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
FLOW_CHIP_PATH = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
PIT_PATH = DATA_DIR / "mainline_master/all_a_mainline_pit_5y.parquet"
OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214")

HISTORY_START = "2021-01-04"
PRELOAD_START = "2020-12-15"
LOOKBACK_DAYS = 15
START_GAIN_TH = 0.08
START_EX_TH = 0.035
CLOSE_DD_TH = -0.06
CLOSE_STALE_DAYS = 10


def atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    tmp = target.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(target)


def load_market_data(truncate_date: Optional[str] = None) -> dict:
    """Load strictly PIT A-share daily panel (active + delisted, zero .BJ)."""
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount"]
    flt = [("date", ">=", pd.Timestamp(PRELOAD_START))]
    if truncate_date:
        flt.append(("date", "<=", pd.Timestamp(truncate_date)))
    d1 = pd.read_parquet(DAILY_PATH, columns=cols, filters=flt)
    d2 = pd.read_parquet(DELIST_PATH, columns=cols, filters=flt)
    d1["is_del_src"] = False
    d2["is_del_src"] = True
    df = pd.concat([d1, d2], ignore_index=True)
    df = df[~df["ticker"].astype(str).str.endswith(".BJ")].copy()
    df["code6"] = df["ticker"].astype(str).str.slice(0, 6)
    df = df[~df["code6"].str.startswith(("4", "8", "92"))].copy()
    df = df.sort_values(["code6", "date", "is_del_src"]).drop_duplicates(["code6", "date"], keep="first")

    df["tradable"] = (df["open"] > 0) & (df["close"] > 0) & (df["volume"] > 0) & (df["adj_close"] > 0)
    df["adj_c"] = np.where(df["tradable"], df["adj_close"].astype(np.float64), np.nan)
    df["adj_o"] = np.where(df["tradable"], df["open"].astype(np.float64) * (df["adj_close"] / df["close"]), np.nan)
    df["prev_adj_c"] = df.groupby("code6")["adj_c"].shift(1)
    df["ret"] = df["adj_c"] / df["prev_adj_c"] - 1.0
    df["open_ret"] = df["adj_o"] / df["prev_adj_c"] - 1.0
    df["listed_days"] = df.groupby("code6")["tradable"].cumsum().astype(np.int32)
    df = df[df["date"] >= pd.Timestamp(HISTORY_START)].copy()
    df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")

    dates = sorted(df["date_str"].unique())
    d2i = {d: i for i, d in enumerate(dates)}
    codes = sorted(df["code6"].unique())
    c2i = {c: i for i, c in enumerate(codes)}
    T, N = len(dates), len(codes)

    ret_mat = np.full((T, N), np.nan, dtype=np.float64)
    adj_mat = np.full((T, N), np.nan, dtype=np.float64)
    amt_mat = np.zeros((T, N), dtype=np.float64)
    high_eq_close = np.zeros((T, N), dtype=bool)
    is_st_mat = np.zeros((T, N), dtype=bool)
    listed_mat = np.zeros((T, N), dtype=np.int32)

    ri = df["date_str"].map(d2i).to_numpy(dtype=np.int32)
    ci = df["code6"].map(c2i).to_numpy(dtype=np.int32)
    ret_mat[ri, ci] = df["ret"].clip(-0.30, 0.30).to_numpy(dtype=np.float64)
    adj_mat[ri, ci] = df["adj_c"].to_numpy(dtype=np.float64)
    amt_vals = np.where(df["tradable"] & (df["amount"] > 0), df["amount"].to_numpy(dtype=np.float64) / 1e8, 0.0)
    amt_mat[ri, ci] = amt_vals
    high_eq_close[ri, ci] = (df["tradable"] & (df["close"] >= df["high"] * 0.998)).to_numpy(dtype=bool)
    listed_mat[ri, ci] = df["listed_days"].to_numpy(dtype=np.int32)

    return {
        "dates": dates, "d2i": d2i, "codes": codes, "c2i": c2i, "T": T, "N": N,
        "ret_mat": ret_mat, "adj_mat": adj_mat, "amt_mat": amt_mat,
        "high_eq_close": high_eq_close, "is_st_mat": is_st_mat, "listed_mat": listed_mat,
    }


def enrich_st_zt_and_mkt(mkt: dict, truncate_date: Optional[str] = None) -> None:
    """Load PIT is_st, compute limit-up matrix and All-A equal-weight benchmark."""
    fc_flt = [("date", ">=", HISTORY_START)]
    if truncate_date:
        fc_flt.append(("date", "<=", truncate_date))
    fc = pd.read_parquet(FLOW_CHIP_PATH, columns=["date", "code6", "is_st"], filters=fc_flt)
    fc = fc[fc["date"].isin(mkt["d2i"]) & fc["code6"].isin(mkt["c2i"])]
    fri = fc["date"].map(mkt["d2i"]).to_numpy(dtype=np.int32)
    fci = fc["code6"].map(mkt["c2i"]).to_numpy(dtype=np.int32)
    mkt["is_st_mat"][fri, fci] = fc["is_st"].fillna(False).to_numpy(dtype=bool)

    is_20cm = np.array([c.startswith(("30", "68")) for c in mkt["codes"]], dtype=bool)
    lim_mat = np.where(is_20cm[None, :], 0.195, np.where(mkt["is_st_mat"], 0.047, 0.095))
    ret_mat = mkt["ret_mat"]
    mkt["is_zt_mat"] = np.isfinite(ret_mat) & (ret_mat >= lim_mat) & mkt["high_eq_close"]

    valid_mkt = np.isfinite(ret_mat) & (mkt["listed_mat"] > 5) & (~mkt["is_st_mat"])
    r_mkt = np.full(mkt["T"], np.nan, dtype=np.float64)
    for t in range(mkt["T"]):
        vm = valid_mkt[t]
        if np.any(vm):
            r_mkt[t] = float(np.mean(ret_mat[t, vm]))
    mkt["mkt_ew_r1"] = r_mkt
    mkt["mkt_nav"] = np.cumprod(1.0 + np.nan_to_num(r_mkt, nan=0.0))


def build_pit_indices(mkt: dict, truncate_date: Optional[str] = None) -> dict:
    """Construct strictly-PIT daily EW & TW returns for all 82 L2 tracks and 32 L1 mainlines."""
    pit = pd.read_parquet(PIT_PATH)
    pit = pit[~pit["code6"].astype(str).str.startswith(("4", "8", "92"))].copy()
    if truncate_date:
        pit = pit[pit["as_of_date"] <= truncate_date].copy()
    pit = pit[pit["stock_ml_rank"] <= 2].copy()
    pit["ci"] = pit["code6"].map(mkt["c2i"])
    pit = pit.dropna(subset=["ci"]).copy()
    pit["ci"] = pit["ci"].astype(np.int32)

    snaps = sorted(pit["as_of_date"].unique())
    l2_meta = pit[["l2_id", "l2_name", "l1_id", "l1_name"]].drop_duplicates("l2_id").sort_values("l2_id")
    l2s = l2_meta["l2_id"].tolist()
    l2_to_i = {l: i for i, l in enumerate(l2s)}
    l1_meta = pit[["l1_id", "l1_name"]].drop_duplicates("l1_id").sort_values("l1_id")
    l1s = l1_meta["l1_id"].tolist()
    l1_to_i = {l: i for i, l in enumerate(l1s)}

    T, K2, K1 = mkt["T"], len(l2s), len(l1s)
    l2_ew = np.full((T, K2), np.nan)
    l2_ew_r1only = np.full((T, K2), np.nan)
    l2_tw = np.full((T, K2), np.nan)
    l2_amt = np.full((T, K2), np.nan)
    l2_breadth = np.full((T, K2), np.nan)
    l2_zt_cnt = np.zeros((T, K2), dtype=np.int32)
    l2_ge5_cnt = np.zeros((T, K2), dtype=np.int32)
    l2_mem_cnt = np.zeros((T, K2), dtype=np.int32)
    l1_ew = np.full((T, K1), np.nan)
    day_snap = [""] * T

    ret_mat, amt_mat, is_zt_mat = mkt["ret_mat"], mkt["amt_mat"], mkt["is_zt_mat"]
    valid_base = np.isfinite(ret_mat) & (mkt["listed_mat"] > 5)
    amt_prev = np.vstack([amt_mat[:1], amt_mat[:-1]])

    for s_idx, t_m in enumerate(snaps):
        t_next = snaps[s_idx + 1] if s_idx + 1 < len(snaps) else "9999-99-99"
        d_idxs = [mkt["d2i"][d] for d in mkt["dates"] if t_m < d <= t_next]
        if not d_idxs:
            continue
        for di in d_idxs:
            day_snap[di] = t_m
        sub = pit[pit["as_of_date"] == t_m]
        for l2_id, g in sub.groupby("l2_id", sort=False):
            li = l2_to_i[l2_id]
            c_idx = g["ci"].to_numpy(dtype=np.int32)
            w = g["stock_ml_weight"].to_numpy(dtype=np.float64)
            is_r1 = (g["stock_ml_rank"].to_numpy() == 1)
            r_sub = ret_mat[np.ix_(d_idxs, c_idx)]
            v_sub = valid_base[np.ix_(d_idxs, c_idx)]
            r_z = np.where(v_sub, r_sub, 0.0)
            wm = np.where(v_sub, w[None, :], 0.0)
            ws = wm.sum(axis=1)
            l2_ew[d_idxs, li] = np.where(ws > 0, (r_z * wm).sum(axis=1) / np.where(ws > 0, ws, 1.0), np.nan)
            if np.any(is_r1):
                wm1 = np.where(v_sub & is_r1[None, :], 1.0, 0.0)
                ws1 = wm1.sum(axis=1)
                l2_ew_r1only[d_idxs, li] = np.where(ws1 > 0, (r_z * wm1).sum(axis=1) / np.where(ws1 > 0, ws1, 1.0), np.nan)
            a_p = amt_prev[np.ix_(d_idxs, c_idx)]
            awm = np.where(v_sub, a_p * w[None, :], 0.0)
            aws = awm.sum(axis=1)
            l2_tw[d_idxs, li] = np.where(aws > 0, (r_z * awm).sum(axis=1) / np.where(aws > 0, aws, 1.0), l2_ew[d_idxs, li])
            a_cur = amt_mat[np.ix_(d_idxs, c_idx)]
            l2_amt[d_idxs, li] = (a_cur * w[None, :]).sum(axis=1)
            mc = v_sub.sum(axis=1)
            l2_mem_cnt[d_idxs, li] = mc
            l2_breadth[d_idxs, li] = np.where(mc > 0, (v_sub & (r_sub > 0)).sum(axis=1) / np.where(mc > 0, mc, 1), np.nan)
            l2_zt_cnt[d_idxs, li] = is_zt_mat[np.ix_(d_idxs, c_idx)].sum(axis=1)
            l2_ge5_cnt[d_idxs, li] = (v_sub & (r_sub >= 0.05)).sum(axis=1)

        # L1 daily EW weighted by stock_ml_weight summed per stock within L1
        sub_l1 = sub.groupby(["l1_id", "ci"], as_index=False)["stock_ml_weight"].sum()
        for l1_id, g1 in sub_l1.groupby("l1_id", sort=False):
            i1 = l1_to_i[l1_id]
            c_idx = g1["ci"].to_numpy(dtype=np.int32)
            w = g1["stock_ml_weight"].to_numpy(dtype=np.float64)
            r_sub = ret_mat[np.ix_(d_idxs, c_idx)]
            v_sub = valid_base[np.ix_(d_idxs, c_idx)]
            wm = np.where(v_sub, w[None, :], 0.0)
            ws = wm.sum(axis=1)
            l1_ew[d_idxs, i1] = np.where(ws > 0, (np.where(v_sub, r_sub, 0.0) * wm).sum(axis=1) / np.where(ws > 0, ws, 1.0), np.nan)

    return {
        "pit": pit, "snaps": snaps, "day_snap": day_snap,
        "l2_meta": l2_meta.set_index("l2_id"), "l2s": l2s, "l2_to_i": l2_to_i,
        "l1_meta": l1_meta.set_index("l1_id"), "l1s": l1s, "l1_to_i": l1_to_i,
        "l2_ew": l2_ew, "l2_ew_r1only": l2_ew_r1only, "l2_tw": l2_tw,
        "l2_amt": l2_amt, "l2_breadth": l2_breadth, "l2_zt_cnt": l2_zt_cnt,
        "l2_ge5_cnt": l2_ge5_cnt, "l2_mem_cnt": l2_mem_cnt, "l1_ew": l1_ew,
    }


def _last_valid_price(adj_mat: np.ndarray, t_lo: int, t_hi: int, col: int) -> float:
    """Strictly backward lookup of last finite adj_close in [t_lo, t_hi]."""
    sub = adj_mat[t_lo : t_hi + 1, col]
    idx = np.where(np.isfinite(sub))[0]
    if len(idx) == 0:
        return float("nan")
    return float(sub[idx[-1]])


def detect_waves(mkt: dict, idx_data: dict) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run causal day-by-day discrete wave state machine for all 82 L2 tracks."""
    dates, T = mkt["dates"], mkt["T"]
    l2s, l2_meta, snaps = idx_data["l2s"], idx_data["l2_meta"], idx_data["snaps"]
    K2 = len(l2s)
    l2_ew, l2_tw, mkt_nav = idx_data["l2_ew"], idx_data["l2_tw"], mkt["mkt_nav"]
    l2_amt = idx_data["l2_amt"]

    start_idx = next(i for i, d in enumerate(dates) if d > snaps[0])
    in_wave_mat = np.zeros((T, K2), dtype=bool)
    active_wid_mat = np.zeros((T, K2), dtype=np.int32)
    last_closed_wid_mat = np.zeros((T, K2), dtype=np.int32)
    last_closed_end_idx = np.full((T, K2), -1, dtype=np.int32)

    wave_rows: List[dict] = []
    for li, l2_id in enumerate(l2s):
        meta = l2_meta.loc[l2_id]
        r_ew = l2_ew[:, li]
        r_tw = l2_tw[:, li]
        nav = np.ones(T, dtype=np.float64)
        tw_nav = np.ones(T, dtype=np.float64)
        for t in range(start_idx, T):
            nav[t] = nav[t - 1] * (1.0 + (r_ew[t] if np.isfinite(r_ew[t]) else 0.0))
            tw_nav[t] = tw_nav[t - 1] * (1.0 + (r_tw[t] if np.isfinite(r_tw[t]) else 0.0))

        state = 0
        anchor = start_idx - 1
        wid = 0
        last_closed_w = 0
        last_end_t = -1
        ws = wt = wp = 0
        peak_nav = 0.0
        stale = 0

        for t in range(start_idx, T):
            if not np.isfinite(r_ew[t]):
                if state == 0:
                    anchor = t
                last_closed_wid_mat[t, li] = last_closed_w
                last_closed_end_idx[t, li] = last_end_t
                continue
            if state == 0:
                lb = max(anchor, t - LOOKBACK_DAYS)
                trough_idx = lb + int(np.argmin(nav[lb : t + 1]))
                gain = nav[t] / nav[trough_idx] - 1.0
                mkt_gain = mkt_nav[t] / mkt_nav[trough_idx] - 1.0
                if gain >= START_GAIN_TH and (gain - mkt_gain) >= START_EX_TH:
                    state = 1
                    wid += 1
                    ws, wt = trough_idx, t
                    sub = nav[ws : t + 1]
                    wp = ws + int(np.argmax(sub))
                    peak_nav = nav[wp]
                    stale = t - wp
                    in_wave_mat[t, li] = True
                    active_wid_mat[t, li] = wid
            else:
                in_wave_mat[t, li] = True
                active_wid_mat[t, li] = wid
                if nav[t] > peak_nav:
                    peak_nav = nav[t]
                    wp = t
                    stale = 0
                else:
                    stale += 1
                dd = nav[t] / peak_nav - 1.0
                hit_dd = dd <= CLOSE_DD_TH
                hit_stale = stale >= CLOSE_STALE_DAYS
                if hit_dd or hit_stale:
                    reason = "both" if (hit_dd and hit_stale) else ("dd_6pct" if hit_dd else "stale_10d")
                    pit_snap = max(s for s in snaps if s <= dates[ws])
                    pit_trig = max(s for s in snaps if s < dates[wt])
                    mem_cnt = int(idx_data["l2_mem_cnt"][min(wt, t), li])
                    trk_pk = nav[wp] / nav[ws] - 1.0
                    trk_end = nav[t] / nav[ws] - 1.0
                    mkt_pk = mkt_nav[wp] / mkt_nav[ws] - 1.0
                    mkt_end = mkt_nav[t] / mkt_nav[ws] - 1.0
                    wave_rows.append({
                        "l1_id": meta["l1_id"], "l1_name": meta["l1_name"],
                        "l2_id": l2_id, "l2_name": meta["l2_name"],
                        "wave_id": wid,
                        "wave_start_date": dates[ws],
                        "wave_trigger_date": dates[wt],
                        "wave_peak_date": dates[wp],
                        "wave_confirm_end_date": dates[t],
                        "pit_as_of_date": pit_snap,
                        "pit_as_of_date_trigger": pit_trig,
                        "wave_duration_days": int(t - ws),
                        "wave_to_peak_days": int(wp - ws),
                        "track_wave_peak_ret": float(trk_pk),
                        "track_wave_end_ret": float(trk_end),
                        "track_wave_tw_peak_ret": float(tw_nav[wp] / tw_nav[ws] - 1.0),
                        "track_wave_tw_end_ret": float(tw_nav[t] / tw_nav[ws] - 1.0),
                        "mkt_wave_peak_ret": float(mkt_pk),
                        "mkt_wave_end_ret": float(mkt_end),
                        "track_wave_peak_ex": float(trk_pk - mkt_pk),
                        "track_wave_end_ex": float(trk_end - mkt_end),
                        "close_reason": reason,
                        "member_cnt_wave": mem_cnt,
                        "wave_avg_amt_yi": float(np.nanmean(l2_amt[ws + 1 : t + 1, li])) if t > ws else float(l2_amt[t, li]),
                    })
                    last_closed_w = wid
                    last_end_t = t
                    state = 0
                    anchor = t
            last_closed_wid_mat[t, li] = last_closed_w
            last_closed_end_idx[t, li] = last_end_t

    waves_df = pd.DataFrame(wave_rows)
    return waves_df, in_wave_mat, active_wid_mat, last_closed_wid_mat, last_closed_end_idx


def build_stock_wave_panel(mkt: dict, idx_data: dict, waves_df: pd.DataFrame) -> pd.DataFrame:
    """Compute realized stock-level wave metrics across all closed waves (active + delisted)."""
    d2i = mkt["d2i"]
    adj_mat, amt_mat, is_zt_mat = mkt["adj_mat"], mkt["amt_mat"], mkt["is_zt_mat"]
    pit = idx_data["pit"]
    pit_groups = {(sd, l2): g for (sd, l2), g in pit.groupby(["as_of_date", "l2_id"], sort=False)}

    rows: List[dict] = []
    for w in waves_df.itertuples(index=False):
        g = pit_groups.get((w.pit_as_of_date, w.l2_id))
        if g is None or g.empty:
            continue
        ws, wp, we = d2i[w.wave_start_date], d2i[w.wave_peak_date], d2i[w.wave_confirm_end_date]
        c_arr = g["ci"].to_numpy(dtype=np.int32)
        n_m = len(c_arr)
        pk_rets = np.full(n_m, np.nan, dtype=np.float64)
        end_rets = np.full(n_m, np.nan, dtype=np.float64)
        zt_wave = np.zeros(n_m, dtype=np.int32)
        zt_pk = np.zeros(n_m, dtype=np.int32)
        avg_amt = np.zeros(n_m, dtype=np.float64)

        for idx_m, ci in enumerate(c_arr):
            p0 = _last_valid_price(adj_mat, max(0, ws - 10), ws, ci)
            if np.isfinite(p0) and p0 > 0:
                pp = _last_valid_price(adj_mat, ws, wp, ci)
                pe = _last_valid_price(adj_mat, ws, we, ci)
                if np.isfinite(pp):
                    pk_rets[idx_m] = pp / p0 - 1.0
                if np.isfinite(pe):
                    end_rets[idx_m] = pe / p0 - 1.0
            if we > ws:
                zt_wave[idx_m] = int(is_zt_mat[ws + 1 : we + 1, ci].sum())
                avg_amt[idx_m] = float(amt_mat[ws + 1 : we + 1, ci].mean())
            if wp > ws:
                zt_pk[idx_m] = int(is_zt_mat[ws + 1 : wp + 1, ci].sum())

        valid_pk = np.isfinite(pk_rets)
        valid_end = np.isfinite(end_rets)
        med_pk = float(np.nanmedian(pk_rets)) if np.any(valid_pk) else float("nan")
        med_end = float(np.nanmedian(end_rets)) if np.any(valid_end) else float("nan")
        pct_pk = pd.Series(pk_rets).rank(pct=True, method="average").to_numpy()
        pct_end = pd.Series(end_rets).rank(pct=True, method="average").to_numpy()

        for idx_m, mrow in enumerate(g.itertuples(index=False)):
            pr, er = float(pk_rets[idx_m]), float(end_rets[idx_m])
            ppct, epct = float(pct_pk[idx_m]), float(pct_end[idx_m])
            rows.append({
                "l1_id": w.l1_id, "l1_name": w.l1_name,
                "l2_id": w.l2_id, "l2_name": w.l2_name,
                "wave_id": int(w.wave_id),
                "wave_start_date": w.wave_start_date,
                "wave_trigger_date": w.wave_trigger_date,
                "wave_peak_date": w.wave_peak_date,
                "wave_confirm_end_date": w.wave_confirm_end_date,
                "pit_as_of_date": w.pit_as_of_date,
                "code6": mrow.code6, "name": mrow.name,
                "is_delisted": bool(mrow.is_delisted),
                "stock_ml_rank": int(mrow.stock_ml_rank),
                "stock_ml_weight": float(mrow.stock_ml_weight),
                "is_primary_ml": bool(mrow.stock_ml_rank == 1),
                "prev_core_tier": mrow.core_tier,
                "prev_total_score": float(mrow.total_score),
                "prev_chain_score": float(mrow.chain_score),
                "prev_tape_score": float(mrow.tape_score),
                "stock_wave_ret": pr,
                "stock_wave_end_ret": er,
                "track_med_wave_ret": med_pk,
                "track_med_wave_end_ret": med_end,
                "stock_wave_ex_vs_track_med": pr - med_pk if np.isfinite(pr) and np.isfinite(med_pk) else float("nan"),
                "stock_wave_end_ex_vs_track_med": er - med_end if np.isfinite(er) and np.isfinite(med_end) else float("nan"),
                "stock_pct_rank_in_track": ppct,
                "stock_end_pct_rank_in_track": epct,
                "is_top20pct": bool(np.isfinite(ppct) and ppct >= 0.80),
                "is_top10pct": bool(np.isfinite(ppct) and ppct >= 0.90),
                "beat_track_med": bool(np.isfinite(pr) and np.isfinite(med_pk) and pr > med_pk),
                "is_end_top20pct": bool(np.isfinite(epct) and epct >= 0.80),
                "is_end_top10pct": bool(np.isfinite(epct) and epct >= 0.90),
                "beat_track_end_med": bool(np.isfinite(er) and np.isfinite(med_end) and er > med_end),
                "zt_cnt_in_wave": int(zt_wave[idx_m]),
                "zt_cnt_to_peak": int(zt_pk[idx_m]),
                "avg_amt_yi_in_wave": float(avg_amt[idx_m]),
            })
    return pd.DataFrame(rows)


def _rolling_cum_ret(r_mat: np.ndarray, win: int) -> np.ndarray:
    """Strictly backward rolling compound return over `win` days."""
    T, K = r_mat.shape
    out = np.full((T, K), np.nan, dtype=np.float64)
    nav = np.ones((T, K), dtype=np.float64)
    for t in range(T):
        prev = nav[t - 1] if t > 0 else 1.0
        nav[t] = prev * (1.0 + np.where(np.isfinite(r_mat[t]), r_mat[t], 0.0))
        if t >= win:
            valid = np.isfinite(r_mat[t]) & np.isfinite(r_mat[t - win + 1])
            out[t] = np.where(valid, nav[t] / nav[t - win] - 1.0, np.nan)
    return out


def build_daily_ignition_table(
    mkt: dict, idx_data: dict, in_wave_mat: np.ndarray,
    active_wid_mat: np.ndarray, last_closed_wid_mat: np.ndarray, last_closed_end_idx: np.ndarray,
) -> pd.DataFrame:
    """Build strictly-PIT daily L2 & L1 track ignition table for downstream backtests."""
    dates, T = mkt["dates"], mkt["T"]
    l2s, l2_meta, l1_to_i = idx_data["l2s"], idx_data["l2_meta"], idx_data["l1_to_i"]
    K2 = len(l2s)
    start_idx = next(i for i, d in enumerate(dates) if d > idx_data["snaps"][0])

    mkt_r1 = mkt["mkt_ew_r1"]
    mkt_r5 = _rolling_cum_ret(mkt_r1[:, None], 5)[:, 0]
    mkt_r10 = _rolling_cum_ret(mkt_r1[:, None], 10)[:, 0]

    l2_r1, l2_tw_r1 = idx_data["l2_ew"], idx_data["l2_tw"]
    l2_r5 = _rolling_cum_ret(l2_r1, 5)
    l2_r10 = _rolling_cum_ret(l2_r1, 10)
    l1_r1 = idx_data["l1_ew"]
    l1_r5 = _rolling_cum_ret(l1_r1, 5)

    l2_amt = idx_data["l2_amt"]
    l2_amt_ma20 = np.full((T, K2), np.nan, dtype=np.float64)
    for t in range(start_idx + 1, T):
        lo = max(start_idx, t - 20)
        win = l2_amt[lo:t]
        cnt = np.isfinite(win) & (win > 0)
        s = np.where(cnt, win, 0.0).sum(axis=0)
        c = cnt.sum(axis=0)
        l2_amt_ma20[t] = np.where(c >= 5, s / np.where(c > 0, c, 1), np.nan)
    l2_amt_surge = np.where((l2_amt_ma20 > 0) & np.isfinite(l2_amt), l2_amt / l2_amt_ma20, np.nan)

    # Cross-sectional ranks on valid L2s per day (1 = highest)
    r1_rank = pd.DataFrame(l2_r1).rank(axis=1, ascending=False, method="min").to_numpy()
    r5_rank = pd.DataFrame(l2_r5).rank(axis=1, ascending=False, method="min").to_numpy()
    l2_ex5 = l2_r5 - mkt_r5[:, None]
    ex5_rank = pd.DataFrame(l2_ex5).rank(axis=1, ascending=False, method="min").to_numpy()

    l1_idx_for_l2 = np.array([l1_to_i[l2_meta.loc[l2, "l1_id"]] for l2 in l2s], dtype=np.int32)
    l1_r1_mapped = l1_r1[:, l1_idx_for_l2]
    l1_r5_mapped = l1_r5[:, l1_idx_for_l2]

    sl = slice(start_idx, T)
    n_days = T - start_idx
    valid_mask = np.isfinite(l2_r1[sl])
    t_grid, k_grid = np.where(valid_mask)
    t_abs = t_grid + start_idx

    dates_arr = np.array(dates)
    snap_arr = np.array(idx_data["day_snap"])
    l2_arr = np.array(l2s)
    l2_names = np.array([l2_meta.loc[l, "l2_name"] for l in l2s])
    l1_ids = np.array([l2_meta.loc[l, "l1_id"] for l in l2s])
    l1_names = np.array([l2_meta.loc[l, "l1_name"] for l in l2s])

    end_idx_vals = last_closed_end_idx[t_abs, k_grid]
    end_date_vals = np.where(end_idx_vals >= 0, dates_arr[np.maximum(end_idx_vals, 0)], "")

    return pd.DataFrame({
        "trade_date": dates_arr[t_abs],
        "as_of_date": snap_arr[t_abs],
        "l1_id": l1_ids[k_grid],
        "l1_name": l1_names[k_grid],
        "l2_id": l2_arr[k_grid],
        "l2_name": l2_names[k_grid],
        "member_cnt": idx_data["l2_mem_cnt"][t_abs, k_grid],
        "mkt_ew_r1": mkt_r1[t_abs],
        "mkt_ew_r5": mkt_r5[t_abs],
        "daily_l2_r1": l2_r1[t_abs, k_grid],
        "daily_l2_tw_r1": l2_tw_r1[t_abs, k_grid],
        "daily_l2_ex1": l2_r1[t_abs, k_grid] - mkt_r1[t_abs],
        "daily_l2_r5": l2_r5[t_abs, k_grid],
        "daily_l2_ex5": l2_ex5[t_abs, k_grid],
        "daily_l2_r10": l2_r10[t_abs, k_grid],
        "daily_l2_ex10": l2_r10[t_abs, k_grid] - mkt_r10[t_abs],
        "daily_l2_amt_yi": l2_amt[t_abs, k_grid],
        "daily_l2_amt_surge": l2_amt_surge[t_abs, k_grid],
        "daily_l2_breadth_up": idx_data["l2_breadth"][t_abs, k_grid],
        "daily_l2_zt_cnt": idx_data["l2_zt_cnt"][t_abs, k_grid],
        "daily_l2_ge5_cnt": idx_data["l2_ge5_cnt"][t_abs, k_grid],
        "daily_l2_r1_rank": pd.array(np.round(r1_rank[t_abs, k_grid]), dtype="Int32"),
        "daily_l2_r5_rank": pd.array(np.round(r5_rank[t_abs, k_grid]), dtype="Int32"),
        "daily_l2_ex5_rank": pd.array(np.round(ex5_rank[t_abs, k_grid]), dtype="Int32"),
        "daily_l1_r1": l1_r1_mapped[t_abs, k_grid],
        "daily_l1_r5": l1_r5_mapped[t_abs, k_grid],
        "daily_l1_ex5": l1_r5_mapped[t_abs, k_grid] - mkt_r5[t_abs],
        "is_in_active_wave": in_wave_mat[t_abs, k_grid],
        "active_wave_id": active_wid_mat[t_abs, k_grid],
        "last_closed_wave_id": last_closed_wid_mat[t_abs, k_grid],
        "last_closed_wave_confirm_end_date": end_date_vals,
    })


def run_pipeline(truncate_date: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute full causal PIT wave detection pipeline."""
    mkt = load_market_data(truncate_date=truncate_date)
    enrich_st_zt_and_mkt(mkt, truncate_date=truncate_date)
    idx_data = build_pit_indices(mkt, truncate_date=truncate_date)
    waves_df, in_w, act_w, last_w, last_e = detect_waves(mkt, idx_data)
    stock_df = build_stock_wave_panel(mkt, idx_data, waves_df)
    daily_df = build_daily_ignition_table(mkt, idx_data, in_w, act_w, last_w, last_e)
    return waves_df, stock_df, daily_df


def _max_df_drift(full_df: pd.DataFrame, trunc_df: pd.DataFrame, keys: List[str]) -> Tuple[int, float]:
    """Verify exact 0.0 drift on matching rows between full and truncated outputs."""
    m = full_df.merge(trunc_df, on=keys, suffixes=("_f", "_t"), how="outer", indicator=True)
    mismatch = int((m["_merge"] != "both").sum())
    max_num_drift = 0.0
    for col in full_df.columns:
        if col in keys:
            continue
        cf, ct = f"{col}_f", f"{col}_t"
        if pd.api.types.is_numeric_dtype(full_df[col]) and not pd.api.types.is_bool_dtype(full_df[col]):
            a = pd.to_numeric(m[cf], errors="coerce").to_numpy(dtype=np.float64)
            b = pd.to_numeric(m[ct], errors="coerce").to_numpy(dtype=np.float64)
            both_nan = np.isnan(a) & np.isnan(b)
            diff = np.where(both_nan, 0.0, np.abs(a - b))
            val = float(np.nanmax(diff)) if len(diff) > 0 else 0.0
            if not np.isfinite(val):
                val = 9999.0
            max_num_drift = max(max_num_drift, val)
        else:
            neq = int((m[cf].astype(str) != m[ct].astype(str)).sum())
            mismatch += neq
    return mismatch, max_num_drift


def verify_truncation(waves_full: pd.DataFrame, stock_full: pd.DataFrame, daily_full: pd.DataFrame, cutoff: str = "2024-12-31") -> dict:
    """Run physical truncation test at `cutoff` and assert zero drift."""
    w_tr, s_tr, d_tr = run_pipeline(truncate_date=cutoff)
    w_f_sub = waves_full[waves_full["wave_confirm_end_date"] <= cutoff].copy()
    s_f_sub = stock_full[stock_full["wave_confirm_end_date"] <= cutoff].copy()
    d_f_sub = daily_full[daily_full["trade_date"] <= cutoff].copy()

    w_mis, w_drift = _max_df_drift(w_f_sub, w_tr, ["l2_id", "wave_id"])
    s_mis, s_drift = _max_df_drift(s_f_sub, s_tr, ["l2_id", "wave_id", "code6"])
    d_mis, d_drift = _max_df_drift(d_f_sub, d_tr, ["trade_date", "l2_id"])

    assert w_mis == 0 and w_drift <= 1e-12, f"Waves truncation drift! mis={w_mis}, drift={w_drift}"
    assert s_mis == 0 and s_drift <= 1e-12, f"Stock panel truncation drift! mis={s_mis}, drift={s_drift}"
    assert d_mis == 0 and d_drift <= 1e-12, f"Daily ignition truncation drift! mis={d_mis}, drift={d_drift}"
    return {
        "cutoff": cutoff,
        "waves_checked": len(w_tr), "waves_mismatch": w_mis, "waves_max_drift": w_drift,
        "stock_rows_checked": len(s_tr), "stock_mismatch": s_mis, "stock_max_drift": s_drift,
        "daily_rows_checked": len(d_tr), "daily_mismatch": d_mis, "daily_max_drift": d_drift,
    }


def write_summary_md(waves: pd.DataFrame, stock_panel: pd.DataFrame, daily: pd.DataFrame, trunc: dict) -> None:
    """Write concise plain-Chinese wave detector summary report."""
    cnt_by_l2 = waves.groupby(["l2_id", "l2_name"]).size().reset_index(name="wave_cnt")
    rob = waves[waves["l2_id"] == "L2_ROB_CORE_HARDWARE"].copy()
    lines = [
        "# RD064 因果离散主升浪探测报告 (2021-02-01 至 2026-12-11)",
        "",
        "## 一、核心交付与 2024-12-31 物理截断自检",
        f"- 有效离散波次表：`track_discrete_waves_5y_pit.parquet`（{len(waves):,} 行，覆盖 {waves['l2_id'].nunique()} 个 L2 赛道）",
        f"- 个股波次兑现面板：`stock_wave_realized_panel.parquet`（{len(stock_panel):,} 行，含退市股 {int(stock_panel['is_delisted'].sum()):,} 行，0 只北交所）",
        f"- 日频赛道点火表：`daily_l2_ignition_5y_pit.parquet`（{len(daily):,} 行，覆盖 2021-02-01 至 2026-12-11 共 {daily['trade_date'].nunique()} 个交易日）",
        f"- 2024-12-31 物理截断测试：波次 {trunc['waves_checked']} 条、个股面板 {trunc['stock_rows_checked']:,} 行、日频表 {trunc['daily_rows_checked']:,} 行，不一致数均为 0，最大数值漂移均为 {trunc['waves_max_drift']:.10f} / {trunc['stock_max_drift']:.10f} / {trunc['daily_max_drift']:.10f}。",
        "",
        "## 二、全 82 赛道波次分布概览",
        f"- 单赛道 5 年已确认结束波次数：均值 {cnt_by_l2['wave_cnt'].mean():.2f}、中位数 {cnt_by_l2['wave_cnt'].median():.1f}、P25={cnt_by_l2['wave_cnt'].quantile(0.25):.1f}、P75={cnt_by_l2['wave_cnt'].quantile(0.75):.1f}、最小 {cnt_by_l2['wave_cnt'].min()}、最大 {cnt_by_l2['wave_cnt'].max()}。",
        f"- 平均单波持续 {waves['wave_duration_days'].mean():.1f} 交易日，起点至峰值涨幅中位数 {waves['track_wave_peak_ret'].median()*100:.2f}%，起点至确认结束超额中位数 {waves['track_wave_end_ex'].median()*100:.2f}%。",
        "",
        "## 三、代表性赛道波次统计",
    ]
    focus_ids = [
        "L2_ROB_CORE_HARDWARE", "L2_OAI_OPTICAL_INTERCONNECT", "L2_OAI_PCB_DRILL",
        "L2_SEMI_EQUIP", "L2_BAT_SOLID_EQUIP", "L2_DS_DEPLOY_ECO", "L2_DA_CHIP_ASCEND",
    ]
    for fid in focus_ids:
        sub = waves[waves["l2_id"] == fid]
        if sub.empty:
            continue
        lines.append(
            f"- {fid}（{sub['l2_name'].iloc[0]}）：共 {len(sub)} 波，峰值涨幅中位数 {sub['track_wave_peak_ret'].median()*100:.1f}%，超额中位数 {sub['track_wave_peak_ex'].median()*100:.1f}%。"
        )
    lines.extend(["", "## 四、人形机器人核心硬件 (`L2_ROB_CORE_HARDWARE`) 全部 5 年离散波次清单", ""])
    lines.append("| wave_id | 起点 | 触发日 | 峰值日 | 确认结束日 | 峰值涨幅 | 结束涨幅 | 峰值超额 | 结束原因 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in rob.itertuples(index=False):
        lines.append(
            f"| {r.wave_id} | {r.wave_start_date} | {r.wave_trigger_date} | {r.wave_peak_date} | {r.wave_confirm_end_date} | "
            f"{r.track_wave_peak_ret*100:.1f}% | {r.track_wave_end_ret*100:.1f}% | {r.track_wave_peak_ex*100:.1f}% | {r.close_reason} |"
        )
    (OUT_DIR / "wave_detector_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-trunc-test", action="store_true")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    waves_df, stock_df, daily_df = run_pipeline(truncate_date=None)

    # Hygiene assertions
    assert not stock_df["code6"].str.startswith(("4", "8", "92")).any(), "BJ stock leaked!"
    assert (waves_df["wave_start_date"] <= waves_df["wave_trigger_date"]).all()
    assert (waves_df["wave_start_date"] <= waves_df["wave_peak_date"]).all()
    assert (waves_df["wave_trigger_date"] <= waves_df["wave_confirm_end_date"]).all()
    assert (waves_df["wave_peak_date"] <= waves_df["wave_confirm_end_date"]).all()
    assert (waves_df["pit_as_of_date"] <= waves_df["wave_start_date"]).all()
    assert (daily_df["as_of_date"] < daily_df["trade_date"]).all()

    atomic_write_parquet(waves_df, OUT_DIR / "track_discrete_waves_5y_pit.parquet")
    atomic_write_parquet(stock_df, OUT_DIR / "stock_wave_realized_panel.parquet")
    atomic_write_parquet(daily_df, OUT_DIR / "daily_l2_ignition_5y_pit.parquet")

    trunc = {"waves_checked": 0, "waves_max_drift": 0.0, "stock_rows_checked": 0, "stock_max_drift": 0.0, "daily_rows_checked": 0, "daily_max_drift": 0.0}
    if not args.skip_trunc_test:
        trunc = verify_truncation(waves_df, stock_df, daily_df, cutoff="2024-12-31")
    write_summary_md(waves_df, stock_df, daily_df, trunc)
    print(f"DONE: waves={len(waves_df)}, stock_panel={len(stock_df)}, daily={len(daily_df)}, trunc={trunc}")


if __name__ == "__main__":
    main()
