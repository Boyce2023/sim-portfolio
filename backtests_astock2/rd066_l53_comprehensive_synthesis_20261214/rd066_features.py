import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
"""RD066 strictly-PIT feature builders (Anti-Overextension, ZSXQ 15:00/EOD, 82->32 L2->L1)."""

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import re
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
MM_DIR = DATA / "mainline_master"
RD064_DIR = ROOT / "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214"
ZSXQ_PQ = DATA / "zsxq_unified_ssot_pit.parquet"

BROKERS = [
    "中信建投", "中信证券", "中信", "中金", "华泰", "国泰海通", "国泰君安", "海通", "广发", "招商",
    "天风", "东吴", "长江", "兴业", "申万", "国盛", "国金", "民生", "浙商", "开源", "方正",
    "光大", "银河", "安信", "国投", "东北", "华西", "信达", "东兴", "中泰", "财通", "西部",
    "太平洋", "平安", "国信", "国海", "德邦", "西南", "华创", "甬兴", "长城", "东莞", "渤海",
    "华安", "中原", "山西", "山证", "东方", "中邮", "华福", "红塔", "万联", "爱建", "瑞银",
    "高盛", "摩根", "大摩", "小摩", "花旗", "野村", "麦格理", "中银", "华鑫", "财信", "国联",
    "国元", "首创", "湘财", "华龙", "五矿", "世纪", "联储", "第一创业", "瑞达", "麦高",
]
ABBR_MAP = {
    "CT": "财通", "DW": "东吴", "TF": "天风", "GF": "广发", "CJ": "长江",
    "ZS": "招商", "HT": "华泰", "ZX": "中信", "GJ": "国金", "GS": "国盛",
    "XY": "兴业", "MS": "民生", "KY": "开源", "SW": "申万", "ZJS": "浙商",
}
RE_BROKER = re.compile(
    r"(" + "|".join(BROKERS) + r")|(?:【|\b)(" + "|".join(ABBR_MAP.keys()) + r")(?=[\u4e00-\u9fa5])"
)
RE_CAT = re.compile(r"涨价|提价|缺货|供不应求|紧缺|订单|中标|定点|放量|量产|突破|强call|纪要|调研|业绩预增")


def _extract_inst(text: str, author: str) -> str:
    m = RE_BROKER.search((text or "")[:600])
    if m:
        if m.group(1):
            val = m.group(1)
            if val in ("中信建投", "中信证券", "中信"):
                return "中信建投" if val == "中信建投" else "中信"
            if val in ("国泰海通", "国泰君安", "海通"):
                return "国泰海通" if val != "海通" else "海通"
            return val
        return ABBR_MAP.get(m.group(2), m.group(2))
    return f"A:{author or 'UNK'}"


def cs_z_series(vals: np.ndarray, grp: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Clipped [-3, +3] cross-sectional z-score within `grp`, computed strictly on valid entries."""
    v = np.asarray(vals, dtype=np.float64)
    ok = np.isfinite(v) if mask is None else (np.isfinite(v) & mask)
    s = pd.Series(np.where(ok, v, np.nan))
    g = s.groupby(grp)
    mu = g.transform("mean").to_numpy(np.float64)
    sd = g.transform("std").to_numpy(np.float64)
    valid = ok & np.isfinite(mu) & np.isfinite(sd) & (sd > 1e-8)
    z = np.zeros_like(v, dtype=np.float64)
    np.divide(v - mu, sd, out=z, where=valid)
    return np.clip(z, -3.0, 3.0)


def _is_bj(c: Any) -> bool:
    s = str(c).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def build_causal_r120_and_rel(df: pd.DataFrame, px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Compute strictly PIT 120d returns (with 2020 a_daily warmup), L1/L2 track medians, rel_r120, fast_onset, turn20_over10."""
    i1_cut = int(np.searchsorted(px["dates"], cutoff, side="right")) - 1
    T_cut = i1_cut + 1
    N = int(px["N"])
    c2m = px["c2m"]

    # 2020 warmup strictly < 2021-01-04 (completely invariant to cutoff >= 2021-01-04)
    ad_parts = []
    for pq_p in (DATA / "cn_hk_price_db/a_daily.parquet", DATA / "cn_hk_price_db/a_delisted_daily.parquet"):
        if pq_p.exists():
            part = pd.read_parquet(
                pq_p, columns=["date", "ticker", "close", "adj_close"],
                filters=[("date", ">=", pd.Timestamp("2020-06-01")), ("date", "<", pd.Timestamp("2021-01-04"))],
            )
            if not part.empty:
                ad_parts.append(part)
    ad_w = pd.concat(ad_parts, ignore_index=True)
    ad_w = ad_w[~ad_w["ticker"].astype(str).map(_is_bj)].copy()
    ad_w["ds"] = pd.to_datetime(ad_w["date"]).dt.strftime("%Y-%m-%d")
    ad_w["code6"] = ad_w["ticker"].astype(str).str[:6]
    ad_w["j"] = ad_w["code6"].map(c2m).fillna(-1).to_numpy(np.int32)
    ad_w = ad_w[ad_w["j"] >= 0].copy()
    w_dates = sorted(ad_w["ds"].unique().tolist())
    wd2i = {d: i for i, d in enumerate(w_dates)}
    W = len(w_dates)
    ac_w = np.full((W, N), np.nan, dtype=np.float64)
    wi = ad_w["ds"].map(wd2i).to_numpy(np.int32)
    wj = ad_w["j"].to_numpy(np.int32)
    av = np.where(np.isfinite(ad_w["adj_close"]) & (ad_w["adj_close"] > 0), ad_w["adj_close"], ad_w["close"]).astype(np.float64)
    ac_w[wi, wj] = av
    ac_all = np.vstack([ac_w, px["ac_ff"][:T_cut].astype(np.float64)])
    for t in range(1, W):
        m_na = np.isnan(ac_all[t]) & np.isfinite(ac_all[t - 1])
        if m_na.any():
            ac_all[t, m_na] = ac_all[t - 1, m_na]
    del ad_w, ad_parts

    r120_mat = np.full((T_cut, N), np.nan, dtype=np.float64)
    ht_cut = px["ht"][:T_cut]
    st_cut = px["is_st"][:T_cut]
    for t in range(T_cut):
        tw = W + t
        cur = ac_all[tw]
        prv = ac_all[tw - 120] if tw >= 120 else np.full(N, np.nan)
        ok = ht_cut[t] & np.isfinite(cur) & (cur > 0) & np.isfinite(prv) & (prv > 0)
        r120_mat[t, ok] = cur[ok] / prv[ok] - 1.0

    # Strictly PIT L1/L2 track mapping from all_a_mainline_pit_5y.parquet <= cutoff
    pit = pd.read_parquet(
        MM_DIR / "all_a_mainline_pit_5y.parquet",
        columns=["as_of_date", "code6", "l1_id", "l2_id", "core_tier", "stock_ml_rank", "pct_rank_in_l1", "total_score"],
        filters=[("as_of_date", "<=", cutoff)],
    )
    pit["as_of_date"] = pit["as_of_date"].astype(str).str[:10]
    pit["code6"] = pit["code6"].astype(str).str.zfill(6)
    pit = pit[(pit["as_of_date"] <= cutoff) & (pit["stock_ml_rank"] == 1) & (~pit["code6"].map(_is_bj))].drop_duplicates(["as_of_date", "code6"])
    pit["j"] = pit["code6"].map(c2m).fillna(-1).to_numpy(np.int32)
    pit = pit[pit["j"] >= 0].copy()

    l1_names = sorted(pit["l1_id"].dropna().unique().tolist())
    l2_names = sorted(pit["l2_id"].dropna().unique().tolist())
    l1_to_i = {s: i for i, s in enumerate(l1_names)}
    l2_to_i = {s: i for i, s in enumerate(l2_names)}
    pit["l1_i"] = pit["l1_id"].map(l1_to_i).fillna(-1).to_numpy(np.int16)
    pit["l2_i"] = pit["l2_id"].map(l2_to_i).fillna(-1).to_numpy(np.int16)

    asofs = sorted(pit["as_of_date"].unique().tolist())
    snap_j_l1 = {}
    snap_j_l2 = {}
    for adt, grp in pit.groupby("as_of_date", sort=True):
        a1 = np.full(N, -1, dtype=np.int16)
        a2 = np.full(N, -1, dtype=np.int16)
        jj_g = grp["j"].to_numpy(np.int32)
        a1[jj_g] = grp["l1_i"].to_numpy(np.int16)
        a2[jj_g] = grp["l2_i"].to_numpy(np.int16)
        snap_j_l1[adt] = a1
        snap_j_l2[adt] = a2
    import bisect
    nL1, nL2 = len(l1_names), len(l2_names)
    rel_r120_l1_mat = np.full((T_cut, N), np.nan, dtype=np.float64)
    rel_r120_l2_mat = np.full((T_cut, N), np.nan, dtype=np.float64)
    l1_idx_mat = np.full((T_cut, N), -1, dtype=np.int16)
    l2_idx_mat = np.full((T_cut, N), -1, dtype=np.int16)

    for t in range(T_cut):
        ds = str(px["dates"][t])
        pos = bisect.bisect_right(asofs, ds)
        act_m = ht_cut[t] & (~st_cut[t]) & np.isfinite(r120_mat[t])
        if not act_m.any():
            continue
        r_vec = r120_mat[t]
        mkt_med = float(np.median(r_vec[act_m]))
        if pos == 0:
            rel_r120_l1_mat[t, act_m] = r_vec[act_m] - mkt_med
            rel_r120_l2_mat[t, act_m] = r_vec[act_m] - mkt_med
            continue
        adt = asofs[pos - 1]
        a1, a2 = snap_j_l1[adt], snap_j_l2[adt]
        l1_idx_mat[t] = a1
        l2_idx_mat[t] = a2

        # Compute L1 and L2 medians vectorized via pandas on active stocks
        act_j = np.flatnonzero(act_m)
        s_r = pd.Series(r_vec[act_j])
        g1 = s_r.groupby(a1[act_j]).agg(["count", "median"])
        l1_med_map = np.where(g1["count"] >= 5, g1["median"], mkt_med)
        l1_med_lu = {int(k): float(v) for k, v in zip(g1.index, l1_med_map) if k >= 0}
        med1_vec = np.array([l1_med_lu.get(int(k), mkt_med) for k in a1[act_j]], dtype=np.float64)
        rel_r120_l1_mat[t, act_j] = r_vec[act_j] - med1_vec

        g2 = s_r.groupby(a2[act_j]).agg(["count", "median"])
        l2_med_lu = {int(k): float(v) for k, v in zip(g2.index, g2["median"]) if k >= 0 and g2.loc[k, "count"] >= 5}
        med2_vec = np.array([l2_med_lu.get(int(k2), l1_med_lu.get(int(k1), mkt_med)) for k2, k1 in zip(a2[act_j], a1[act_j])], dtype=np.float64)
        rel_r120_l2_mat[t, act_j] = r_vec[act_j] - med2_vec

    # Align PIT stock attributes & rel_r120 onto df rows
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    valid_ij = (sig_ti >= 0) & (sig_ti < T_cut) & (jj >= 0) & (jj < N)
    si_c = np.clip(sig_ti, 0, T_cut - 1)
    jj_c = np.clip(jj, 0, N - 1)

    r120_row = np.where(valid_ij, r120_mat[si_c, jj_c], np.nan)
    rel_l1_row = np.where(valid_ij, rel_r120_l1_mat[si_c, jj_c], np.nan)
    rel_l2_row = np.where(valid_ij, rel_r120_l2_mat[si_c, jj_c], np.nan)
    l1_i_row = np.where(valid_ij, l1_idx_mat[si_c, jj_c], -1)
    l2_i_row = np.where(valid_ij, l2_idx_mat[si_c, jj_c], -1)

    r3_row = pd.to_numeric(df["ret3"], errors="coerce").to_numpy(np.float64)
    rt20_row = pd.to_numeric(df["real_turn_20d"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    turn20_over10 = np.maximum(0.0, rt20_row - 10.0)

    z_r3_mkt = cs_z_series(r3_row, sig_ti)
    z_rel_l1_mkt = cs_z_series(rel_l1_row, sig_ti)
    z_rel_l2_mkt = cs_z_series(rel_l2_row, sig_ti)
    fast_onset_mkt = 0.60 * z_r3_mkt - 0.40 * z_rel_l1_mkt
    fast_onset_l2rel = 0.60 * z_r3_mkt - 0.40 * z_rel_l2_mkt

    # Within-L1-track cross-sectional z-score per day (fallback to market z-score if L1 group < 5)
    grp_dt_l1 = sig_ti * 100 + np.maximum(l1_i_row, 99)
    z_r3_trk = cs_z_series(r3_row, grp_dt_l1)
    z_rel_trk = cs_z_series(rel_l1_row, grp_dt_l1)
    fast_onset_trk = np.where(l1_i_row >= 0, 0.60 * z_r3_trk - 0.40 * z_rel_trk, fast_onset_mkt)

    return {
        "r120_mat": r120_mat, "rel_r120_l1_mat": rel_r120_l1_mat, "rel_r120_l2_mat": rel_r120_l2_mat,
        "l1_names": l1_names, "l2_names": l2_names, "l1_idx_mat": l1_idx_mat, "l2_idx_mat": l2_idx_mat,
        "r120": r120_row, "rel_r120_l1": rel_l1_row, "rel_r120_l2": rel_l2_row,
        "r3": r3_row, "real_turn_20d": rt20_row, "turn20_over10": turn20_over10,
        "z_r3_mkt": z_r3_mkt, "z_rel_l1_mkt": z_rel_l1_mkt,
        "fast_onset_mkt": fast_onset_mkt, "fast_onset_l2rel": fast_onset_l2rel, "fast_onset_trk": fast_onset_trk,
        "l1_i_row": l1_i_row, "l2_i_row": l2_i_row,
    }


def build_pit_zsxq_features(
    px: dict[str, Any], cutoff: str, pit_mode: str = "pub15",
) -> dict[str, Any]:
    """Strictly PIT ZSXQ consensus & mention surge up to `cutoff` (`pub15`: parsed_time<=d 15:00; `eod`: eod_trade_date<=d)."""
    i1_cut = int(np.searchsorted(px["dates"], cutoff, side="right")) - 1
    T_cut = i1_cut + 1
    dates_cut = [str(d) for d in px["dates"][:T_cut]]
    N = int(px["N"])
    c2m = px["c2m"]

    cols = [
        "date", "parsed_time", "eod_trade_date", "author", "sentiment",
        "is_recap", "is_empty_or_ad", "is_price_hike", "is_order_cat",
        "is_broker_report", "is_minutes", "pit_listed_tickers", "full_clean_text",
    ]
    zs = pd.read_parquet(ZSXQ_PQ, columns=cols)
    zs = zs[(~zs["is_recap"].fillna(False)) & (~zs["is_empty_or_ad"].fillna(False))].copy()
    zs = zs[zs["pit_listed_tickers"].fillna("") != ""].copy()

    if pit_mode == "pub15":
        pt = zs["parsed_time"].astype(str)
        zs = zs[pt <= f"{cutoff} 15:00"].copy()
        pt = zs["parsed_time"].astype(str)
        p_dt = pd.to_datetime(pt.str[:10])
        is_post15 = pt.str[11:16] > "15:00"
        eff_dt = p_dt + pd.to_timedelta(is_post15.astype(np.int64), unit="D")
        zs["eff_date"] = eff_dt.dt.strftime("%Y-%m-%d")
    else:
        zs["eff_date"] = zs["eod_trade_date"].astype(str).str[:10]
        zs = zs[zs["eff_date"] <= cutoff].copy()

    out_zeros = lambda dt=np.float32: np.zeros((T_cut, N), dtype=dt)
    if zs.empty:
        return {
            "zsxq_start": "9999-12-31", "cnt_30d": out_zeros(), "bull_30d": out_zeros(),
            "cat_30d": out_zeros(), "prior60_30d": out_zeros(), "prior90_30d": out_zeros(),
            "surge60": out_zeros(), "surge90": out_zeros(), "breadth_30d": np.zeros((T_cut, N), dtype=np.int16),
        }

    zs_start = str(zs["eff_date"].min())
    cal_end = max(cutoff, dates_cut[-1])
    cal_strs = [d.strftime("%Y-%m-%d") for d in pd.date_range(zs_start, cal_end, freq="D")]
    cal_map = {s: i for i, s in enumerate(cal_strs)}
    D_cal = len(cal_strs)

    daily_cnt = np.zeros((D_cal, N), dtype=np.float32)
    daily_bull = np.zeros((D_cal, N), dtype=np.float32)
    daily_cat = np.zeros((D_cal, N), dtype=np.float32)
    inst_map: dict[str, int] = {}
    day_inst: list[list[tuple[int, int]]] = [[] for _ in range(D_cal)]

    is_bull_v = (
        (zs["sentiment"].fillna("") == "bullish")
        | zs["is_price_hike"].fillna(False)
        | zs["is_order_cat"].fillna(False)
        | zs["is_broker_report"].fillna(False)
        | zs["is_minutes"].fillna(False)
    ).to_numpy(bool)
    is_cat_v = (zs["is_price_hike"].fillna(False) | zs["is_order_cat"].fillna(False)).to_numpy(bool)

    for dt_s, auth, b_f, c_f, tks_s, txt in zip(
        zs["eff_date"].tolist(), zs["author"].fillna("").tolist(), is_bull_v, is_cat_v,
        zs["pit_listed_tickers"].tolist(), zs["full_clean_text"].fillna("").tolist(),
    ):
        dc = cal_map.get(dt_s)
        if dc is None:
            continue
        matched = [c2m[tk] for tk in tks_s.split(",") if tk in c2m]
        if not matched:
            continue
        iname = _extract_inst(txt, auth)
        iid = inst_map.get(iname)
        if iid is None:
            iid = len(inst_map)
            inst_map[iname] = iid
        cat_hit = bool(c_f or RE_CAT.search(txt[:1000]))
        ev_l = day_inst[dc]
        for ci in matched:
            daily_cnt[dc, ci] += 1.0
            if b_f:
                daily_bull[dc, ci] += 1.0
            if cat_hit:
                daily_cat[dc, ci] += 1.0
            ev_l.append((ci, iid))
    cum_cnt = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(daily_cnt, axis=0, dtype=np.float64)])
    cum_bull = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(daily_bull, axis=0, dtype=np.float64)])
    cum_cat = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(daily_cat, axis=0, dtype=np.float64)])

    breadth_cal = np.zeros((D_cal, N), dtype=np.int16)
    win30: list[dict[int, int]] = [{} for _ in range(N)]
    b30_cur = np.zeros(N, dtype=np.int16)
    for dc in range(D_cal):
        for ci, iid in day_inst[dc]:
            d3 = win30[ci]
            pv = d3.get(iid, 0)
            if pv == 0:
                b30_cur[ci] += 1
            d3[iid] = pv + 1
        if dc >= 30:
            for ci, iid in day_inst[dc - 30]:
                d3 = win30[ci]
                nv = d3[iid] - 1
                if nv == 0:
                    del d3[iid]
                    b30_cur[ci] -= 1
                else:
                    d3[iid] = nv
        breadth_cal[dc] = b30_cur

    cnt_30d = out_zeros()
    bull_30d = out_zeros()
    cat_30d = out_zeros()
    prior60_30d = out_zeros()
    prior90_30d = out_zeros()
    surge60 = out_zeros()
    surge90 = out_zeros()
    breadth_30d = np.zeros((T_cut, N), dtype=np.int16)

    for t, ds in enumerate(dates_cut):
        if ds < zs_start:
            continue
        dc = cal_map.get(ds)
        if dc is None:
            continue
        hi = dc + 1
        lo30 = max(0, hi - 30)
        c30 = cum_cnt[hi] - cum_cnt[lo30]
        cnt_30d[t] = c30
        bull_30d[t] = cum_bull[hi] - cum_bull[lo30]
        cat_30d[t] = cum_cat[hi] - cum_cat[lo30]
        breadth_30d[t] = breadth_cal[dc]

        p_hi = max(0, hi - 30)
        p60_lo = max(0, hi - 90)
        d60 = p_hi - p60_lo
        hb60 = (cum_cnt[p_hi] - cum_cnt[p60_lo]) * (30.0 / d60) if d60 >= 15 else np.zeros(N, dtype=np.float64)
        p90_lo = max(0, hi - 120)
        d90 = p_hi - p90_lo
        hb90 = (cum_cnt[p_hi] - cum_cnt[p90_lo]) * (30.0 / d90) if d90 >= 15 else np.zeros(N, dtype=np.float64)

        prior60_30d[t] = hb60
        prior90_30d[t] = hb90
        surge60[t] = np.where(c30 > 0, (c30 + 1.0) / (hb60 + 1.0), 0.0)
        surge90[t] = np.where(c30 > 0, (c30 + 1.0) / (hb90 + 1.0), 0.0)

    return {
        "zsxq_start": zs_start, "cnt_30d": cnt_30d, "bull_30d": bull_30d, "cat_30d": cat_30d,
        "prior60_30d": prior60_30d, "prior90_30d": prior90_30d,
        "surge60": surge60, "surge90": surge90, "breadth_30d": breadth_30d,
    }


def build_l2_l1_probe_map(cutoff: str) -> pd.DataFrame:
    """Aggregate strictly-PIT 82-L2 probes deduplicated up to 32-L1 per trade_date <= cutoff."""
    ign = pd.read_parquet(
        RD064_DIR / "daily_l2_ignition_5y_pit.parquet",
        columns=[
            "trade_date", "l1_id", "l2_id", "member_cnt", "daily_l2_r1", "daily_l2_ex1",
            "daily_l2_r5", "daily_l2_ex5", "daily_l2_r1_rank", "daily_l2_r5_rank",
            "daily_l2_ex5_rank", "daily_l2_amt_surge", "daily_l2_breadth_up",
            "daily_l2_zt_cnt", "is_in_active_wave",
        ],
        filters=[("trade_date", "<=", cutoff)],
    )
    ign["trade_date"] = ign["trade_date"].astype(str).str[:10]
    ign = ign[ign["trade_date"] <= cutoff].copy()
    mc = ign["member_cnt"].fillna(0) >= 6
    asg = ign["daily_l2_amt_surge"].fillna(0.0)
    bu = ign["daily_l2_breadth_up"].fillna(0.0)
    ex1 = ign["daily_l2_ex1"].fillna(0.0)
    ex5 = ign["daily_l2_ex5"].fillna(0.0)

    ign["p_top3"] = (mc & (ign["daily_l2_r1_rank"].fillna(99) <= 3) & (ex1 >= 0.015) & (asg >= 1.20) & (bu >= 0.60)).astype(np.int8)
    ign["p_early"] = (mc & (ign["daily_l2_r5_rank"].fillna(99) <= 5) & (ex5 >= 0.025) & (ex1 >= 0.010) & (asg >= 1.15) & (bu >= 0.55)).astype(np.int8)
    ign["p_pb"] = (mc & (ign["daily_l2_ex5_rank"].fillna(99) <= 6) & (ex5 >= 0.025)).astype(np.int8)
    ign["p_zt"] = (mc & (ign["daily_l2_zt_cnt"].fillna(0) >= 2) & (ign["daily_l2_r1_rank"].fillna(99) <= 5) & (ex1 >= 0.012) & (bu >= 0.60)).astype(np.int8)
    ign["p_act"] = (mc & ign["is_in_active_wave"].fillna(False) & (ex5 >= 0.020) & (bu >= 0.55)).astype(np.int8)

    l1_agg = ign.groupby(["trade_date", "l1_id"], as_index=False).agg(
        l1_p_top3=("p_top3", "max"),
        l1_p_early=("p_early", "max"),
        l1_p_pb=("p_pb", "max"),
        l1_p_zt=("p_zt", "max"),
        l1_p_act=("p_act", "max"),
        l1_n_l2_top3=("p_top3", "sum"),
        l1_n_l2_early=("p_early", "sum"),
        l1_max_ex1=("daily_l2_ex1", "max"),
        l1_max_ex5=("daily_l2_ex5", "max"),
        l1_max_zt=("daily_l2_zt_cnt", "max"),
    )
    return l1_agg


def align_zsxq_and_probes_to_df(
    df: pd.DataFrame, px: dict[str, Any], rel_d: dict[str, Any],
    zs_pub15: dict[str, Any], zs_eod: dict[str, Any], l1_probes: pd.DataFrame,
    ta: dict[str, np.ndarray], elo_df: pd.DataFrame, amt_map: dict[str, float],
) -> dict[str, Any]:
    """Align Module A, B, C1, D1, D2 arrays 1-to-1 with `df` rows."""
    n = len(df)
    T_cut = rel_d["r120_mat"].shape[0]
    N = int(px["N"])
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    valid = (sig_ti >= 0) & (sig_ti < T_cut) & (jj >= 0) & (jj < N)
    sc = np.clip(sig_ti, 0, T_cut - 1)
    jc = np.clip(jj, 0, N - 1)

    def _align_zs(zd: dict[str, Any], pfx: str) -> dict[str, np.ndarray]:
        c30 = np.where(valid, zd["cnt_30d"][sc, jc], 0.0).astype(np.float64)
        b30 = np.where(valid, zd["bull_30d"][sc, jc], 0.0).astype(np.float64)
        k30 = np.where(valid, zd["cat_30d"][sc, jc], 0.0).astype(np.float64)
        br30 = np.where(valid, zd["breadth_30d"][sc, jc], 0.0).astype(np.float64)
        sg60 = np.where(valid, zd["surge60"][sc, jc], 0.0).astype(np.float64)
        sg90 = np.where(valid, zd["surge90"][sc, jc], 0.0).astype(np.float64)
        # Consensus score strictly cross-sectional on days with >=2025-02-13 (0 before)
        ds = df["date"].astype(str).to_numpy()
        in_z = ds >= "2025-02-13"
        has_z = in_z & (c30 > 0)
        z_br = np.where(has_z, cs_z_series(np.log1p(br30), sig_ti, in_z), 0.0)
        z_sg = np.where(has_z, cs_z_series(np.log1p(sg60), sig_ti, in_z), 0.0)
        z_bl = np.where(has_z, cs_z_series(np.log1p(b30), sig_ti, in_z), 0.0)
        cons = np.where(in_z, 0.40 * z_br + 0.35 * z_sg + 0.25 * z_bl, 0.0)
        return {
            f"{pfx}_cnt30": c30, f"{pfx}_bull30": b30, f"{pfx}_cat30": k30,
            f"{pfx}_breadth30": br30, f"{pfx}_surge60": sg60, f"{pfx}_surge90": sg90,
            f"{pfx}_cons": cons,
        }

    out = {**rel_d, **ta}
    out.update(_align_zs(zs_pub15, "zp15"))
    out.update(_align_zs(zs_eod, "zeod"))

    # Align core_tier strictly from PIT elo (stock_ml_rank == 1)
    idx_df = pd.DataFrame({
        "_row": np.arange(n, dtype=np.int32),
        "date": df["date"].astype(str).to_numpy(),
        "code6": df["code6"].astype(str).str.zfill(6).to_numpy(),
    })
    idx_df["sig_dt"] = pd.to_datetime(idx_df["date"])
    e1 = elo_df[elo_df["stock_ml_rank"] == 1].copy()
    e1["as_dt"] = pd.to_datetime(e1["as_of_date"])
    e1 = e1.sort_values(["as_dt", "code6", "snapshot_type"], kind="mergesort").drop_duplicates(["as_dt", "code6"], keep="last")
    m_e1 = pd.merge_asof(
        idx_df.sort_values(["sig_dt", "code6"], kind="mergesort"),
        e1[["as_dt", "code6", "l1_id", "l2_id", "core_tier", "total_score"]].sort_values(["as_dt", "code6"], kind="mergesort"),
        left_on="sig_dt", right_on="as_dt", by="code6", direction="backward",
    ).sort_values("_row", kind="mergesort").reset_index(drop=True)
    tier_s = m_e1["core_tier"].fillna("NONE").astype(str).to_numpy()
    out["core_tier_str"] = tier_s
    out["is_t1"] = tier_s == "T1_双硬核核心"
    out["is_t2"] = tier_s == "T2_中军与新切活票"
    out["is_t12"] = out["is_t1"] | out["is_t2"]
    out["is_t3"] = tier_s == "T3_弱共振慢票"
    out["is_t4_none"] = (~out["is_t12"]) & (~out["is_t3"])
    out["l1_id_str"] = m_e1["l1_id"].fillna("").astype(str).to_numpy()
    out["mm_tot_sc"] = pd.to_numeric(m_e1["total_score"], errors="coerce").fillna(40.0).to_numpy(np.float64)

    # Align L2->L1 probes via (date, l1_id)
    pr_df = pd.DataFrame({
        "_row": np.arange(n, dtype=np.int32),
        "trade_date": idx_df["date"].to_numpy(),
        "l1_id": out["l1_id_str"],
    }).merge(l1_probes, on=["trade_date", "l1_id"], how="left").sort_values("_row", kind="mergesort")
    for k in ("l1_p_top3", "l1_p_early", "l1_p_pb", "l1_p_zt", "l1_p_act"):
        out[k] = pr_df[k].fillna(0).to_numpy(np.int8)
    for k in ("l1_max_ex1", "l1_max_ex5"):
        out[k] = pr_df[k].fillna(0.0).to_numpy(np.float64)

    out["ds_str"] = idx_df["date"].to_numpy()
    out["is_20cm"] = df["is_20cm"].fillna(0).to_numpy() == 1
    out["amt_yi"] = df["amt_yi"].fillna(0.0).to_numpy(np.float64)
    out["pos60"] = df["pos60"].fillna(0.5).to_numpy(np.float64)
    out["mkt_amt"] = np.array([amt_map.get(d, 10000.0) for d in out["ds_str"]], dtype=np.float64)
    return out
