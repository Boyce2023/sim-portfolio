#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD085 Track W5: Exit & Washout Regime Lab (2Y 2025-2026 Strict-PIT Backtest).

Covers:
1. Day-1 Big Loss Crisis Question (D1 open->close <= -2/-3/-4/-5%): cut D2 open,
   cut if D2 fails to reclaim D1 midpoint, or hold through washout (MA5_2d / MA10_2d / fixed).
   Split by S/A/B tier, large vs mid/small free-float mcap, Rare Earth vs Tech vs Robotics.
   Includes D2 10:00 5m intraday midpoint-reclaim check.
2. Track-Index Exit vs Individual-Stock Exit (paired comparison + date-clustered t-stat),
   plus Basket-Index and Hybrid (OR / AND) exits.
3. Full 12+ Exit Rule Tournament across 7 Major Groups, Tiers, Mcap buckets, and 90 Rare Earth waves,
   with 0/30/120 bps friction, close vs next-open execution sensitivity, and intraday stop fill check.

Iron laws: zero yfinance, zero PE/PB/PS/ROE/profit filters, strict PIT, a_daily + a_delisted_daily,
exclude ST & unbuyable yizi limit-up opens, defer un-sellable yizi limit-down exits.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported!"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300

SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
RD082_PQ = ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit/rd082_rich_45feat_2y.parquet"
RD083_PQ = ROOT / "sim-portfolio/backtests_astock2/rd083_rare_earth_metals_picker/rd083_waves_2y.parquet"
DAILY_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
DELIST_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet"
SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
SHARDS_DIR = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse/shards"
OUT_DIR = Path(__file__).resolve().parent
REPORT_JSON = OUT_DIR / "w5_report.json"

COST_DEFAULT = 1.20  # 120 bps round-trip default
LARGE_MCAP_YI = 100.0  # PIT real_free_mcap_yi >= 100 yi (~top 30-35% of C1, ~mid of RE)
GROUPS_ORDER = ["科技", "高端制造", "能源", "有色", "医疗", "中国宏观", "消费"]
MAIN_RULES = [
    "MA5_1d", "MA5_2d", "MA10_1d", "MA10_2d",
    "Fixed_D5", "Fixed_D10", "Fixed_D15",
    "Trail_6", "Trail_8", "Trail_10",
    "HardStop_5", "HardStop_7",
]
NEXT_OPEN_RULES = [
    "MA5_1d_no", "MA5_2d_no", "MA10_1d_no", "MA10_2d_no",
    "Trail_8_no", "HardStop_5_no",
]
INTRADAY_STOP_RULES = ["Trail_6_id", "Trail_8_id", "Trail_10_id", "HardStop_5_id", "HardStop_7_id"]
RE_EXTRA_RULES = ["Fixed_D20"]


def lim_pct(code: str) -> float:
    if code.startswith(("30", "68")):
        return 19.5
    if code.startswith(("8", "4", "92")):
        return 29.5
    return 9.5


def safe_float(v: Any) -> float | None:
    if v is None:
        return None
    f = float(v)
    return round(f, 4) if np.isfinite(f) else None


def cluster_stats(
    vals: np.ndarray,
    dates: np.ndarray,
    cost_pct: float = 0.0,
    csi_vals: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute n_obs, n_days, mean, median, win_rate, date-clustered t-stat, 2025/2026 splits."""
    v = np.asarray(vals, dtype=float)
    d = np.asarray(dates, dtype=str)
    mask = np.isfinite(v)
    if csi_vals is not None:
        c = np.asarray(csi_vals, dtype=float)
        mask &= np.isfinite(c)
        ex = v[mask] - cost_pct - c[mask]
    else:
        ex = None
    vm = v[mask] - cost_pct
    dm = d[mask]
    n = int(vm.size)
    if n == 0:
        return {"n_obs": 0, "n_days": 0}

    def _cstats(arr: np.ndarray, dts: np.ndarray) -> dict[str, Any]:
        mu = float(np.mean(arr))
        med = float(np.median(arr))
        wr = float(np.mean(arr > 0) * 100.0)
        uniq, inv = np.unique(dts, return_inverse=True)
        g = int(uniq.size)
        if g >= 2:
            s_g = np.bincount(inv, weights=arr - mu)
            var_c = (g / (g - 1.0)) * float(np.sum(s_g * s_g)) / (float(arr.size) ** 2)
            se_c = np.sqrt(max(var_c, 0.0))
            t_c = mu / se_c if se_c > 1e-12 else 0.0
            day_means = np.bincount(inv, weights=arr) / np.bincount(inv)
            day_mu = float(np.mean(day_means))
            day_sd = float(np.std(day_means, ddof=1))
            t_day = day_mu / (day_sd / np.sqrt(g)) if day_sd > 1e-12 else 0.0
        else:
            t_c = np.nan
            t_day = np.nan
            day_mu = mu
        return {
            "n_obs": int(arr.size), "n_days": g,
            "mean": safe_float(mu), "median": safe_float(med),
            "wave_mean": safe_float(day_mu), "win_rate": safe_float(wr),
            "clustered_t": safe_float(t_c), "wave_t": safe_float(t_day),
        }

    out = _cstats(vm, dm)
    yrs = np.array([x[:4] for x in dm])
    for yr in ("2025", "2026"):
        ym = yrs == yr
        if ym.sum() > 0:
            ys = _cstats(vm[ym], dm[ym])
            out[f"y{yr}"] = {
                "n_obs": ys["n_obs"], "n_days": ys["n_days"],
                "mean": ys["mean"], "median": ys["median"],
                "win_rate": ys["win_rate"], "clustered_t": ys["clustered_t"],
            }
        else:
            out[f"y{yr}"] = {"n_obs": 0, "n_days": 0}
    if ex is not None:
        es = _cstats(ex, dm)
        out["csi300_net_excess"] = es["mean"]
        out["csi300_net_excess_med"] = es["median"]
        out["csi300_net_excess_t"] = es["clustered_t"]
        out["csi300_net_excess_wave_mean"] = es["wave_mean"]
        out["csi300_net_excess_wave_t"] = es["wave_t"]
        for yr in ("2025", "2026"):
            ym = yrs == yr
            if ym.sum() > 0:
                eys = _cstats(ex[ym], dm[ym])
                out[f"y{yr}"]["csi300_net_excess"] = eys["mean"]
                out[f"y{yr}"]["csi300_net_excess_med"] = eys["median"]
                out[f"y{yr}"]["csi300_net_excess_t"] = eys["clustered_t"]
    return out


def paired_diff_stats(a: np.ndarray, b: np.ndarray, dates: np.ndarray) -> dict[str, Any]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    st = cluster_stats(diff, dates, cost_pct=0.0, csi_vals=None)
    st["a_beats_b_pct"] = safe_float(np.nanmean(diff > 0) * 100.0) if np.isfinite(diff).any() else None
    return st


def load_all_data() -> dict[str, Any]:
    t0 = time.time()
    ssot = pd.read_parquet(SSOT_PQ)
    ssot["c1_buy"] = ssot["c1_buy"].map(lambda x: bool(x) if pd.notna(x) else False)
    ssot["buy_date"] = ssot["buy_date"].astype(str).str[:10]
    ssot["trade_date"] = ssot["trade_date"].astype(str).str[:10]

    rd082 = pd.read_parquet(RD082_PQ)
    rd082["buy_date"] = rd082["buy_date"].astype(str).str[:10]
    merge_cols = [
        "buy_date", "std_gap", "top1_pos_share", "lu_cnt", "lu_med_gap",
        "bowley", "mean_ex", "med_ex", "track_r20_prev", "l1_streak",
        "l3_streak", "csi_vs_ma20", "mkt_up_ratio", "t0_std",
    ]
    keep_cols = [c for c in merge_cols if c in rd082.columns]
    c1 = ssot[ssot["c1_buy"]].merge(rd082[keep_cols], on="buy_date", how="left")
    a7 = (c1["std_gap"] >= 2.0) | (c1["top1_pos_share"] >= 0.45)
    c1["tier"] = np.where(a7 & (c1["lu_cnt"] < 4), "S", np.where(a7 & (c1["lu_cnt"] >= 4), "A", "B"))
    c1["tier_ab"] = np.where(c1["tier"] == "S", "S", "A/B")

    pools_raw = json.loads(POOLS_JSON.read_text(encoding="utf-8"))
    seg_to_codes: dict[str, list[str]] = {}
    seg_to_l1: dict[str, str] = {}
    for l1, segs in pools_raw["l1_segments"].items():
        for s in segs:
            nm = s["seg"]
            seg_to_codes[nm] = sorted({str(c).split(".")[0].zfill(6) for c in s["codes"] if c})
            seg_to_l1[nm] = l1

    rd083 = pd.read_parquet(RD083_PQ)
    rd083["code"] = rd083["code"].astype(str).str.zfill(6)
    rd083["bd"] = rd083["bd"].astype(str).str[:10]
    rd083["td"] = rd083["td"].astype(str).str[:10]

    c1_matched = c1[c1["l3_name_1"].isin(seg_to_codes)].copy().reset_index(drop=True)
    all_codes = sorted(
        {c for nm in c1_matched["l3_name_1"].unique() for c in seg_to_codes[nm]}
        | set(rd083["code"].unique())
    )

    cols = ["ticker", "date", "open", "high", "low", "close", "volume", "amount", "qfq_factor"]
    dfs = []
    for p in (DAILY_PQ, DELIST_PQ):
        if p.exists():
            d = (
                pl.scan_parquet(p)
                .select(cols)
                .filter(
                    (pl.col("ticker").cast(pl.String).str.slice(0, 6).is_in(all_codes))
                    & (pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-06-01")
                )
                .with_columns([
                    pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
                    pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                    pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0))
                    .then(pl.col("qfq_factor")).otherwise(1.0).alias("qf"),
                ])
                .with_columns([
                    (pl.col("open") / pl.col("qf")).alias("ao"),
                    (pl.col("high") / pl.col("qf")).alias("ah"),
                    (pl.col("low") / pl.col("qf")).alias("al"),
                    (pl.col("close") / pl.col("qf")).alias("ac"),
                ])
                .select(["code", "dt", "open", "close", "ao", "ah", "al", "ac", "volume", "amount", "qf"])
                .collect(engine="streaming").to_pandas()
            )
            dfs.append(d)
    px = pd.concat(dfs, ignore_index=True).drop_duplicates(["code", "dt"], keep="first").sort_values(["code", "dt"])

    sfc = (
        pl.scan_parquet(SFC_PQ)
        .select(["date", "code6", "name", "is_st", "real_free_mcap_yi", "amt_20d_mean", "amt_yi", "fund_hold_pct_float"])
        .filter((pl.col("code6").is_in(all_codes)) & (pl.col("date") >= "2024-12-01"))
        .with_columns(pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"))
        .sort(["code6", "dt"])
        .collect(engine="streaming").to_pandas()
    )
    sfc_idx = sfc.drop_duplicates(["dt", "code6"], keep="last").set_index(["dt", "code6"])

    csi = load_csi300()
    csi_dates = sorted(csi.keys())
    print(f"[load] codes={len(all_codes)} px_rows={len(px)} sfc_rows={len(sfc)} "
          f"c1_all={len(c1)} c1_matched={len(c1_matched)} rd083_rows={len(rd083)} "
          f"csi_max={csi_dates[-1]} ({time.time()-t0:.2f}s)")
    return {
        "c1_all": c1, "c1_matched": c1_matched, "rd083": rd083,
        "seg_to_codes": seg_to_codes, "seg_to_l1": seg_to_l1,
        "px": px, "sfc_idx": sfc_idx, "csi": csi, "csi_max": csi_dates[-1],
    }


def build_price_matrices(px: pd.DataFrame) -> dict[str, Any]:
    pv_o = px.pivot_table(index="dt", columns="code", values="ao")
    pv_h = px.pivot_table(index="dt", columns="code", values="ah")
    pv_l = px.pivot_table(index="dt", columns="code", values="al")
    pv_c = px.pivot_table(index="dt", columns="code", values="ac")
    pv_v = px.pivot_table(index="dt", columns="code", values="volume")
    pv_ro = px.pivot_table(index="dt", columns="code", values="open")
    pv_rc = px.pivot_table(index="dt", columns="code", values="close")
    pv_qf = px.pivot_table(index="dt", columns="code", values="qf")
    dts = list(pv_c.index)
    d2i = {d: i for i, d in enumerate(dts)}
    codes = list(pv_c.columns)
    c2j = {c: j for j, c in enumerate(codes)}

    ma5_df = pv_c.rolling(5, min_periods=5).mean()
    ma10_df = pv_c.rolling(10, min_periods=10).mean()
    ret1_df = pv_c.pct_change(fill_method=None)

    return {
        "dts": dts, "d2i": d2i, "codes": codes, "c2j": c2j,
        "O": pv_o.to_numpy(float), "H": pv_h.to_numpy(float),
        "L": pv_l.to_numpy(float), "C": pv_c.to_numpy(float),
        "V": pv_v.to_numpy(float), "RO": pv_ro.to_numpy(float),
        "RC": pv_rc.to_numpy(float), "QF": pv_qf.to_numpy(float),
        "MA5": ma5_df.to_numpy(float), "MA10": ma10_df.to_numpy(float),
        "RET1": ret1_df.to_numpy(float),
    }


def _csi_pair(csi: dict[str, tuple[float, float]], csi_max: str, bd: str, ed: str, exit_at_open: bool = False) -> float:
    b = csi.get(bd)
    e_key = ed if ed in csi else (csi_max if ed > csi_max else None)
    e = csi.get(e_key) if e_key else None
    if not b or not e or b[0] <= 0:
        return np.nan
    ep = e[0] if exit_at_open else e[1]
    return (ep / b[0] - 1.0) * 100.0 if ep > 0 else np.nan


def _csi_from_d2o(csi: dict[str, tuple[float, float]], csi_max: str, d2: str, ed: str, exit_at_open: bool = False) -> float:
    b = csi.get(d2)
    e_key = ed if ed in csi else (csi_max if ed > csi_max else None)
    e = csi.get(e_key) if e_key else None
    if not b or not e or b[0] <= 0:
        return np.nan
    ep = e[0] if exit_at_open else e[1]
    return (ep / b[0] - 1.0) * 100.0 if ep > 0 else np.nan


def _compute_track_series(
    codes: list[str],
    pm: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build equal-weight track index (daily ret, idx, ma5, ma10) strictly causally."""
    idxs = [pm["c2j"][c] for c in codes if c in pm["c2j"]]
    r_mat = pm["RET1"][:, idxs]
    r_clean = np.where((r_mat > -0.35) & (r_mat < 0.35), r_mat, np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ew_r = np.nanmean(r_clean, axis=1)
    ew_r = np.where(np.isfinite(ew_r), ew_r, 0.0)
    idx = np.cumprod(1.0 + ew_r) * 100.0
    s = pd.Series(idx)
    return ew_r, idx, s.rolling(5, min_periods=5).mean().to_numpy(float), s.rolling(10, min_periods=10).mean().to_numpy(float)


def _find_sellable_day(
    k_start: int,
    cap: int,
    bi: int,
    c_arr: np.ndarray,
    o_arr: np.ndarray,
    h_arr: np.ndarray,
    l_arr: np.ndarray,
    v_arr: np.ndarray,
    lim: float,
    use_open: bool = False,
) -> tuple[int, bool]:
    """Find first non-halted, non-yizi-limit-down day >= k_start within cap."""
    k_start = min(k_start, cap - 1)
    deferred = False
    for k in range(k_start, cap):
        gi = bi + k
        cv, ov, hv, lv, vv = c_arr[gi], o_arr[gi], h_arr[gi], l_arr[gi], v_arr[gi]
        if not (np.isfinite(cv) and np.isfinite(ov) and vv > 0):
            continue
        prev_c = c_arr[gi - 1] if gi > 0 else np.nan
        is_ld = False
        if np.isfinite(prev_c) and prev_c > 0:
            px_chk = ov if use_open else cv
            ret_pct = (px_chk / prev_c - 1.0) * 100.0
            if ret_pct <= -lim and abs(hv - lv) <= 1e-6 * max(px_chk, 1e-6):
                is_ld = True
        if not is_ld:
            return k, deferred
        deferred = True
    return cap - 1, deferred


def _simulate_stock_wave(
    bi: int,
    cap: int,
    j: int,
    code: str,
    pm: dict[str, Any],
    trk_idx: np.ndarray,
    trk_ma5: np.ndarray,
    trk_ma10: np.ndarray,
    bsk_idx: np.ndarray | None,
    bsk_ma5: np.ndarray | None,
    bsk_ma10: np.ndarray | None,
    csi: dict[str, tuple[float, float]],
    csi_max: str,
) -> dict[str, Any]:
    """Simulate ALL exit rules for a single (stock, buy_date) wave with strict A-share T+1 & LD deferral."""
    O, H, L, C, V = pm["O"][:, j], pm["H"][:, j], pm["L"][:, j], pm["C"][:, j], pm["V"][:, j]
    MA5, MA10 = pm["MA5"][:, j], pm["MA10"][:, j]
    dts = pm["dts"]
    lim = lim_pct(code)
    o0 = O[bi]
    c0 = C[bi]
    bd = dts[bi]
    d2_dt = dts[bi + 1]
    d1_oc = (c0 / o0 - 1.0) * 100.0 if (np.isfinite(c0) and o0 > 0) else np.nan
    d1_mid = 0.5 * (o0 + c0)

    def _sellable_close(k: int) -> bool:
        gi = bi + k
        cv, hv, lv, vv = C[gi], H[gi], L[gi], V[gi]
        if not (np.isfinite(cv) and vv > 0):
            return False
        pc = C[gi - 1] if gi > 0 else np.nan
        if np.isfinite(pc) and pc > 0:
            if (cv / pc - 1.0) * 100.0 <= -lim and abs(hv - lv) <= 1e-6 * max(cv, 1e-6):
                return False
        return True

    def _ret_at(k: int, use_open: bool = False, custom_px: float | None = None) -> tuple[float, float, float, int]:
        gi = bi + k
        px_e = custom_px if custom_px is not None else (O[gi] if use_open else C[gi])
        if not np.isfinite(px_e) or px_e <= 0:
            for g2 in range(gi, bi - 1, -1):
                if np.isfinite(C[g2]) and C[g2] > 0:
                    px_e = C[g2]
                    gi = g2
                    break
        r_d1 = (px_e / o0 - 1.0) * 100.0
        ed = dts[gi]
        csi_r = _csi_pair(csi, csi_max, bd, ed, exit_at_open=use_open and custom_px is None)
        o1 = O[bi + 1]
        r_d2 = (px_e / o1 - 1.0) * 100.0 if (np.isfinite(o1) and o1 > 0 and k >= 1) else np.nan
        return r_d1, csi_r, r_d2, gi - bi

    res: dict[str, Any] = {"d1_oc": d1_oc, "d1_mid_reclaim_d2c": np.nan, "ld_deferred_cnt": 0}
    last_c_seen = c0
    peak_c = c0 if np.isfinite(c0) else o0
    peak_h_prev = H[bi] if np.isfinite(H[bi]) else o0
    s_ma5 = s_ma10 = t_s_ma5 = t_s_ma10 = b_s_ma5 = b_s_ma10 = 0
    k_hit: dict[str, int] = {}
    k_hit_px: dict[str, float] = {}

    for k in range(cap):
        gi = bi + k
        cv, ov, hv, lv, vv = C[gi], O[gi], H[gi], L[gi], V[gi]
        traded = np.isfinite(cv) and vv > 0
        if traded:
            last_c_seen = cv
            if cv > peak_c:
                peak_c = cv
            if np.isfinite(MA5[gi]):
                s_ma5 = s_ma5 + 1 if cv < MA5[gi] else 0
            if np.isfinite(MA10[gi]):
                s_ma10 = s_ma10 + 1 if cv < MA10[gi] else 0
        if np.isfinite(trk_idx[gi]) and np.isfinite(trk_ma5[gi]):
            t_s_ma5 = t_s_ma5 + 1 if trk_idx[gi] < trk_ma5[gi] else 0
        if np.isfinite(trk_idx[gi]) and np.isfinite(trk_ma10[gi]):
            t_s_ma10 = t_s_ma10 + 1 if trk_idx[gi] < trk_ma10[gi] else 0
        if bsk_idx is not None and bsk_ma5 is not None and bsk_ma10 is not None:
            if np.isfinite(bsk_idx[k]) and np.isfinite(bsk_ma5[k]):
                b_s_ma5 = b_s_ma5 + 1 if bsk_idx[k] < bsk_ma5[k] else 0
            if np.isfinite(bsk_idx[k]) and np.isfinite(bsk_ma10[k]):
                b_s_ma10 = b_s_ma10 + 1 if bsk_idx[k] < bsk_ma10[k] else 0

        if k == 1 and traded:
            res["d1_mid_reclaim_d2c"] = 1.0 if cv >= d1_mid else 0.0

        if k >= 1:
            sell_ok = _sellable_close(k)
            if traded:
                for pct in (6, 8, 10):
                    rk = f"Trail_{pct}_id"
                    if rk not in k_hit:
                        trig = peak_h_prev * (1.0 - pct / 100.0)
                        if lv <= trig and sell_ok:
                            k_hit[rk] = k
                            k_hit_px[rk] = min(ov, trig)
                for pct in (5, 7):
                    rk = f"HardStop_{pct}_id"
                    if rk not in k_hit:
                        trig = o0 * (1.0 - pct / 100.0)
                        if lv <= trig and sell_ok:
                            k_hit[rk] = k
                            k_hit_px[rk] = min(ov, trig)
            if "MA5_1d" not in k_hit and s_ma5 >= 1 and sell_ok:
                k_hit["MA5_1d"] = k
            if "MA5_2d" not in k_hit and s_ma5 >= 2 and sell_ok:
                k_hit["MA5_2d"] = k
            if "MA5_2d_rd083" not in k_hit and k >= 2 and s_ma5 >= 2 and sell_ok:
                k_hit["MA5_2d_rd083"] = k
            if "MA10_1d" not in k_hit and s_ma10 >= 1 and sell_ok:
                k_hit["MA10_1d"] = k
            if "MA10_2d" not in k_hit and s_ma10 >= 2 and sell_ok:
                k_hit["MA10_2d"] = k
            if "Trail_6" not in k_hit and last_c_seen <= peak_c * 0.94 and sell_ok:
                k_hit["Trail_6"] = k
            if "Trail_8" not in k_hit and last_c_seen <= peak_c * 0.92 and sell_ok:
                k_hit["Trail_8"] = k
            if "Trail_10" not in k_hit and last_c_seen <= peak_c * 0.90 and sell_ok:
                k_hit["Trail_10"] = k
            if "HardStop_5" not in k_hit and last_c_seen <= o0 * 0.95 and sell_ok:
                k_hit["HardStop_5"] = k
            if "HardStop_7" not in k_hit and last_c_seen <= o0 * 0.93 and sell_ok:
                k_hit["HardStop_7"] = k
            if "Track_MA5_1d" not in k_hit and t_s_ma5 >= 1 and sell_ok:
                k_hit["Track_MA5_1d"] = k
            if "Track_MA5_2d" not in k_hit and t_s_ma5 >= 2 and sell_ok:
                k_hit["Track_MA5_2d"] = k
            if "Track_MA10_1d" not in k_hit and t_s_ma10 >= 1 and sell_ok:
                k_hit["Track_MA10_1d"] = k
            if "Track_MA10_2d" not in k_hit and t_s_ma10 >= 2 and sell_ok:
                k_hit["Track_MA10_2d"] = k
            if bsk_idx is not None:
                if "Basket_MA5_2d" not in k_hit and b_s_ma5 >= 2 and sell_ok:
                    k_hit["Basket_MA5_2d"] = k
                if "Basket_MA10_2d" not in k_hit and b_s_ma10 >= 2 and sell_ok:
                    k_hit["Basket_MA10_2d"] = k
            if "MA5_1d_raw" not in k_hit and s_ma5 >= 1:
                k_hit["MA5_1d_raw"] = k

        if traded and np.isfinite(hv) and hv > peak_h_prev:
            peak_h_prev = hv

    for m in ("MA5_2d", "MA10_2d"):
        k_hit[f"Or_{m}"] = min(k_hit.get(m, cap - 1), k_hit.get(f"Track_{m}", cap - 1))
        k_hit[f"And_{m}"] = max(k_hit.get(m, cap - 1), k_hit.get(f"Track_{m}", cap - 1))

    for h_lbl, h_k in [("Fixed_D2", 1), ("Fixed_D5", 4), ("Fixed_D10", 9), ("Fixed_D15", 14), ("Fixed_D20", 19)]:
        if h_k < cap:
            ke, _ = _find_sellable_day(h_k, cap, bi, C, O, H, L, V, lim, use_open=False)
            k_hit[h_lbl] = ke

    kd2o, ld_d2o = _find_sellable_day(1, cap, bi, C, O, H, L, V, lim, use_open=True)
    r_d2o, csi_d2o, r_d2o_inc, h_d2o = _ret_at(kd2o, use_open=True)
    res["Cut_D2_Open_r"] = r_d2o
    res["Cut_D2_Open_csi"] = csi_d2o
    res["Cut_D2_Open_inc"] = 0.0 if (kd2o == 1 and not ld_d2o) else r_d2o_inc
    res["Cut_D2_Open_csi_d2"] = 0.0 if (kd2o == 1 and not ld_d2o) else _csi_from_d2o(csi, csi_max, d2_dt, dts[bi + h_d2o], True)

    if k_hit.get("MA5_1d", cap - 1) > k_hit.get("MA5_1d_raw", cap - 1):
        res["ld_deferred_cnt"] = 1

    all_close_rules = (
        MAIN_RULES + ["MA5_2d_rd083", "Fixed_D2", "Fixed_D20"]
        + ["Track_MA5_1d", "Track_MA5_2d", "Track_MA10_1d", "Track_MA10_2d"]
        + ["Basket_MA5_2d", "Basket_MA10_2d", "Or_MA5_2d", "And_MA5_2d", "Or_MA10_2d", "And_MA10_2d"]
        + INTRADAY_STOP_RULES
    )
    for rk in all_close_rules:
        if rk == "Fixed_D20" and cap < 20:
            continue
        ke = k_hit.get(rk, cap - 1)
        r1, csir, r2, hd = _ret_at(ke, use_open=False, custom_px=k_hit_px.get(rk))
        res[f"{rk}_r"] = r1
        res[f"{rk}_csi"] = csir
        res[f"{rk}_inc"] = r2
        res[f"{rk}_csi_d2"] = _csi_from_d2o(csi, csi_max, d2_dt, dts[bi + hd], False)
        res[f"{rk}_hd"] = hd + 1

    for base_rk in ("MA5_1d", "MA5_2d", "MA10_1d", "MA10_2d", "Trail_8", "HardStop_5"):
        ksig = k_hit.get(base_rk)
        if ksig is not None and ksig + 1 < cap:
            ke, _ = _find_sellable_day(ksig + 1, cap, bi, C, O, H, L, V, lim, use_open=True)
            use_op = True
        else:
            ke = cap - 1
            use_op = False
        r1, csir, _, hd = _ret_at(ke, use_open=use_op)
        rk = f"{base_rk}_no"
        res[f"{rk}_r"] = r1
        res[f"{rk}_csi"] = csir
        res[f"{rk}_hd"] = hd + 1

    reclaim_c = res["d1_mid_reclaim_d2c"] == 1.0
    for cont in ("MA5_2d", "MA10_2d", "Fixed_D10", "Fixed_D15"):
        rk = f"FailMid_{cont}"
        if reclaim_c:
            ke = k_hit.get(cont, cap - 1)
        else:
            ke, _ = _find_sellable_day(1, cap, bi, C, O, H, L, V, lim, use_open=False)
        r1, csir, r2, hd = _ret_at(ke, use_open=False)
        res[f"{rk}_r"] = r1
        res[f"{rk}_csi"] = csir
        res[f"{rk}_inc"] = r2
        res[f"{rk}_csi_d2"] = _csi_from_d2o(csi, csi_max, d2_dt, dts[bi + hd], False)
        res[f"{rk}_hd"] = hd + 1

    w_c = C[bi:bi + cap]
    w_c = w_c[np.isfinite(w_c)]
    res["max_gain_cap"] = float((w_c.max() / o0 - 1.0) * 100.0) if w_c.size else np.nan
    res["max_dd_cap"] = float((w_c.min() / o0 - 1.0) * 100.0) if w_c.size else np.nan
    for rk in MAIN_RULES:
        res[f"{rk}_k"] = int(k_hit.get(rk, cap - 1))
    return res


def _get_pit_sfc(sfc_idx: pd.DataFrame, td: str, code: str) -> tuple[bool, float, float]:
    """Strict PIT lookup on trade_date td (no future info)."""
    if (td, code) not in sfc_idx.index:
        return False, np.nan, np.nan
    sr = sfc_idx.loc[(td, code)]
    if isinstance(sr, pd.DataFrame):
        sr = sr.iloc[-1]
    is_st = bool(sr["is_st"]) if pd.notna(sr["is_st"]) else False
    fm = float(sr["real_free_mcap_yi"]) if pd.notna(sr["real_free_mcap_yi"]) else np.nan
    a20 = float(sr["amt_20d_mean"]) if pd.notna(sr["amt_20d_mean"]) else np.nan
    return is_st, fm, a20


def build_c1_waves(data: dict[str, Any], pm: dict[str, Any], cap: int = 15) -> tuple[pd.DataFrame, dict[str, int]]:
    t0 = time.time()
    c1 = data["c1_matched"]
    seg_to_codes = data["seg_to_codes"]
    sfc_idx = data["sfc_idx"]
    csi, csi_max = data["csi"], data["csi_max"]
    dts, d2i, c2j = pm["dts"], pm["d2i"], pm["c2j"]
    O, H, L, C, V = pm["O"], pm["H"], pm["L"], pm["C"], pm["V"]

    trk_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    audit = {
        "c1_matched_total": int(len(c1)), "c1_skipped_lt_cap": 0, "c1_used_waves": 0,
        "st_excluded": 0, "yizi_up_excluded": 0, "non_yizi_lim_open_excluded": 0,
        "missing_or_susp_excluded": 0, "stock_waves_kept": 0, "ld_deferred_ma5": 0,
    }
    rows: list[dict[str, Any]] = []
    for r in c1.itertuples(index=False):
        td, bd, seg = r.trade_date, r.buy_date, r.l3_name_1
        ti, bi = d2i.get(td), d2i.get(bd)
        if ti is None or bi is None or bi + cap > len(dts):
            audit["c1_skipped_lt_cap"] += 1
            continue
        codes = seg_to_codes.get(seg, [])
        if seg not in trk_cache:
            trk_cache[seg] = _compute_track_series(codes, pm)
        ew_r, trk_idx, trk_ma5, trk_ma10 = trk_cache[seg]

        tradable_codes: list[tuple[str, int, float, float, float]] = []
        for c in codes:
            j = c2j.get(c)
            if j is None:
                audit["missing_or_susp_excluded"] += 1
                continue
            p0, o0, h0, l0, v0 = C[ti, j], O[bi, j], H[bi, j], L[bi, j], V[bi, j]
            if not (np.isfinite(p0) and p0 > 0 and np.isfinite(o0) and o0 > 0 and v0 > 0):
                audit["missing_or_susp_excluded"] += 1
                continue
            is_st, fm, a20 = _get_pit_sfc(sfc_idx, td, c)
            if is_st:
                audit["st_excluded"] += 1
                continue
            gap = (o0 / p0 - 1.0) * 100.0
            lp = lim_pct(c)
            if gap >= lp:
                if abs(h0 - l0) <= 1e-6 * o0:
                    audit["yizi_up_excluded"] += 1
                else:
                    audit["non_yizi_lim_open_excluded"] += 1
                continue
            tradable_codes.append((c, j, gap, fm, a20))

        if not tradable_codes:
            continue
        audit["c1_used_waves"] += 1

        # Causal basket index using ONLY tradable codes in this wave
        b_codes = [x[0] for x in tradable_codes]
        _, b_idx_full, b_ma5_full, b_ma10_full = _compute_track_series(b_codes, pm)
        bsk_idx = b_idx_full[bi:bi + cap]
        bsk_ma5 = b_ma5_full[bi:bi + cap]
        bsk_ma10 = b_ma10_full[bi:bi + cap]
        trk_d1_oc = float(np.nanmean([(C[bi, x[1]] / O[bi, x[1]] - 1.0) * 100.0 for x in tradable_codes]))

        for c, j, gap, fm, a20 in tradable_codes:
            sim = _simulate_stock_wave(
                bi, cap, j, c, pm, trk_idx, trk_ma5, trk_ma10,
                bsk_idx, bsk_ma5, bsk_ma10, csi, csi_max,
            )
            audit["ld_deferred_ma5"] += int(sim["ld_deferred_cnt"])
            sim.update({
                "source": "C1", "td": td, "bd": bd, "yr": bd[:4], "ym": bd[:7],
                "seg": seg, "l1_name": r.l1_name_1, "group": r.group_1,
                "tier": r.tier, "tier_ab": r.tier_ab, "code": c,
                "gap": gap, "fmcap": fm, "amt20": a20,
                "mcap_bin": "大盘(>=100亿)" if (np.isfinite(fm) and fm >= LARGE_MCAP_YI) else ("中小盘(<100亿)" if np.isfinite(fm) else "缺失"),
                "mcap_bin3": (
                    "大盘(>=100亿)" if (np.isfinite(fm) and fm >= 100.0)
                    else ("中盘(40-100亿)" if (np.isfinite(fm) and fm >= 40.0)
                          else ("小盘(<40亿)" if np.isfinite(fm) else "缺失"))
                ),
                "is20": c.startswith(("30", "68")),
                "trk_d1_oc": trk_d1_oc,
                "std_gap": r.std_gap, "lu_cnt": r.lu_cnt, "track_r20_prev": r.track_r20_prev,
            })
            rows.append(sim)
    df = pd.DataFrame(rows)
    audit["stock_waves_kept"] = int(len(df))
    print(f"[c1_waves] cap={cap} waves={audit['c1_used_waves']} stocks={len(df)} "
          f"st_ex={audit['st_excluded']} yizi_ex={audit['yizi_up_excluded']} "
          f"ld_def={audit['ld_deferred_ma5']} ({time.time()-t0:.2f}s)")
    return df, audit


def build_re_waves(data: dict[str, Any], pm: dict[str, Any], cap: int = 20) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Re-simulate all 90 RD083 Rare Earth waves directly from daily DB (cap=20 or cap=15)."""
    t0 = time.time()
    rd083 = data["rd083"]
    seg_to_codes = data["seg_to_codes"]
    csi, csi_max = data["csi"], data["csi_max"]
    dts, d2i, c2j = pm["dts"], pm["d2i"], pm["c2j"]
    O, C = pm["O"], pm["C"]

    trk_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    rows: list[dict[str, Any]] = []
    parity_diffs: dict[str, list[float]] = {k: [] for k in ("d5", "d10", "d20", "ma5_1d", "ma5_2d_rd083", "ma10_1d", "ma10_2d")}

    for (seg, bd), g in rd083.groupby(["seg", "bd"]):
        bi = d2i.get(bd)
        if bi is None or bi + 2 > len(dts):
            continue
        eff_cap = min(cap, len(dts) - bi)
        codes_pool = seg_to_codes.get(seg, sorted(g["code"].unique().tolist()))
        if seg not in trk_cache:
            trk_cache[seg] = _compute_track_series(codes_pool, pm)
        _, trk_idx, trk_ma5, trk_ma10 = trk_cache[seg]

        b_codes = [c for c in g["code"].tolist() if c in c2j]
        _, b_idx_full, b_ma5_full, b_ma10_full = _compute_track_series(b_codes, pm)
        bsk_idx = b_idx_full[bi:bi + eff_cap]
        bsk_ma5 = b_ma5_full[bi:bi + eff_cap]
        bsk_ma10 = b_ma10_full[bi:bi + eff_cap]
        trk_d1_oc = float(np.nanmean([(C[bi, c2j[c]] / O[bi, c2j[c]] - 1.0) * 100.0 for c in b_codes if np.isfinite(O[bi, c2j[c]]) and O[bi, c2j[c]] > 0]))

        for r in g.itertuples(index=False):
            j = c2j.get(r.code)
            if j is None:
                continue
            sim = _simulate_stock_wave(
                bi, eff_cap, j, r.code, pm, trk_idx, trk_ma5, trk_ma10,
                bsk_idx, bsk_ma5, bsk_ma10, csi, csi_max,
            )
            fm = float(r.fmcap) if pd.notna(r.fmcap) else np.nan
            sim.update({
                "source": "RE", "td": r.td, "bd": bd, "yr": bd[:4], "ym": bd[:7],
                "seg": seg, "l1_name": "稀土永磁与战略小金属", "group": "有色",
                "tier": "RE", "tier_ab": "RE", "code": r.code, "gap": r.gap,
                "fmcap": fm, "amt20": r.amt20, "eff_cap": eff_cap,
                "mcap_bin": "大盘(>=100亿)" if (np.isfinite(fm) and fm >= LARGE_MCAP_YI) else ("中小盘(<100亿)" if np.isfinite(fm) else "缺失"),
                "mcap_bin3": (
                    "大盘(>=100亿)" if (np.isfinite(fm) and fm >= 100.0)
                    else ("中盘(40-100亿)" if (np.isfinite(fm) and fm >= 40.0)
                          else ("小盘(<40亿)" if np.isfinite(fm) else "缺失"))
                ),
                "is20": bool(r.is20), "trk_d1_oc": trk_d1_oc,
            })
            if eff_cap >= 20:
                for col_old, col_new in [
                    ("d5", "Fixed_D5_r"), ("d10", "Fixed_D10_r"), ("d20", "Fixed_D20_r"),
                    ("ma5_1d", "MA5_1d_r"), ("ma5_2d_rd083", "MA5_2d_rd083_r"),
                    ("ma10_1d", "MA10_1d_r"), ("ma10_2d", "MA10_2d_r"),
                ]:
                    ov = getattr(r, "ma5_2d" if col_old == "ma5_2d_rd083" else col_old)
                    nv = sim.get(col_new)
                    if pd.notna(ov) and nv is not None and np.isfinite(nv):
                        parity_diffs[col_old].append(abs(float(nv) - float(ov)))
            rows.append(sim)

    df = pd.DataFrame(rows)
    parity = {
        k: {
            "n": len(v),
            "max_abs_diff_pct": safe_float(np.max(v)) if v else None,
            "mean_abs_diff_pct": safe_float(np.mean(v)) if v else None,
        }
        for k, v in parity_diffs.items()
    }
    print(f"[re_waves] cap={cap} waves={df[['seg','bd']].drop_duplicates().shape[0]} stocks={len(df)} "
          f"ma5_1d_parity_mean={parity['ma5_1d']['mean_abs_diff_pct']} ({time.time()-t0:.2f}s)")
    return df, {"n_waves": int(df[["seg", "bd"]].drop_duplicates().shape[0]), "n_rows": int(len(df)), "rd083_parity": parity}


def add_d2_5m_midpoint_check(df_c1: pd.DataFrame, pm: dict[str, Any]) -> dict[str, Any]:
    """For D1_oc <= -2% stocks, test if D2 10:00 5m reclaim of D1 midpoint beats waiting for D2 close."""
    sub = df_c1[df_c1["d1_oc"] <= -2.0].copy()
    if sub.empty:
        return {"n_checked": 0}
    dts, d2i, c2j = pm["dts"], pm["d2i"], pm["c2j"]
    RO, RC, QF = pm["RO"], pm["RC"], pm["QF"]
    need: dict[str, list[tuple[int, str, str, float, int]]] = {}
    for idx, r in sub.iterrows():
        bi = d2i.get(r["bd"])
        j = c2j.get(r["code"])
        if bi is None or j is None or bi + 1 >= len(dts):
            continue
        # Verify qfq unchanged between D1 and D2 for clean raw ratio comparison
        qf0, qf1 = QF[bi, j], QF[bi + 1, j]
        if not (np.isfinite(qf0) and np.isfinite(qf1) and abs(qf0 - qf1) <= 1e-6 * max(qf0, 1.0)):
            continue
        d1_mid_raw = 0.5 * (RO[bi, j] + RC[bi, j])
        if not (np.isfinite(d1_mid_raw) and d1_mid_raw > 0):
            continue
        need.setdefault(r["code"], []).append((idx, dts[bi + 1], r["bd"], d1_mid_raw, bi))

    recs = []
    for c, items in need.items():
        fp = SHARDS_DIR / f"{c}.parquet"
        if not fp.exists():
            continue
        d2_list = list({x[1] for x in items})
        try:
            df5 = (
                pl.scan_parquet(fp)
                .select(["date", "hhmm_int", "close"])
                .filter((pl.col("date").is_in(d2_list)) & (pl.col("hhmm_int").is_in([1000, 1030, 1430])))
                .collect(engine="streaming").to_pandas()
            )
        except Exception:
            continue
        if df5.empty:
            continue
        lut = df5.set_index(["date", "hhmm_int"])["close"].to_dict()
        for idx, d2_dt, bd, d1_mid_raw, bi in items:
            p1000 = lut.get((d2_dt, 1000))
            if p1000 is None or not np.isfinite(p1000) or p1000 <= 0:
                continue
            j = c2j[c]
            o0_raw = RO[bi, j]
            o1_raw = RO[bi + 1, j]
            if not (np.isfinite(o0_raw) and o0_raw > 0 and np.isfinite(o1_raw) and o1_raw > 0):
                continue
            reclaimed_1000 = p1000 >= d1_mid_raw
            r_exit_1000_d1 = (p1000 / o0_raw - 1.0) * 100.0
            r_exit_1000_inc = (p1000 / o1_raw - 1.0) * 100.0
            row = df_c1.loc[idx]
            # If reclaimed at 10:00 -> hold MA5_2d; else sell at 10:00!
            r_strat_d1 = row["MA5_2d_r"] if reclaimed_1000 else r_exit_1000_d1
            r_strat_inc = row["MA5_2d_inc"] if reclaimed_1000 else r_exit_1000_inc
            r_ma10_d1 = row["MA10_2d_r"] if reclaimed_1000 else r_exit_1000_d1
            recs.append({
                "bd": bd, "d1_oc": row["d1_oc"], "reclaimed_1000": int(reclaimed_1000),
                "reclaimed_d2c": row["d1_mid_reclaim_d2c"],
                "fail1000_ma5_2d_r": r_strat_d1, "fail1000_ma5_2d_inc": r_strat_inc,
                "fail1000_ma10_2d_r": r_ma10_d1,
                "cut_1000_inc": r_exit_1000_inc,
                "hold_ma5_2d_inc": row["MA5_2d_inc"],
                "hold_ma10_2d_inc": row["MA10_2d_inc"],
                "faild2c_ma5_2d_inc": row["FailMid_MA5_2d_inc"],
                "cut_d2o_inc": row["Cut_D2_Open_inc"],
            })
    if not recs:
        return {"n_checked": 0}
    m = pd.DataFrame(recs)
    out: dict[str, Any] = {"n_checked": int(len(m)), "n_days": int(m["bd"].nunique())}
    for thr in (-2.0, -3.0, -4.0, -5.0):
        s = m[m["d1_oc"] <= thr]
        if len(s) < 10:
            continue
        bd_a = s["bd"].to_numpy()
        out[f"le_{int(abs(thr))}pct"] = {
            "n_obs": int(len(s)), "n_days": int(s["bd"].nunique()),
            "pct_reclaim_1000": safe_float(s["reclaimed_1000"].mean() * 100.0),
            "pct_reclaim_d2c": safe_float(s["reclaimed_d2c"].mean() * 100.0),
            "cut_1000_inc": cluster_stats(s["cut_1000_inc"].to_numpy(), bd_a),
            "fail1000_ma5_2d_inc": cluster_stats(s["fail1000_ma5_2d_inc"].to_numpy(), bd_a),
            "faild2c_ma5_2d_inc": cluster_stats(s["faild2c_ma5_2d_inc"].to_numpy(), bd_a),
            "hold_ma5_2d_inc": cluster_stats(s["hold_ma5_2d_inc"].to_numpy(), bd_a),
            "fail1000_minus_faild2c": paired_diff_stats(s["fail1000_ma5_2d_inc"].to_numpy(), s["faild2c_ma5_2d_inc"].to_numpy(), bd_a),
            "fail1000_minus_hold_ma5": paired_diff_stats(s["fail1000_ma5_2d_inc"].to_numpy(), s["hold_ma5_2d_inc"].to_numpy(), bd_a),
        }
    return out


def compute_portfolio_metrics(
    df: pd.DataFrame,
    pm: dict[str, Any],
    rule: str,
    cost_pct: float = COST_DEFAULT,
    csi: dict[str, tuple[float, float]] | None = None,
    k_slots: int = 5,
) -> dict[str, Any]:
    """Daily mark-to-market wave-equal-weight portfolio equity curve (active EW & capped-slot)."""
    dts, d2i, c2j = pm["dts"], pm["d2i"], pm["c2j"]
    O, C = pm["O"], pm["C"]
    min_bd, max_bd = df["bd"].min(), df["bd"].max()
    start_i = d2i[min_bd]
    end_i = min(d2i[max_bd] + 15, len(dts) - 1)
    n_cal = end_i - start_i + 1
    wave_sum = np.zeros(n_cal, dtype=float)
    wave_cnt = np.zeros(n_cal, dtype=float)
    csi_day = np.zeros(n_cal, dtype=float)
    for t_off in range(n_cal):
        gi = start_i + t_off
        if csi and gi > 0 and dts[gi] in csi and dts[gi - 1] in csi:
            p0, p1 = csi[dts[gi - 1]][1], csi[dts[gi]][1]
            if p0 > 0:
                csi_day[t_off] = p1 / p0 - 1.0

    half_c = cost_pct / 200.0
    k_col = f"{rule}_k"
    for bd, g in df.groupby("bd"):
        bi = d2i[bd]
        n_s = len(g)
        if n_s == 0:
            continue
        # Daily return of wave = equal-weight average across its open stocks on each day
        max_k = int(g[k_col].max())
        s_sum = np.zeros(max_k + 1, dtype=float)
        s_cnt = np.zeros(max_k + 1, dtype=float)
        for r in g.itertuples(index=False):
            j = c2j[r.code]
            ke = int(getattr(r, k_col))
            o0 = O[bi, j]
            if not np.isfinite(o0) or o0 <= 0:
                continue
            last_p = o0
            for k in range(ke + 1):
                gi = bi + k
                cp = C[gi, j]
                if not np.isfinite(cp) or cp <= 0:
                    cp = last_p
                dr = (cp / last_p - 1.0)
                if k == 0:
                    dr -= half_c
                if k == ke:
                    dr -= half_c
                s_sum[k] += dr
                s_cnt[k] += 1.0
                last_p = cp
        for k in range(max_k + 1):
            t_off = (bi + k) - start_i
            if 0 <= t_off < n_cal and s_cnt[k] > 0:
                wave_sum[t_off] += s_sum[k] / s_cnt[k]
                wave_cnt[t_off] += 1.0

    def _curve_stats(r_arr: np.ndarray) -> dict[str, Any]:
        eq = np.cumprod(1.0 + r_arr)
        peak = np.maximum.accumulate(eq)
        dd = (eq / peak - 1.0) * 100.0
        max_dd = float(dd.min())
        yrs = max(len(r_arr) / 243.0, 0.1)
        tot = float(eq[-1] - 1.0)
        ann = (eq[-1] ** (1.0 / yrs) - 1.0) * 100.0 if eq[-1] > 0 else -100.0
        sd = float(np.std(r_arr, ddof=1))
        sharpe = (float(np.mean(r_arr)) / sd * np.sqrt(243.0)) if sd > 1e-12 else 0.0
        calmar = ann / abs(max_dd) if abs(max_dd) > 1e-6 else None
        return {
            "tot_ret_pct": safe_float(tot * 100.0),
            "ann_ret_pct": safe_float(ann),
            "max_dd_pct": safe_float(max_dd),
            "sharpe": safe_float(sharpe),
            "calmar": safe_float(calmar),
        }

    active_r = np.where(wave_cnt > 0, wave_sum / np.maximum(wave_cnt, 1.0), 0.0)
    capped_r = wave_sum / np.maximum(wave_cnt, float(k_slots))
    active_ex = np.where(wave_cnt > 0, active_r - csi_day, 0.0)
    return {
        "pct_days_invested": safe_float(float(np.mean(wave_cnt > 0) * 100.0)),
        "avg_concurrent_waves": safe_float(float(np.mean(wave_cnt[wave_cnt > 0]))) if (wave_cnt > 0).any() else 0.0,
        "wave_avg_worst_dd_pct": safe_float(df["max_dd_cap"].mean()),
        "active_ew": _curve_stats(active_r),
        "active_ew_ex_csi300": _curve_stats(active_ex),
        "slot5_capped": _curve_stats(capped_r),
    }


def _eval_crisis_slice(sub: pd.DataFrame, cost_pct: float = COST_DEFAULT) -> dict[str, Any]:
    if len(sub) == 0:
        return {"n_obs": 0, "n_days": 0}
    bd = sub["bd"].to_numpy()
    actions = [
        "Cut_D2_Open", "Fixed_D2",
        "FailMid_MA5_2d", "FailMid_MA10_2d", "FailMid_Fixed_D10", "FailMid_Fixed_D15",
        "MA5_1d", "MA5_2d", "MA10_1d", "MA10_2d",
        "Fixed_D5", "Fixed_D10", "Fixed_D15",
    ]
    out: dict[str, Any] = {
        "n_obs": int(len(sub)),
        "n_days": int(sub["bd"].nunique()),
        "d1_oc_mean": safe_float(sub["d1_oc"].mean()),
        "d1_oc_med": safe_float(sub["d1_oc"].median()),
        "pct_reclaim_d1_mid_d2c": safe_float(sub["d1_mid_reclaim_d2c"].mean() * 100.0),
        "actions_total_net120": {},
        "actions_from_d2_open": {},
        "paired_from_d2_open_vs_cut": {},
        "paired_failmid_vs_hold": {},
    }
    for act in actions:
        if f"{act}_r" not in sub.columns:
            continue
        out["actions_total_net120"][act] = cluster_stats(
            sub[f"{act}_r"].to_numpy(), bd, cost_pct=cost_pct, csi_vals=sub[f"{act}_csi"].to_numpy(),
        )
        if f"{act}_inc" in sub.columns:
            st_inc = cluster_stats(
                sub[f"{act}_inc"].to_numpy(), bd, cost_pct=0.0, csi_vals=sub[f"{act}_csi_d2"].to_numpy(),
            )
            if f"{act}_hd" in sub.columns:
                st_inc["avg_hold_days"] = safe_float(sub[f"{act}_hd"].mean())
            out["actions_from_d2_open"][act] = st_inc
    # Paired tests on incremental return from D2 open (cost-neutral: entry is sunk, 1x sell either way)
    base_cut = sub["Cut_D2_Open_inc"].to_numpy()
    for act in ("FailMid_MA5_2d", "FailMid_MA10_2d", "MA5_1d", "MA5_2d", "MA10_2d", "Fixed_D5", "Fixed_D10", "Fixed_D15"):
        if f"{act}_inc" in sub.columns:
            out["paired_from_d2_open_vs_cut"][f"{act}_minus_CutD2O"] = paired_diff_stats(
                sub[f"{act}_inc"].to_numpy(), base_cut, bd,
            )
    for cont in ("MA5_2d", "MA10_2d", "Fixed_D10", "Fixed_D15"):
        out["paired_failmid_vs_hold"][f"FailMid_{cont}_minus_{cont}"] = paired_diff_stats(
            sub[f"FailMid_{cont}_inc"].to_numpy(), sub[f"{cont}_inc"].to_numpy(), bd,
        )
    # Also paired CSI300 excess incremental vs cutting at D2 open (holding vs going to CSI300/cash)
    out["paired_ex300_vs_cut_d2o"] = {}
    for act in ("FailMid_MA5_2d", "MA5_2d", "MA10_2d", "Fixed_D10", "Fixed_D15"):
        ex_act = sub[f"{act}_inc"].to_numpy() - sub[f"{act}_csi_d2"].to_numpy()
        ex_cut = sub["Cut_D2_Open_inc"].to_numpy() - sub["Cut_D2_Open_csi_d2"].to_numpy()
        out["paired_ex300_vs_cut_d2o"][f"{act}_ex_minus_Cut"] = paired_diff_stats(ex_act, ex_cut, bd)
    return out


def analyze_part1_d1_crisis(df_c1: pd.DataFrame, df_re: pd.DataFrame, pm: dict[str, Any]) -> dict[str, Any]:
    res: dict[str, Any] = {"thresholds_stock_level_c1": {}, "thresholds_track_level_c1": {}, "stratified_le_3pct": {}, "stratified_le_4pct": {}, "rare_earth": {}}
    # Reference controls on C1 stock-level
    res["controls_c1_stock"] = {
        "d1_gt_0": _eval_crisis_slice(df_c1[df_c1["d1_oc"] > 0.0]),
        "d1_neg2_to_0": _eval_crisis_slice(df_c1[(df_c1["d1_oc"] > -2.0) & (df_c1["d1_oc"] <= 0.0)]),
    }
    for thr in (-2.0, -3.0, -4.0, -5.0):
        k = f"le_{int(abs(thr))}pct"
        res["thresholds_stock_level_c1"][k] = _eval_crisis_slice(df_c1[df_c1["d1_oc"] <= thr])
        # Track-level wave average when the TRACK equal-weight D1 open->close <= thr
        sub_t = df_c1[df_c1["trk_d1_oc"] <= thr]
        if len(sub_t) > 0:
            res["thresholds_track_level_c1"][k] = _eval_crisis_slice(sub_t)
        else:
            res["thresholds_track_level_c1"][k] = {"n_obs": 0, "n_days": 0}

    # Detailed splits at <= -3% and <= -4% (plus <= -2% for Rare Earth & Robotics sample size)
    for thr, key in [(-3.0, "stratified_le_3pct"), (-4.0, "stratified_le_4pct")]:
        c_sub = df_c1[df_c1["d1_oc"] <= thr]
        r_sub = df_re[df_re["d1_oc"] <= thr]
        res[key] = {
            "S_tier": _eval_crisis_slice(c_sub[c_sub["tier"] == "S"]),
            "A_tier": _eval_crisis_slice(c_sub[c_sub["tier"] == "A"]),
            "B_tier": _eval_crisis_slice(c_sub[c_sub["tier"] == "B"]),
            "AB_tier": _eval_crisis_slice(c_sub[c_sub["tier_ab"] == "A/B"]),
            "LargeCap_ge100yi": _eval_crisis_slice(c_sub[c_sub["mcap_bin"] == "大盘(>=100亿)"]),
            "MidSmall_lt100yi": _eval_crisis_slice(c_sub[c_sub["mcap_bin"] == "中小盘(<100亿)"]),
            "Small_lt40yi": _eval_crisis_slice(c_sub[c_sub["mcap_bin3"] == "小盘(<40亿)"]),
            "Mid_40_100yi": _eval_crisis_slice(c_sub[c_sub["mcap_bin3"] == "中盘(40-100亿)"]),
            "Tech": _eval_crisis_slice(c_sub[c_sub["group"] == "科技"]),
            "Robotics": _eval_crisis_slice(c_sub[c_sub["l1_name"] == "人形机器人与具身智能"]),
            "HighEndMfg": _eval_crisis_slice(c_sub[c_sub["group"] == "高端制造"]),
            "Energy": _eval_crisis_slice(c_sub[c_sub["group"] == "能源"]),
            "NonFerrous_C1": _eval_crisis_slice(c_sub[c_sub["group"] == "有色"]),
            "RareEarth_RD083": _eval_crisis_slice(r_sub),
            "y2025": _eval_crisis_slice(c_sub[c_sub["yr"] == "2025"]),
            "y2026": _eval_crisis_slice(c_sub[c_sub["yr"] == "2026"]),
        }
    for thr in (-2.0, -3.0, -4.0, -5.0):
        res["rare_earth"][f"le_{int(abs(thr))}pct"] = _eval_crisis_slice(df_re[df_re["d1_oc"] <= thr])
    res["d2_1000_5m_midpoint_check"] = add_d2_5m_midpoint_check(df_c1, pm)
    return res


def _eval_track_vs_stock_slice(sub: pd.DataFrame, cost_pct: float = COST_DEFAULT) -> dict[str, Any]:
    if len(sub) == 0:
        return {"n_obs": 0, "n_days": 0}
    bd = sub["bd"].to_numpy()
    rules = [
        "MA5_1d", "Track_MA5_1d", "MA5_2d", "Track_MA5_2d", "Basket_MA5_2d",
        "Or_MA5_2d", "And_MA5_2d",
        "MA10_1d", "Track_MA10_1d", "MA10_2d", "Track_MA10_2d", "Basket_MA10_2d",
        "Or_MA10_2d", "And_MA10_2d",
    ]
    out: dict[str, Any] = {"n_obs": int(len(sub)), "n_days": int(sub["bd"].nunique()), "rules": {}, "paired_diffs": {}}
    for rk in rules:
        if f"{rk}_r" not in sub.columns:
            continue
        st = cluster_stats(sub[f"{rk}_r"].to_numpy(), bd, cost_pct=cost_pct, csi_vals=sub[f"{rk}_csi"].to_numpy())
        st["avg_hold_days"] = safe_float(sub[f"{rk}_hd"].mean())
        out["rules"][rk] = st
    pairs = [
        ("MA5_1d", "Track_MA5_1d"), ("MA5_2d", "Track_MA5_2d"),
        ("MA10_1d", "Track_MA10_1d"), ("MA10_2d", "Track_MA10_2d"),
        ("MA5_2d", "Basket_MA5_2d"), ("MA10_2d", "Basket_MA10_2d"),
        ("Or_MA5_2d", "MA5_2d"), ("And_MA5_2d", "MA5_2d"),
        ("Or_MA10_2d", "MA10_2d"), ("And_MA10_2d", "MA10_2d"),
        ("And_MA5_2d", "Track_MA5_2d"), ("And_MA10_2d", "Track_MA10_2d"),
    ]
    for a, b in pairs:
        if f"{a}_r" in sub.columns and f"{b}_r" in sub.columns:
            out["paired_diffs"][f"{a}_minus_{b}"] = paired_diff_stats(sub[f"{a}_r"].to_numpy(), sub[f"{b}_r"].to_numpy(), bd)
            # Also paired CSI300 excess difference (accounts for different holding periods!)
            ea = sub[f"{a}_r"].to_numpy() - sub[f"{a}_csi"].to_numpy()
            eb = sub[f"{b}_r"].to_numpy() - sub[f"{b}_csi"].to_numpy()
            out["paired_diffs"][f"{a}_minus_{b}_ex300"] = paired_diff_stats(ea, eb, bd)
    return out


def analyze_part2_track_vs_stock(df_c1: pd.DataFrame, df_re_15: pd.DataFrame, df_re_20: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {
        "c1_all": _eval_track_vs_stock_slice(df_c1),
        "c1_by_tier": {
            "S": _eval_track_vs_stock_slice(df_c1[df_c1["tier"] == "S"]),
            "A": _eval_track_vs_stock_slice(df_c1[df_c1["tier"] == "A"]),
            "B": _eval_track_vs_stock_slice(df_c1[df_c1["tier"] == "B"]),
            "AB": _eval_track_vs_stock_slice(df_c1[df_c1["tier_ab"] == "A/B"]),
        },
        "c1_by_mcap": {
            "LargeCap_ge100yi": _eval_track_vs_stock_slice(df_c1[df_c1["mcap_bin"] == "大盘(>=100亿)"]),
            "MidSmall_lt100yi": _eval_track_vs_stock_slice(df_c1[df_c1["mcap_bin"] == "中小盘(<100亿)"]),
        },
        "c1_by_group": {g: _eval_track_vs_stock_slice(df_c1[df_c1["group"] == g]) for g in GROUPS_ORDER},
        "c1_d1_loss_le_3pct": _eval_track_vs_stock_slice(df_c1[df_c1["d1_oc"] <= -3.0]),
        "rare_earth_cap15": _eval_track_vs_stock_slice(df_re_15),
        "rare_earth_cap20": _eval_track_vs_stock_slice(df_re_20),
    }
    return out


def _eval_tournament_slice(
    sub: pd.DataFrame,
    rules: list[str],
    cost_pct: float = COST_DEFAULT,
    bench_rule: str = "Fixed_D15",
) -> dict[str, Any]:
    if len(sub) == 0:
        return {"n_obs": 0, "n_days": 0}
    bd = sub["bd"].to_numpy()
    table: dict[str, Any] = {}
    for rk in rules:
        if f"{rk}_r" not in sub.columns:
            continue
        st = cluster_stats(sub[f"{rk}_r"].to_numpy(), bd, cost_pct=cost_pct, csi_vals=sub[f"{rk}_csi"].to_numpy())
        st["avg_hold_days"] = safe_float(sub[f"{rk}_hd"].mean())
        st["ret_per_day_net"] = safe_float(st["mean"] / st["avg_hold_days"]) if (st["mean"] is not None and st["avg_hold_days"]) else None
        table[rk] = st

    # Rank by net mean return (cost=cost_pct) AND check CSI300 excess
    ranked = sorted(
        [(rk, d["mean"], d.get("csi300_net_excess"), d.get("y2025", {}).get("mean"), d.get("y2026", {}).get("mean"))
         for rk, d in table.items() if d.get("mean") is not None],
        key=lambda x: x[1], reverse=True,
    )
    ranked_ex = sorted(
        [(rk, d["csi300_net_excess"]) for rk, d in table.items() if d.get("csi300_net_excess") is not None],
        key=lambda x: x[1], reverse=True,
    )
    best_rk = ranked[0][0] if ranked else None
    best_ex_rk = ranked_ex[0][0] if ranked_ex else None
    verdict: dict[str, Any] = {
        "best_by_net_mean": best_rk,
        "best_by_csi300_ex": best_ex_rk,
        "ranking_net_mean": [x[0] for x in ranked],
    }
    if best_rk and bench_rule in table and best_rk != bench_rule:
        pdiff = paired_diff_stats(sub[f"{best_rk}_r"].to_numpy(), sub[f"{bench_rule}_r"].to_numpy(), bd)
        verdict[f"best_vs_{bench_rule}"] = pdiff
        y25_b = table[best_rk].get("y2025", {}).get("mean")
        y26_b = table[best_rk].get("y2026", {}).get("mean")
        y25_r = table[bench_rule].get("y2025", {}).get("mean")
        y26_r = table[bench_rule].get("y2026", {}).get("mean")
        both_beat = (
            y25_b is not None and y25_r is not None and y25_b > y25_r
            and y26_b is not None and y26_r is not None and y26_b > y26_r
        )
        t_val = abs(pdiff.get("clustered_t") or 0.0)
        n_d = int(sub["bd"].nunique())
        if n_d < 12:
            status = "SMALL_SAMPLE_NOISE"
        elif t_val >= 2.0 and both_beat:
            status = "ROBUST_WINNER"
        elif t_val >= 2.0:
            status = "SIGNIFICANT_SINGLE_YEAR_SKEW"
        elif t_val >= 1.5 and both_beat:
            status = "BORDERLINE_CANDIDATE"
        else:
            status = "NOISE_NO_CLEAR_WINNER"
        verdict["beats_bench_both_years"] = both_beat
        verdict["statistical_verdict"] = status
    elif best_rk == bench_rule:
        verdict["statistical_verdict"] = "BENCHMARK_IS_BEST"
    return {
        "n_obs": int(len(sub)), "n_days": int(sub["bd"].nunique()),
        "avg_max_gain_cap": safe_float(sub["max_gain_cap"].mean()),
        "avg_max_dd_cap": safe_float(sub["max_dd_cap"].mean()),
        "rules": table, "verdict": verdict,
    }


def analyze_part3_tournament(
    df_c1: pd.DataFrame,
    df_re_15: pd.DataFrame,
    df_re_20: pd.DataFrame,
    pm: dict[str, Any],
    csi: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "c1_all_net120": _eval_tournament_slice(df_c1, MAIN_RULES, 1.20, "Fixed_D15"),
        "c1_all_friction_sensitivity": {
            "bps_0": _eval_tournament_slice(df_c1, MAIN_RULES, 0.0, "Fixed_D15")["rules"],
            "bps_30": _eval_tournament_slice(df_c1, MAIN_RULES, 0.30, "Fixed_D15")["rules"],
        },
        "c1_portfolio_curves_net120": {},
        "c1_exec_timing_sensitivity": {},
        "c1_by_tier": {},
        "c1_by_mcap": {},
        "c1_by_group": {},
        "c1_robotics": _eval_tournament_slice(df_c1[df_c1["l1_name"] == "人形机器人与具身智能"], MAIN_RULES, 1.20, "Fixed_D15"),
        "rare_earth_cap15_net120": _eval_tournament_slice(df_re_15, MAIN_RULES, 1.20, "Fixed_D15"),
        "rare_earth_cap20_net120": _eval_tournament_slice(df_re_20, MAIN_RULES + RE_EXTRA_RULES, 1.20, "Fixed_D20"),
    }
    for rk in MAIN_RULES:
        out["c1_portfolio_curves_net120"][rk] = compute_portfolio_metrics(df_c1, pm, rk, COST_DEFAULT, csi, k_slots=5)

    # Close vs Next-Open vs Intraday stop fill sensitivity
    bd = df_c1["bd"].to_numpy()
    for base in ("MA5_1d", "MA5_2d", "MA10_1d", "MA10_2d", "Trail_8", "HardStop_5"):
        st_c = cluster_stats(df_c1[f"{base}_r"].to_numpy(), bd, COST_DEFAULT, df_c1[f"{base}_csi"].to_numpy())
        st_n = cluster_stats(df_c1[f"{base}_no_r"].to_numpy(), bd, COST_DEFAULT, df_c1[f"{base}_no_csi"].to_numpy())
        pd_nc = paired_diff_stats(df_c1[f"{base}_no_r"].to_numpy(), df_c1[f"{base}_r"].to_numpy(), bd)
        out["c1_exec_timing_sensitivity"][base] = {
            "close_exec": st_c, "next_open_exec": st_n, "next_open_minus_close": pd_nc,
        }
    for rk_base in ("Trail_6", "Trail_8", "Trail_10", "HardStop_5", "HardStop_7"):
        st_c = cluster_stats(df_c1[f"{rk_base}_r"].to_numpy(), bd, COST_DEFAULT, df_c1[f"{rk_base}_csi"].to_numpy())
        st_i = cluster_stats(df_c1[f"{rk_base}_id_r"].to_numpy(), bd, COST_DEFAULT, df_c1[f"{rk_base}_id_csi"].to_numpy())
        out["c1_exec_timing_sensitivity"][f"{rk_base}_intraday"] = {
            "close_exec": st_c, "intraday_fill": st_i,
            "intraday_minus_close": paired_diff_stats(df_c1[f"{rk_base}_id_r"].to_numpy(), df_c1[f"{rk_base}_r"].to_numpy(), bd),
        }

    for t in ("S", "A", "B"):
        out["c1_by_tier"][t] = _eval_tournament_slice(df_c1[df_c1["tier"] == t], MAIN_RULES, COST_DEFAULT, "Fixed_D15")
    for mb in ("大盘(>=100亿)", "中盘(40-100亿)", "小盘(<40亿)"):
        out["c1_by_mcap"][mb] = _eval_tournament_slice(df_c1[df_c1["mcap_bin3"] == mb], MAIN_RULES, COST_DEFAULT, "Fixed_D15")
    for g in GROUPS_ORDER:
        out["c1_by_group"][g] = _eval_tournament_slice(df_c1[df_c1["group"] == g], MAIN_RULES, COST_DEFAULT, "Fixed_D15")
    # Same-horizon opportunity-cost test: exit early & park proceeds in CSI300 until D15
    d15_r = df_c1["Fixed_D15_r"].to_numpy()
    d15_csi = df_c1["Fixed_D15_csi"].to_numpy()
    same_h: dict[str, Any] = {}
    for rk in ("MA5_1d", "MA5_2d", "MA10_1d", "MA10_2d", "Track_MA5_2d", "Track_MA10_2d",
               "Fixed_D5", "Fixed_D10", "Trail_6", "Trail_8", "Trail_10", "HardStop_5", "HardStop_7"):
        rr = df_c1[f"{rk}_r"].to_numpy()
        rc = df_c1[f"{rk}_csi"].to_numpy()
        csi_rem = ((1.0 + d15_csi / 100.0) / (1.0 + rc / 100.0) - 1.0) * 100.0
        rr_park = ((1.0 + rr / 100.0) * (1.0 + csi_rem / 100.0) - 1.0) * 100.0
        same_h[f"{rk}_plus_csi_minus_D15"] = paired_diff_stats(rr_park, d15_r, bd)
    out["c1_same_horizon_park_csi300_vs_D15"] = same_h

    # Outlier robustness on Fixed_D15
    wm_d15 = df_c1.groupby(["bd", "seg", "group"])["Fixed_D15_r"].mean().sort_values(ascending=False) - COST_DEFAULT
    top5_bds = [x[0] for x in wm_d15.head(5).index]
    d15_net = df_c1["Fixed_D15_r"] - COST_DEFAULT
    d15_win5 = d15_net.clip(d15_net.quantile(0.05), d15_net.quantile(0.95))
    out["c1_d15_outlier_robustness"] = {
        "mean_net120": safe_float(d15_net.mean()),
        "median_net120": safe_float(d15_net.median()),
        "winsor_5_95_mean_net120": safe_float(d15_win5.mean()),
        "excl_top5_waves_mean_net120": safe_float(d15_net[~df_c1["bd"].isin(top5_bds)].mean()),
        "csi300_15d_mean": safe_float(df_c1["Fixed_D15_csi"].mean()),
        "top5_waves": {f"{k[0]}|{k[1]}": safe_float(v) for k, v in wm_d15.head(5).items()},
        "worst5_waves": {f"{k[0]}|{k[1]}": safe_float(v) for k, v in wm_d15.tail(5).items()},
    }

    # Tech vs Non-Tech 2025/2026 regime bifurcation (all waves & D1 <= -3%)
    regime: dict[str, Any] = {}
    for lbl, sub in [
        ("tech_all", df_c1[df_c1["group"] == "科技"]),
        ("nontech_all", df_c1[df_c1["group"] != "科技"]),
        ("tech_d1_le_3", df_c1[(df_c1["group"] == "科技") & (df_c1["d1_oc"] <= -3.0)]),
        ("nontech_d1_le_3", df_c1[(df_c1["group"] != "科技") & (df_c1["d1_oc"] <= -3.0)]),
    ]:
        sb = sub["bd"].to_numpy()
        regime[lbl] = {
            "MA5_1d": cluster_stats(sub["MA5_1d_r"], sb, COST_DEFAULT, sub["MA5_1d_csi"]),
            "Fixed_D15": cluster_stats(sub["Fixed_D15_r"], sb, COST_DEFAULT, sub["Fixed_D15_csi"]),
            "Fixed_D15_from_d2o": cluster_stats(sub["Fixed_D15_inc"], sb, 0.0, sub["Fixed_D15_csi_d2"]),
            "MA5_2d_from_d2o": cluster_stats(sub["MA5_2d_inc"], sb, 0.0, sub["MA5_2d_csi_d2"]),
            "FailMid_MA5_2d_from_d2o": cluster_stats(sub["FailMid_MA5_2d_inc"], sb, 0.0, sub["FailMid_MA5_2d_csi_d2"]),
        }
    t3 = df_c1[(df_c1["group"] == "科技") & (df_c1["d1_oc"] <= -3.0)]
    tw3 = t3.groupby("bd")["Fixed_D15_inc"].mean().sort_values(ascending=False)
    regime["tech_d1_le_3_excl_top3_waves_d15_inc"] = safe_float(t3[~t3["bd"].isin(tw3.head(3).index)]["Fixed_D15_inc"].mean())
    out["tech_vs_nontech_regime"] = regime

    # Rare Earth paired tests: MA5_1d vs Fixed_D15 & Fixed_D20
    br = df_re_20["bd"].to_numpy()
    out["rare_earth_paired_vs_fixed"] = {
        "MA5_1d_minus_Fixed_D15": paired_diff_stats(df_re_20["MA5_1d_r"].to_numpy(), df_re_20["Fixed_D15_r"].to_numpy(), br),
        "MA5_1d_minus_Fixed_D20": paired_diff_stats(df_re_20["MA5_1d_r"].to_numpy(), df_re_20["Fixed_D20_r"].to_numpy(), br),
    }

    # Also attach compact summary table of per-group winners
    out["group_winner_summary"] = {
        g: {
            "n_obs": out["c1_by_group"][g]["n_obs"],
            "n_days": out["c1_by_group"][g]["n_days"],
            "best_by_net_mean": out["c1_by_group"][g].get("verdict", {}).get("best_by_net_mean"),
            "best_by_csi300_ex": out["c1_by_group"][g].get("verdict", {}).get("best_by_csi300_ex"),
            "verdict": out["c1_by_group"][g].get("verdict", {}).get("statistical_verdict"),
        }
        for g in GROUPS_ORDER
    }
    return out


def main() -> None:
    t_start = time.time()
    data = load_all_data()
    pm = build_price_matrices(data["px"])
    df_c1, c1_audit = build_c1_waves(data, pm, cap=15)
    df_re_15, re15_audit = build_re_waves(data, pm, cap=15)
    df_re_20, re20_audit = build_re_waves(data, pm, cap=20)

    p1 = analyze_part1_d1_crisis(df_c1, df_re_15, pm)
    p2 = analyze_part2_track_vs_stock(df_c1, df_re_15, df_re_20)
    p3 = analyze_part3_tournament(df_c1, df_re_15, df_re_20, pm, data["csi"])

    assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported!"

    unmatched_l3 = sorted(
        set(data["c1_all"]["l3_name_1"].dropna()) - set(data["seg_to_codes"].keys())
    )
    report = {
        "track_id": "W5_Exit_and_Washout_Regime_Lab",
        "meta": {
            "as_of_px_max": pm["dts"][-1],
            "csi300_max": data["csi_max"],
            "cost_default_bps": 120,
            "large_mcap_threshold_yi_free_float": LARGE_MCAP_YI,
            "c1_all_ssot_buys": int(len(data["c1_all"])),
            "c1_unmatched_old_schema_l3_cnt": len(unmatched_l3),
            "c1_unmatched_old_schema_buys": int(len(data["c1_all"]) - len(data["c1_matched"])),
            "c1_audit": c1_audit,
            "re15_audit": re15_audit,
            "re20_audit": re20_audit,
            "c1_date_range": [str(df_c1["bd"].min()), str(df_c1["bd"].max())],
            "re_date_range": [str(df_re_20["bd"].min()), str(df_re_20["bd"].max())],
            "y2025_c1_waves": int(df_c1[df_c1["yr"] == "2025"]["bd"].nunique()),
            "y2026_c1_waves": int(df_c1[df_c1["yr"] == "2026"]["bd"].nunique()),
            "elapsed_sec": round(time.time() - t_start, 2),
        },
        "part1_d1_big_loss_crisis": p1,
        "part2_track_vs_stock_exit": p2,
        "part3_exit_tournament": p3,
    }
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact stdout summary (< 3KB)
    print(f"\n=== W5 DONE in {report['meta']['elapsed_sec']}s -> {REPORT_JSON.name} ===")
    print(f"C1 waves={c1_audit['c1_used_waves']} stocks={c1_audit['stock_waves_kept']} | RE waves={re20_audit['n_waves']} stocks={re20_audit['n_rows']}")
    print("RD083 parity mean_abs_diff:", {k: v["mean_abs_diff_pct"] for k, v in re20_audit["rd083_parity"].items()})
    print("\n--- P1: D1 <= -3% & <= -4% (inc from D2 open vs Cut D2O) ---")
    for k in ("le_2pct", "le_3pct", "le_4pct", "le_5pct"):
        s = p1["thresholds_stock_level_c1"][k]
        m5 = s["paired_from_d2_open_vs_cut"]["MA5_2d_minus_CutD2O"]
        m10 = s["paired_from_d2_open_vs_cut"]["MA10_2d_minus_CutD2O"]
        fm = s["paired_from_d2_open_vs_cut"]["FailMid_MA5_2d_minus_CutD2O"]
        f15 = s["paired_from_d2_open_vs_cut"]["Fixed_D15_minus_CutD2O"]
        print(f"  {k}: n={s['n_obs']}({s['n_days']}d) MA5_2d={m5['mean']:+.2f}%(t={m5['clustered_t']:+.2f}) "
              f"MA10_2d={m10['mean']:+.2f}%(t={m10['clustered_t']:+.2f}) "
              f"FailMid5={fm['mean']:+.2f}%(t={fm['clustered_t']:+.2f}) "
              f"D15={f15['mean']:+.2f}%(t={f15['clustered_t']:+.2f})")
    print("\n--- P2: Stock vs Track (C1 All & RE20) ---")
    for lbl, blk in [("C1", p2["c1_all"]), ("RE20", p2["rare_earth_cap20"])]:
        for pk in ("MA5_1d_minus_Track_MA5_1d", "MA5_2d_minus_Track_MA5_2d", "MA10_2d_minus_Track_MA10_2d", "And_MA5_2d_minus_MA5_2d", "And_MA10_2d_minus_MA10_2d"):
            d = blk["paired_diffs"][pk]
            print(f"  {lbl} {pk}: {d['mean']:+.2f}% (med={d['median']:+.2f}%, t={d['clustered_t']:+.2f}, win={d['a_beats_b_pct']:.1f}%)")
    print("\n--- P3: C1 All 12-Rule Net 120bps (Top/Bottom) ---")
    rlist = sorted(p3["c1_all_net120"]["rules"].items(), key=lambda kv: kv[1]["mean"], reverse=True)
    for rk, d in rlist:
        pf = p3["c1_portfolio_curves_net120"][rk]["active_ew"]
        print(f"  {rk:<12}: mean={d['mean']:+.2f}% med={d['median']:+.2f}% ex300={d['csi300_net_excess']:+.2f}% "
              f"t={d['clustered_t']:+.2f} hd={d['avg_hold_days']:.1f}d | DD={pf['max_dd_pct']:.1f}% Cal={pf['calmar']}")
    print("\nGroup winners:", json.dumps(p3["group_winner_summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
