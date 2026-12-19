#!/usr/bin/env python3
"""Daily US Fundamental Live Radar Refresher (4-Active + B4_6 & Sleeves).
Local-first deterministic pricing from all_daily.parquet + PIT SEC financials from
us_30y_master_pit_clean.parquet + throttled yfinance .info verification on final hits.
Zero modifications to pick's locked strategy parameters; 100% isolated from A-share.
"""
from __future__ import annotations

import argparse, json, os, re, socket, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import duckdb, numpy as np, pandas as pd


def _ensure_local_proxy() -> None:
    """Auto-detect local 127.0.0.1:1082 proxy under launchd where shell proxy env vars are absent."""
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        return
    try:
        with socket.create_connection(("127.0.0.1", 1082), timeout=0.5):
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                os.environ[k] = "http://127.0.0.1:1082"
            os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
    except OSError:
        pass


_ensure_local_proxy()

import yfinance as yf

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
ALL_DAILY = ROOT / "sim-portfolio/data/us_price_db/all_daily.parquet"
SPY_PATH = ROOT / "sim-portfolio/data/us_price_db/benchmarks/SPY.parquet"
PIT_PANEL = ROOT / "output/us_deep_sector_growth_30y_20261126/data/us_30y_master_pit_clean.parquet"
INC_XBRL = ROOT / "sim-portfolio/data/us_fundamentals_30y_permanent/xbrl_incremental_post_20261109.parquet"
OUT_4ACT_DIR = ROOT / "output/us_strategy_meta_audit_30y_20261123"
OUT_B46_DIR = ROOT / "output/us_deep_sector_growth_30y_20261126/wave3_redteam"
_YF_RESET_LOCK = threading.Lock()
_YF_RESET_GEN = 0

_ASHARE_RE = re.compile(r"^(\d{6}(\.(SS|SZ|BJ))?|(sh|sz)\d{6})$", re.IGNORECASE)
PERM_BLACKLIST = {
    "GLW", "IBKR", "SMR", "OKLO", "CCJ", "CRWV", "IREN", "NBIS", "MU", "SNDK", "WDC",
    "STX", "CLS", "TSM", "ASML", "BABA", "PDD", "JD", "BIDU", "NIO", "XPEV", "LI",
    "TME", "NTES", "MUFG", "PBR", "EQNR", "UMC", "EC", "SONY", "SAP", "NVO", "AZN",
    "NVS", "SHEL", "BP", "RIO", "BHP", "SNY", "GSK", "SHOP", "SE", "MELI", "NU",
    "GRAB", "CPNG", "SPOT", "ARM", "TEAM",
}
BAD_COUNTRIES = {
    "China", "Hong Kong", "Taiwan", "Canada", "United Kingdom", "Germany", "France",
    "Japan", "Brazil", "Norway", "Colombia", "Israel", "Singapore", "Switzerland",
    "Netherlands", "Denmark", "Australia",
}


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".csv.tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _is_yf_401(exc: Exception) -> bool:
    code = getattr(getattr(exc, "response", None), "status_code", None)
    msg = str(exc)
    return code == 401 or "401" in msg or "Unauthorized" in msg or "Invalid Crumb" in msg


def _reset_yf_session(seen_gen: int) -> int:
    global _YF_RESET_GEN
    with _YF_RESET_LOCK:
        if _YF_RESET_GEN != seen_gen:
            return _YF_RESET_GEN
        try:
            import yfinance.cache as yc
            cc = yc.get_cookie_cache()
            for k in ("curlCffi", "basic", "csrf"):
                cc.store(k, None)
        except Exception:
            pass
        try:
            import yfinance.data as yd
            from yfinance.config import YfConfig as _Yc
            d = yd.YfData()
            with d._cookie_lock:
                d._crumb = None
                d._cookie = None
                d._cookie_strategy = "basic"
                d._session = yd.new_session()
                if _Yc.network.proxy is not None:
                    d._session.proxies = _Yc.network.proxy
        except Exception:
            pass
        _YF_RESET_GEN += 1
        return _YF_RESET_GEN


def _latest_spy_date() -> str:
    con = duckdb.connect()
    try:
        row = con.execute("SELECT MAX(date) FROM read_parquet(?)", [str(SPY_PATH)]).fetchone()
    finally:
        con.close()
    if row is None or row[0] is None:
        raise RuntimeError(f"Empty SPY parquet: {SPY_PATH}")
    return str(pd.Timestamp(row[0]).tz_localize(None).date())


def _yf_verify_info(tk: str) -> tuple[str, dict]:
    if _ASHARE_RE.match(tk):
        raise ValueError(f"D12 VIOLATION: {tk}")
    time.sleep(0.12)
    last_err = ""
    for attempt in range(2):
        gen = _YF_RESET_GEN
        try:
            inf = yf.Ticker(tk).info or {}
            mc = inf.get("marketCap")
            mcap_b = round(float(mc) / 1e9, 2) if mc and np.isfinite(mc) else np.nan
            return tk, {
                "yf_country": str(inf.get("country") or "").strip(),
                "yf_mcap_b": mcap_b,
                "yf_pe": round(float(inf["trailingPE"]), 1) if inf.get("trailingPE") and np.isfinite(inf["trailingPE"]) else np.nan,
                "yf_ps": round(float(inf["priceToSalesTrailing12Months"]), 2) if inf.get("priceToSalesTrailing12Months") and np.isfinite(inf["priceToSalesTrailing12Months"]) else np.nan,
                "yf_name": str(inf.get("shortName") or ""),
                "yf_error": "",
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt == 0 and _is_yf_401(exc):
                _reset_yf_session(gen)
                time.sleep(0.4)
                continue
            break
    return tk, {"yf_country": "", "yf_mcap_b": np.nan, "yf_pe": np.nan, "yf_ps": np.nan, "yf_name": "", "yf_error": last_err}


def _lag_idx(end_days: np.ndarray, i_start: int, cur_idx: int, lo_d: int, hi_d: int, tgt: float) -> int:
    """Return index p in [i_start, cur_idx) closest to cur_d - tgt within [lo_d, hi_d]."""
    cd, bp, bd = end_days[cur_idx], -1, 1e9
    for p in range(cur_idx - 1, i_start - 1, -1):
        dd = cd - end_days[p]
        if dd > hi_d:
            break
        if dd >= lo_d and abs(dd - tgt) < bd:
            bd, bp = abs(dd - tgt), p
    return bp


def _prepare_inc_pit_rows(inc_raw: pd.DataFrame, pit_last: pd.DataFrame, px_df: pd.DataFrame) -> pd.DataFrame:
    """Map metadata, entry prices, mcap, and base quarterly/TTM ratios onto incremental XBRL rows."""
    inc = inc_raw[~inc_raw["ticker"].isin(PERM_BLACKLIST)].copy()
    inc["sub16"] = inc["ticker"].map(pit_last["sub16"])
    inc = inc[inc["sub16"].notna()].copy()
    if len(inc) == 0:
        return inc
    inc["end_dt"] = pd.to_datetime(inc["end_dt"]).dt.tz_localize(None)
    inc["filed_dt"] = pd.to_datetime(inc["filed_dt"]).dt.tz_localize(None)
    inc["entry_dt"] = inc["filed_dt"] + pd.offsets.BDay(1)
    inc["is_blacklisted"] = False
    inc["shares_split_adj_2026"] = inc["shares"].to_numpy(float)

    px_map = {tk: (g["date"].to_numpy("datetime64[D]"), g["close"].to_numpy(float)) for tk, g in px_df.groupby("ticker")}

    def _px_at(tk: str, dt: pd.Timestamp) -> float:
        tup = px_map.get(tk)
        if not tup:
            return np.nan
        idx = int(np.searchsorted(tup[0], np.datetime64(dt, "D"), side="right")) - 1
        return float(tup[1][idx]) if idx >= 0 else np.nan

    inc["ad_close"] = [_px_at(str(t), d) for t, d in zip(inc["ticker"], inc["entry_dt"])]
    px_e = inc["ad_close"].to_numpy(float)
    sh = inc["shares_split_adj_2026"].to_numpy(float)
    ref_mc = inc["ticker"].map(pit_last["mcap_usd_b_clean"]).to_numpy(float)
    ref_px = inc["ticker"].map(pit_last["ad_close"]).to_numpy(float)
    use_scale = np.isfinite(ref_mc) & np.isfinite(px_e) & np.isfinite(ref_px) & (ref_px > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mc_scaled = np.where(use_scale, ref_mc * (px_e / ref_px), np.nan)
        mc_sh = np.where(np.isfinite(sh) & np.isfinite(px_e), sh * px_e / 1e9, np.nan)
    mc_b = np.where(use_scale, mc_scaled, mc_sh)
    inc["mcap_usd_b_clean"] = np.where(np.isfinite(mc_b) & (mc_b < 6000.0), mc_b, np.nan)

    rv, gp, op, fcf, ni = [inc[c].to_numpy(float) for c in ("rev_ttm", "gp_ttm", "opinc_ttm", "fcf_ttm", "ni_ttm")]
    with np.errstate(divide="ignore", invalid="ignore"):
        inc["gm_ttm"] = np.where((rv > 0) & (-0.5 <= gp / rv) & (gp / rv <= 1.0), gp / rv, np.nan)
        inc["opm_ttm"] = np.where((rv > 0) & (-5.0 <= op / rv) & (op / rv <= 1.0), op / rv, np.nan)
        inc["gm_use"] = inc["gm_ttm"].fillna(inc["gm_q"])
        inc["opm_use"] = inc["opm_ttm"].fillna(inc["opm_q"])
        inc["fcf_margin_clean"] = np.where((rv > 0) & np.isfinite(fcf), np.clip(fcf / rv, -5.0, 1.0), np.nan)
    inc["is_neg_ni_ttm"] = np.where(np.isfinite(ni), ni <= 0.0, False)
    return inc


def _overlay_incremental_xbrl(pit: pd.DataFrame, px_df: pd.DataFrame) -> pd.DataFrame:
    """Overlay xbrl_incremental_post_20261109.parquet onto PIT_PANEL and recompute causal YoY/5Y features."""
    if not INC_XBRL.exists():
        return pit
    inc_cols = [
        "ticker", "name", "sector", "industry", "end_dt", "filed_dt", "shares",
        "rev", "gp", "opinc", "ni", "deferred_rev", "rev_ttm", "gp_ttm",
        "opinc_ttm", "ni_ttm", "fcf_ttm", "cash", "total_debt", "roic_ttm", "gm_q", "opm_q",
    ]
    inc_raw = pd.read_parquet(INC_XBRL, columns=inc_cols)
    if len(inc_raw) == 0:
        return pit
    pit_last = pit.sort_values(["ticker", "end_dt", "filed_dt"]).drop_duplicates("ticker", keep="last").set_index("ticker")
    inc = _prepare_inc_pit_rows(inc_raw, pit_last, px_df)
    if len(inc) == 0:
        return pit

    inc_tks = set(inc["ticker"].astype(str))
    inc["_is_inc"] = True
    base_sub = pit[pit["ticker"].isin(inc_tks)].copy()
    base_sub["_is_inc"] = False
    with np.errstate(divide="ignore", invalid="ignore"):
        base_sub["gm_q"] = np.where(base_sub["rev"] > 0, base_sub["gp"] / base_sub["rev"], np.nan)
        base_sub["opm_q"] = np.where(base_sub["rev"] > 0, base_sub["opinc"] / base_sub["rev"], np.nan)
    keep_cols = list(pit.columns) + ["gm_q", "opm_q", "_is_inc"]
    comb = pd.concat([base_sub[keep_cols], inc.reindex(columns=keep_cols)], ignore_index=True)
    comb["end_dt"] = pd.to_datetime(comb["end_dt"]).dt.tz_localize(None)
    comb["filed_dt"] = pd.to_datetime(comb["filed_dt"]).dt.tz_localize(None)
    comb = comb.sort_values(["ticker", "end_dt", "filed_dt", "_is_inc"]).drop_duplicates(["ticker", "end_dt", "filed_dt"], keep="last").reset_index(drop=True)

    ed = comb["end_dt"].to_numpy("datetime64[D]").astype(np.int64)
    tks, inc_m = comb["ticker"].to_numpy(), comb["_is_inc"].to_numpy(bool)
    cv = {c: comb[c].to_numpy(float) for c in ("rev", "rev_ttm", "deferred_rev", "gm_q", "opm_q", "gm_use", "opm_use", "gm_ttm", "opm_ttm", "shares_split_adj_2026", "mcap_usd_b_clean", "ad_close")}
    i, n_c = 0, len(comb)
    while i < n_c:
        j = i + 1
        while j < n_c and tks[j] == tks[i]:
            j += 1
        sh_cl, prior_sh = np.full(j - i, np.nan), []
        for k in range(i, j):
            sv, mc_b, ad_k = cv["shares_split_adj_2026"][k], cv["mcap_usd_b_clean"][k], cv["ad_close"][k]
            if np.isfinite(sv) and sv > 0:
                imp = (mc_b * 1e9 / ad_k) if (np.isfinite(mc_b) and mc_b > 0 and np.isfinite(ad_k) and ad_k > 0) else np.nan
                ok = not ((np.isfinite(imp) and (sv / imp > 4.0 or sv / imp < 0.25)) or (prior_sh and (sv / np.median(prior_sh[-8:]) > 5.0 or sv / np.median(prior_sh[-8:]) < 0.20)))
                if ok:
                    sh_cl[k - i] = sv
                    prior_sh.append(sv)
        s5 = i
        for k in range(i, j):
            cd = ed[k]
            while s5 < k and ed[s5] < cd - 1860:
                s5 += 1
            if not inc_m[k]:
                continue
            p1 = _lag_idx(ed, i, k, 300, 430, 365.25)
            if p1 >= 0:
                if np.isfinite(cv["rev_ttm"][k]) and cv["rev_ttm"][p1] > 1e5:
                    comb.at[k, "rev_yoy_ttm"] = float(np.clip(cv["rev_ttm"][k] / cv["rev_ttm"][p1] - 1.0, -0.95, 10.0))
                if np.isfinite(cv["rev"][k]) and cv["rev"][p1] > 1e5:
                    comb.at[k, "rev_q_yoy"] = float(np.clip(cv["rev"][k] / cv["rev"][p1] - 1.0, -0.95, 10.0))
                if pd.notna(comb.at[k, "rev_q_yoy"]) and pd.notna(comb.at[k, "rev_yoy_ttm"]):
                    comb.at[k, "rev_q_vs_ttm_accel"] = float(comb.at[k, "rev_q_yoy"] - comb.at[k, "rev_yoy_ttm"])
                if np.isfinite(cv["opm_ttm"][k]) and np.isfinite(cv["opm_ttm"][p1]):
                    comb.at[k, "opm_yoy_chg_ttm"] = float(np.clip(cv["opm_ttm"][k] - cv["opm_ttm"][p1], -2.0, 2.0))
                if np.isfinite(cv["opm_q"][k]) and np.isfinite(cv["opm_q"][p1]):
                    comb.at[k, "opm_yoy_chg_q"] = float(np.clip(cv["opm_q"][k] - cv["opm_q"][p1], -2.0, 2.0))
                if np.isfinite(cv["gm_q"][k]) and np.isfinite(cv["gm_q"][p1]):
                    comb.at[k, "gm_yoy_chg_q"] = float(np.clip(cv["gm_q"][k] - cv["gm_q"][p1], -1.0, 1.0))
                if np.isfinite(cv["deferred_rev"][k]) and cv["deferred_rev"][p1] > 1e5:
                    comb.at[k, "deferred_rev_yoy"] = float(np.clip(cv["deferred_rev"][k] / cv["deferred_rev"][p1] - 1.0, -0.95, 10.0))
                if np.isfinite(sh_cl[k - i]) and np.isfinite(sh_cl[p1 - i]) and sh_cl[p1 - i] > 0:
                    comb.at[k, "dilution_yoy_clean"] = float(np.clip(sh_cl[k - i] / sh_cl[p1 - i] - 1.0, -0.5, 1.0))
            d5 = ed[s5:k + 1]
            g5 = cv["gm_use"][s5:k + 1]; mg5 = np.isfinite(g5)
            if mg5.sum() >= 3 and (cd - d5[mg5][0]) >= 500:
                comb.at[k, "gm_5y_std_causal"] = float(np.std(g5[mg5], ddof=1))
            o5 = cv["opm_use"][s5:k + 1]; mo5 = np.isfinite(o5)
            if np.isfinite(cv["opm_use"][k]) and mo5.sum() >= 4 and (cd - d5[mo5][0]) >= 680:
                comb.at[k, "opm_5y_pct_causal"] = float(np.mean(o5[mo5] <= cv["opm_use"][k]))
        i = j

    pit_keep = pit[~pit["ticker"].isin(inc_tks)].copy()
    return pd.concat([pit_keep, comb[list(pit.columns)]], ignore_index=True)


def run_refresh(target_date: str | None = None, verify_yf: bool = True) -> dict:
    t0 = time.time()
    as_of = target_date or _latest_spy_date()
    as_of_ts = pd.Timestamp(as_of)
    ymd = as_of.replace("-", "")

    # 1. Compute live prices & 1Y/2Y drawdowns from all_daily.parquet via DuckDB predicate pushdown (zero HTTP)
    cut_2y = as_of_ts - pd.Timedelta(days=740)
    cut_1y = as_of_ts - pd.Timedelta(days=370)
    con = duckdb.connect()
    try:
        con.execute("PRAGMA threads=4")
        px_snap = con.execute(
            """
            SELECT ticker,
                   arg_max(date, date) AS px_dt,
                   arg_max(close, date) AS px,
                   MAX(close) AS hi_2y,
                   MAX(CASE WHEN date >= CAST(? AS TIMESTAMP) THEN close END) AS hi_1y
            FROM read_parquet(?)
            WHERE date >= CAST(? AS TIMESTAMP)
              AND date <= CAST(? AS TIMESTAMP)
              AND close IS NOT NULL AND NOT isnan(close)
            GROUP BY ticker
            """,
            [cut_1y.to_pydatetime(), str(ALL_DAILY), cut_2y.to_pydatetime(), as_of_ts.to_pydatetime()],
        ).fetchdf()
        inc_tks_filter: list[str] = []
        if INC_XBRL.exists():
            inc_tks_filter = [
                r[0] for r in con.execute(
                    "SELECT DISTINCT CAST(ticker AS VARCHAR) FROM read_parquet(?) WHERE ticker IS NOT NULL",
                    [str(INC_XBRL)],
                ).fetchall()
            ]
        if inc_tks_filter:
            px_df = con.execute(
                """
                SELECT date, ticker, close
                FROM read_parquet(?)
                WHERE date >= CAST(? AS TIMESTAMP)
                  AND date <= CAST(? AS TIMESTAMP)
                  AND close IS NOT NULL AND NOT isnan(close)
                  AND ticker IN (SELECT UNNEST(?))
                ORDER BY ticker, date
                """,
                [str(ALL_DAILY), cut_2y.to_pydatetime(), as_of_ts.to_pydatetime(), inc_tks_filter],
            ).fetchdf()
        else:
            px_df = pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "ticker": pd.Series(dtype="object"), "close": pd.Series(dtype="float64")})
    finally:
        con.close()
    px_snap["px_dt"] = pd.to_datetime(px_snap["px_dt"]).dt.strftime("%Y-%m-%d")
    px_snap["dd_1y_pct"] = ((px_snap["px"] / px_snap["hi_1y"] - 1.0) * 100.0).round(1)
    px_snap["dd_2y_pct"] = ((px_snap["px"] / px_snap["hi_2y"] - 1.0) * 100.0).round(1)
    px_df["date"] = pd.to_datetime(px_df["date"])

    # 2. Load latest PIT fundamentals per active ticker from us_30y_master_pit_clean.parquet + incremental XBRL overlay
    cols = [
        "ticker", "name", "sub16", "sector", "industry", "end_dt", "filed_dt", "entry_dt", "is_blacklisted",
        "ad_close", "mcap_usd_b_clean", "shares_split_adj_2026", "rev", "gp", "opinc", "ni", "deferred_rev",
        "rev_ttm", "gp_ttm", "opinc_ttm", "ni_ttm", "fcf_ttm", "cash", "total_debt", "gm_ttm", "opm_ttm",
        "gm_use", "opm_use", "fcf_margin_clean", "rev_yoy_ttm", "rev_q_yoy", "rev_q_vs_ttm_accel",
        "opm_yoy_chg_ttm", "opm_yoy_chg_q", "gm_yoy_chg_q", "deferred_rev_yoy", "opm_5y_pct_causal",
        "roic_ttm", "dilution_yoy_clean", "gm_5y_std_causal", "is_neg_ni_ttm",
    ]
    pit = pd.read_parquet(PIT_PANEL, columns=cols)
    pit["entry_dt"] = pd.to_datetime(pit["entry_dt"]).dt.tz_localize(None)
    pit["end_dt"] = pd.to_datetime(pit["end_dt"]).dt.tz_localize(None)
    pit["filed_dt"] = pd.to_datetime(pit["filed_dt"]).dt.tz_localize(None)
    pit = pit[(~pit["is_blacklisted"]) & (~pit["ticker"].isin(PERM_BLACKLIST)) & pit["sub16"].notna()].copy()
    pit = _overlay_incremental_xbrl(pit, px_df).sort_values(["ticker", "end_dt", "filed_dt"])
    latest = pit.groupby("ticker", sort=False).last().reset_index()
    latest = latest[latest["entry_dt"] >= pd.Timestamp("2025-07-01")].copy()

    df = latest.merge(px_snap, on="ticker", how="inner")
    # Price-updated market cap, PE, PS, EV/Sales anchored on exact as_of close
    scale = np.where((df["ad_close"] > 0) & df["ad_close"].notna(), df["px"] / df["ad_close"], np.nan)
    mc_scaled = df["mcap_usd_b_clean"] * scale
    mc_sh = (df["shares_split_adj_2026"] * df["px"]) / 1e9
    df["mcap_b"] = mc_scaled.combine_first(mc_sh).round(1)
    df = df[df["mcap_b"] >= 23.0].copy()

    df["pe"] = np.where((df["ni_ttm"] > 0) & (~df["is_neg_ni_ttm"].fillna(False)), (df["mcap_b"] * 1e9 / df["ni_ttm"]).round(1), np.nan)
    df["ps"] = np.where(df["rev_ttm"] > 0, (df["mcap_b"] * 1e9 / df["rev_ttm"]).round(2), np.nan)
    ev_usd = df["mcap_b"] * 1e9 + df["total_debt"].fillna(0.0) - df["cash"].fillna(0.0)
    df["ev_sales"] = np.where((ev_usd > 0) & (df["rev_ttm"] > 0), (ev_usd / df["rev_ttm"]).round(2), np.nan)
    df["gm_pct"] = (df["gm_use"] * 100.0).round(1)
    df["opm_pct"] = (df["opm_use"] * 100.0).round(1)
    df["fcf_margin_pct"] = (df["fcf_margin_clean"] * 100.0).round(1)
    df["rev_g3"] = (df["rev_yoy_ttm"].combine_first(df["rev_q_yoy"]) * 100.0).round(1)
    df["peg_g3_rev"] = np.where((df["pe"] > 0) & (df["rev_g3"] > 1.0), (df["pe"] / df["rev_g3"]).round(2), np.nan)
    df["rule45"] = (df["rev_g3"] + df["opm_pct"]).round(1)
    df["pit_roic"] = (df["roic_ttm"] * 100.0).round(1)
    df["pit_dil"] = (df["dilution_yoy_clean"] * 100.0).round(2)
    df["pit_gm_std"] = (df["gm_5y_std_causal"] * 100.0).round(2)

    # Exact locked 4-Active + 06_3 defensive rules (ZERO parameter modifications)
    df["hit_06_1"] = (df["sub16"] == "01_半导体与设备") & (df["pe"] > 0) & (df["ps"] >= 8.0) & (df["gm_pct"].between(40.0, 65.0))
    df["hit_06_2"] = (df["sub16"] == "09_电网电气暖通与机电") & (df["pe"] > 0) & (df["ps"] < 3.0) & (df["opm_pct"] < 15.0)
    df["hit_06_3"] = (df["sub16"] == "15_支付交易所与金融数据") & (df["pe"] > 0) & (df["ps"].between(3.0, 8.0)) & (df["opm_pct"] >= 30.0)
    df["hit_S05a"] = (df["rule45"] >= 45.0) & (df["pit_dil"] < 0) & (df["pit_gm_std"] < 6.5) & (df["pe"] > 0) & (df["pe"] <= 50.0)
    df["hit_F01"] = (df["pe"].between(15.0, 45.0)) & (df["peg_g3_rev"] <= 1.2) & (df["pit_roic"] >= 15.0) & (df["opm_pct"] > 0) & (~df["ticker"].isin(["GEV", "STX"]))
    df["n_core"] = df[["hit_06_1", "hit_06_2", "hit_S05a", "hit_F01"]].sum(axis=1)
    df["n_all5"] = df[["hit_06_1", "hit_06_2", "hit_S05a", "hit_F01", "hit_06_3"]].sum(axis=1)

    # Exact locked B4_6 + Approved New Fundamental Strategies
    trough_ok = (df["opm_5y_pct_causal"] <= 0.50) | (df["dd_2y_pct"] <= -15.0)
    m_up_ok = (df["opm_yoy_chg_q"] > 0) | (df["gm_yoy_chg_q"] > 0)
    opm_chg = df["opm_yoy_chg_ttm"].combine_first(df["opm_yoy_chg_q"])
    df["hit_B4_6"] = df["sub16"].isin({"01_半导体与设备", "02_硬件通信与算力基建", "09_电网电气暖通与机电", "10_工业机械运输与分销"}) & trough_ok & (df["rev_q_vs_ttm_accel"] >= 0.04) & m_up_ok & (df["fcf_margin_clean"] > 0)
    df["hit_B1_5"] = (df["sub16"] == "01_半导体与设备") & ((df["pe"] > 25.0) | df["is_neg_ni_ttm"].fillna(False)) & ((df["rev_q_vs_ttm_accel"] >= 0.02) | (df["opm_yoy_chg_q"] > 0) | (df["dd_2y_pct"] <= -15.0))
    df["hit_B4_5"] = df["sub16"].isin({"01_半导体与设备", "02_硬件通信与算力基建"}) & trough_ok & (df["rev_q_vs_ttm_accel"] >= 0.03) & m_up_ok
    df["hit_A2_4"] = df["sub16"].isin({"03_企业软件与网安", "04_互联网平台与数字媒体"}) & ((df["deferred_rev_yoy"] >= 0.15) | (df["rev_q_yoy"] >= 0.20)) & (opm_chg >= 0.02) & (df["ev_sales"] <= 12.0)
    df["n_new_hits"] = df[["hit_B4_6", "hit_B1_5", "hit_B4_5", "hit_A2_4"]].sum(axis=1)

    # Throttled yfinance live mcap & country verification strictly on candidate hits (~60 stocks)
    hit_tkrs = sorted(df.loc[(df["n_all5"] >= 1) | (df["n_new_hits"] >= 1), "ticker"].unique())
    yf_ver = {}
    if verify_yf and hit_tkrs:
        with ThreadPoolExecutor(max_workers=2) as ex:
            yf_ver = dict(ex.map(_yf_verify_info, hit_tkrs))
    df["country"] = df["ticker"].map(lambda x: yf_ver.get(x, {}).get("yf_country", ""))
    df["yf_mcap_b"] = df["ticker"].map(lambda x: yf_ver.get(x, {}).get("yf_mcap_b", np.nan))
    df["mcap_b"] = df["yf_mcap_b"].combine_first(df["mcap_b"]).round(1)
    df["country_unknown_flag"] = False
    unknown_country_tickers = []
    if verify_yf:
        unk_mask = df["country"].astype(str).str.strip() == ""
        df.loc[unk_mask, "country"] = "UNKNOWN"
        df["country_unknown_flag"] = unk_mask
        hit_mask = (df["n_all5"] >= 1) | (df["n_new_hits"] >= 1)
        unknown_country_tickers = sorted(df.loc[unk_mask & hit_mask & (df["mcap_b"] >= 25.0), "ticker"].unique().tolist())
        if unknown_country_tickers:
            print(f"[WARN] Unknown Yahoo country (flagged, never silent): {unknown_country_tickers}", file=sys.stderr, flush=True)
    df = df[(df["mcap_b"] >= 25.0) & (~df["country"].isin(BAD_COUNTRIES)) & (~df["ticker"].isin(PERM_BLACKLIST))].copy()

    lbl4 = [("hit_06_1", "06_1半导体"), ("hit_06_2", "06_2电网机电"), ("hit_S05a", "S05a 45法则"), ("hit_F01", "F01低PEG"), ("hit_06_3", "06_3支付防守")]
    arr4 = [df[k].to_numpy(bool) for k, _ in lbl4]
    df["strategies"] = ["+".join(v for (_, v), f in zip(lbl4, flags) if f) for flags in zip(*arr4)]
    lbln = [("hit_B4_6", "B4_6(IRON_PASS)"), ("hit_B1_5", "B1_5(SLEEVE)"), ("hit_B4_5", "B4_5(SLEEVE)"), ("hit_A2_4", "A2_4(SLEEVE)")]
    arrn = [df[k].to_numpy(bool) for k, _ in lbln]
    df["new_strategies_hit"] = ["+".join(v for (_, v), f in zip(lbln, flags) if f) for flags in zip(*arrn)]

    df_4act = df[df["n_all5"] >= 1].sort_values(["n_core", "n_all5", "mcap_b"], ascending=[False, False, False]).reset_index(drop=True)
    f4_set = set(df_4act["ticker"])
    df_new = df[df["n_new_hits"] >= 1].copy()
    df_new["in_existing_4active"] = df_new["ticker"].isin(f4_set)
    df_new["is_brand_new_pick"] = ~df_new["in_existing_4active"]
    df_new = df_new.sort_values(["hit_B4_6", "n_new_hits", "mcap_b"], ascending=[False, False, False]).reset_index(drop=True)

    p4, p4l = OUT_4ACT_DIR / f"live_4active_verified_{ymd}.csv", OUT_4ACT_DIR / "live_4active_verified_latest.csv"
    pb, pbl = OUT_B46_DIR / f"live_new_strategies_{ymd}.csv", OUT_B46_DIR / "live_new_strategies_latest.csv"
    _atomic_csv(df_4act, p4); _atomic_csv(df_4act, p4l)
    _atomic_csv(df_new, pb); _atomic_csv(df_new, pbl)

    yf_ok = int(df.loc[df["ticker"].isin(hit_tkrs), "yf_mcap_b"].notna().sum())
    return {
        "as_of_date": as_of, "elapsed_s": round(time.time() - t0, 1),
        "pit_max_filed_dt": str(latest["filed_dt"].max().date()) if len(latest) else None,
        "yf_mcap_verified": f"{yf_ok}/{len(hit_tkrs)}",
        "unknown_country_count": len(unknown_country_tickers),
        "unknown_country_tickers": unknown_country_tickers,
        "4active": {"path": str(p4), "latest_path": str(p4l), "n_hits": int(len(df_4act)), "n_core_ge2": int((df_4act["n_core"] >= 2).sum()), "max_px_dt": str(df_4act["px_dt"].max()) if len(df_4act) else None},
        "b4_6_new": {"path": str(pb), "latest_path": str(pbl), "n_hits": int(len(df_new)), "n_b4_6": int(df_new["hit_B4_6"].sum()), "max_px_dt": str(df_new["px_dt"].max()) if len(df_new) else None},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--no-yf", action="store_true")
    a = ap.parse_args()
    print(json.dumps(run_refresh(a.date, verify_yf=not a.no_yf), ensure_ascii=False, indent=2))
