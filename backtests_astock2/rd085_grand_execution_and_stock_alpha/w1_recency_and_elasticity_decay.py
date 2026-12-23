#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD085 Track W1: Strict-PIT Recency & Elasticity Decay Backtest."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
BT2 = ROOT / "sim-portfolio/backtests_astock2"
SSOT_PQ = BT2 / "l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
RD82_PQ = BT2 / "rd082_c1_auction_skew_audit/rd082_rich_45feat_2y.parquet"
RD83_PQ = BT2 / "rd083_rare_earth_metals_picker/rd083_waves_2y.parquet"
RD84_PQ = BT2 / "rd084_intraday_entry_and_swing_t/rd084_stock_5m_matrix_2y.parquet"
DAILY_PQ = DATA / "cn_hk_price_db/a_daily.parquet"
DELIST_PQ = DATA / "cn_hk_price_db/a_delisted_daily.parquet"
SFC_PQ = DATA / "feature_store/stock_flow_chip_pit.parquet"
POOLS_LATEST = DATA / "mainline_master/l3_core_pools_latest.json"
POOLS_20261215 = DATA / "mainline_master/l3_9pt_audited_core_pools_20261215.json"
OUT_JSON = BT2 / "rd085_grand_execution_and_stock_alpha/w1_report.json"

sys.path.insert(0, str(BT2 / "rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import load_csi300  # noqa: E402

WINDOWS = (10, 20, 40, 60, 120, 240)
HORIZONS = (1, 5, 10, 20)
COST_DEFAULT = 1.20
COST_LEVELS = (0.0, 0.30, 1.20)
GROUPS_7 = ("科技", "高端制造", "有色", "能源", "消费", "医疗", "中国宏观")
NDFEB_SEG = "钕铁硼稀土永磁材料"


def limit_up_thresh(code: str) -> float:
    if code.startswith(("30", "68")):
        return 19.5
    if code.startswith(("8", "4", "92")):
        return 29.5
    return 9.5


def clean_num(v: Any, nd: int = 4) -> float | None:
    if v is None:
        return None
    f = float(v)
    return round(f, nd) if np.isfinite(f) else None


def load_pools() -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, str]]:
    def _parse(p: Path) -> dict[str, list[str]]:
        j = json.loads(p.read_text(encoding="utf-8"))
        out = {}
        for segs in j["l1_segments"].values():
            for s in segs:
                out[s["seg"]] = [str(c).split(".")[0].zfill(6) for c in s["codes"] if c]
        return out

    latest = _parse(POOLS_LATEST)
    old15 = _parse(POOLS_20261215)
    merged = dict(old15)
    source = {k: "20261215" for k in old15}
    for k, v in latest.items():
        merged[k] = v
        source[k] = "latest"
    return merged, latest, source


def load_prices(codes: list[str], start_dt: str = "2023-10-01") -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    cols = ["ticker", "date", "open", "high", "low", "close", "volume", "qfq_factor"]
    parts = []
    for p in (DAILY_PQ, DELIST_PQ):
        if not p.exists():
            continue
        d = (
            pl.scan_parquet(p)
            .select(cols)
            .with_columns([
                pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
                pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
                pl.when(pl.col("qfq_factor") > 0).then(pl.col("qfq_factor")).otherwise(1.0).alias("q"),
            ])
            .filter((pl.col("dt") >= start_dt) & pl.col("code").is_in(codes))
            .with_columns([
                (pl.col("open") / pl.col("q")).alias("ao"),
                (pl.col("high") / pl.col("q")).alias("ah"),
                (pl.col("low") / pl.col("q")).alias("al"),
                (pl.col("close") / pl.col("q")).alias("ac"),
            ])
            .select(["code", "dt", "ao", "ah", "al", "ac", "volume"])
            .collect(engine="streaming")
            .to_pandas()
        )
        parts.append(d)
    px = pd.concat(parts, ignore_index=True).drop_duplicates(["code", "dt"]).sort_values(["code", "dt"])
    mats = {k: px.pivot_table(index="dt", columns="code", values=k).sort_index() for k in ("ao", "ah", "al", "ac", "volume")}
    return mats, px
def load_st_and_names(codes: list[str]) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, str]]:
    df = (
        pl.scan_parquet(SFC_PQ)
        .select(["date", "code6", "name", "is_st"])
        .filter((pl.col("date") >= "2024-11-01") & pl.col("code6").is_in(codes))
        .with_columns(pl.col("is_st").fill_null(False).cast(pl.Boolean))
        .sort(["code6", "date"])
        .collect(engine="streaming")
        .to_pandas()
    )
    st_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    nm_map: dict[str, str] = {}
    for c, g in df.groupby("code6", sort=False):
        st_map[c] = (g["date"].to_numpy(), g["is_st"].to_numpy())
        nm_map[c] = str(g["name"].iloc[-1])
    return st_map, nm_map


def is_st_pit(st_map: dict[str, tuple[np.ndarray, np.ndarray]], code: str, td: str) -> bool:
    rec = st_map.get(code)
    if rec is None:
        return False
    dts, flags = rec
    idx = int(np.searchsorted(dts, td, side="right")) - 1
    return bool(flags[idx]) if idx >= 0 else False


def compute_pool_features(
    codes: list[str],
    pc: pd.DataFrame,
    pr: pd.DataFrame,
    ti: int,
    lu_thresh_map: dict[str, float],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Strictly PIT features using closes in [ti-W, ti] and daily returns in [ti-W+1, ti]."""
    valid_c = [c for c in codes if c in pc.columns]
    if not valid_c:
        return {}, {}
    out: dict[str, dict[str, Any]] = {c: {} for c in valid_c}
    meta: dict[str, dict[str, Any]] = {}
    pc_sub = pc[valid_c]
    pr_sub = pr[valid_c]

    for W in WINDOWS:
        lo = ti - W
        min_obs = 8 if W == 10 else int(np.ceil(0.8 * W))
        if lo < 0:
            meta[f"W{W}"] = {"n_up": 0, "n_dn": 0, "fallback": True, "skip": True}
            for c in valid_c:
                for k in ("abs", "rel", "asym", "up", "dn", "act", "lu"):
                    out[c][f"{k}_{W}"] = np.nan
            continue
        p_now = pc_sub.iloc[ti]
        p_lo = pc_sub.iloc[lo]
        sub_r = pr_sub.iloc[lo + 1 : ti + 1]
        n_obs = sub_r.notna().sum(axis=0)
        r_abs = (p_now / p_lo - 1.0) * 100.0
        r_abs = r_abs.where((p_now > 0) & (p_lo > 0) & (n_obs >= min_obs), np.nan)
        pool_r_w = float(r_abs.mean()) if r_abs.notna().sum() >= 2 else np.nan

        ps = sub_r.mean(axis=1, skipna=True)
        um = ps >= 1.0
        dm = ps <= -1.0
        fb = bool((um.sum() < 3) or (dm.sum() < 3))
        if fb:
            um = ps > 0.0
            dm = ps < 0.0
        meta[f"W{W}"] = {"n_up": int(um.sum()), "n_dn": int(dm.sum()), "fallback": fb, "skip": False}

        for c in valid_c:
            ra = float(r_abs[c]) if np.isfinite(r_abs[c]) else np.nan
            out[c][f"abs_{W}"] = ra
            out[c][f"rel_{W}"] = (ra - pool_r_w) if (np.isfinite(ra) and np.isfinite(pool_r_w)) else np.nan
            sr = sub_r[c]
            cnt = int(n_obs[c])
            if cnt < min_obs:
                out[c][f"up_{W}"] = np.nan
                out[c][f"dn_{W}"] = np.nan
                out[c][f"asym_{W}"] = np.nan
                out[c][f"act_{W}"] = np.nan
                out[c][f"lu_{W}"] = np.nan
                continue
            u_s = (sr[um] - ps[um]).dropna()
            d_s = (sr[dm] - ps[dm]).dropna()
            u_v = float(u_s.mean()) if len(u_s) > 0 else np.nan
            d_v = float(d_s.mean()) if len(d_s) > 0 else np.nan
            out[c][f"up_{W}"] = u_v
            out[c][f"dn_{W}"] = d_v
            out[c][f"asym_{W}"] = (u_v + d_v) if (np.isfinite(u_v) and np.isfinite(d_v)) else np.nan
            lim = lu_thresh_map[c]
            out[c][f"act_{W}"] = float(((sr >= 5.0) | (sr >= lim)).sum())
            out[c][f"lu_{W}"] = float((sr >= lim).sum())

    for c in valid_c:
        f = out[c]
        f["acc_rel_20_120"] = (f["rel_20"] - f["rel_120"] / 6.0) if (np.isfinite(f["rel_20"]) and np.isfinite(f["rel_120"])) else np.nan
        f["acc_rel_40_240"] = (f["rel_40"] - f["rel_240"] / 6.0) if (np.isfinite(f["rel_40"]) and np.isfinite(f["rel_240"])) else np.nan
        f["acc_asym_40_240"] = (f["asym_40"] - f["asym_240"]) if (np.isfinite(f["asym_40"]) and np.isfinite(f["asym_240"])) else np.nan
        f["acc_asym_20_120"] = (f["asym_20"] - f["asym_120"]) if (np.isfinite(f["asym_20"]) and np.isfinite(f["asym_120"])) else np.nan
    return out, meta
def build_panel(
    events: list[dict[str, Any]],
    pools: dict[str, list[str]],
    mats: dict[str, pd.DataFrame],
    pr: pd.DataFrame,
    csi: dict[str, tuple[float, float]],
    st_map: dict[str, tuple[np.ndarray, np.ndarray]],
    lu_thresh_map: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    po, ph, pl_, pc, pv = mats["ao"], mats["ah"], mats["al"], mats["ac"], mats["volume"]
    dts = list(pc.index)
    d2i = {d: i for i, d in enumerate(dts)}
    col_pos = {c: i for i, c in enumerate(pc.columns)}
    rows: list[dict[str, Any]] = []
    audit = {"events_in": len(events), "events_kept": 0, "skipped_no_date": 0, "skipped_small_pool": 0,
             "excluded_st": 0, "excluded_yizi": 0, "excluded_halt_or_nopx": 0, "fb_counts": {f"W{w}": 0 for w in WINDOWS}}

    for ev in events:
        td, bd, seg = ev["td"], ev["bd"], ev["seg"]
        ti, bi = d2i.get(td), d2i.get(bd)
        if ti is None or bi is None or not (td < bd):
            audit["skipped_no_date"] += 1
            continue
        raw_codes = pools.get(seg, [])
        non_st_codes = []
        for c in raw_codes:
            if is_st_pit(st_map, c, td):
                audit["excluded_st"] += 1
                continue
            if c in col_pos:
                non_st_codes.append(c)
        if len(non_st_codes) < 4:
            audit["skipped_small_pool"] += 1
            continue

        # STRICT PIT features computed strictly <= td with zero peek at bd open
        feats, fmeta = compute_pool_features(non_st_codes, pc, pr, ti, lu_thresh_map)
        for wk, mv in fmeta.items():
            if mv["fallback"]:
                audit["fb_counts"][wk] += 1

        # Buyability filter at bd 09:25 open (exclude suspended & yizi limit-up)
        ev_rows = []
        for c in non_st_codes:
            ci = col_pos[c]
            p0 = pc.iat[ti, ci]
            o1 = po.iat[bi, ci]
            h1 = ph.iat[bi, ci]
            l1 = pl_.iat[bi, ci]
            v1 = pv.iat[bi, ci]
            if not (np.isfinite(p0) and p0 > 0 and np.isfinite(o1) and o1 > 0 and np.isfinite(v1) and v1 > 0):
                audit["excluded_halt_or_nopx"] += 1
                continue
            gap = (o1 / p0 - 1.0) * 100.0
            lim = lu_thresh_map[c]
            is_yizi = (gap >= lim) and np.isfinite(h1) and np.isfinite(l1) and (abs(h1 - l1) <= 1e-6 * max(abs(h1), 1.0))
            if is_yizi:
                audit["excluded_yizi"] += 1
                continue
            rec = {
                "seg": seg, "group": ev["group"], "td": td, "bd": bd, "yr": bd[:4],
                "in_latest_pool": bool(ev.get("in_latest_pool", True)),
                "code": c, "gap": float(gap),
            }
            rec.update(feats[c])
            c_open = csi.get(bd, (np.nan, np.nan))[0]
            for h in HORIZONS:
                ei = bi + h - 1
                if ei >= len(dts):
                    rec[f"d{h}"] = np.nan
                    rec[f"csi_d{h}"] = np.nan
                    continue
                ce = pc.iat[ei, ci]
                if not (np.isfinite(ce) and ce > 0):
                    # Mark suspended exit at last traded close strictly <= ei
                    hist = pc.iloc[bi : ei + 1, ci].dropna()
                    ce = float(hist.iloc[-1]) if len(hist) > 0 else np.nan
                rec[f"d{h}"] = ((ce / o1 - 1.0) * 100.0) if (np.isfinite(ce) and ce > 0) else np.nan
                cc = csi.get(dts[ei], (np.nan, np.nan))[1]
                rec[f"csi_d{h}"] = ((cc / c_open - 1.0) * 100.0) if (np.isfinite(c_open) and c_open > 0 and np.isfinite(cc)) else np.nan
            ev_rows.append(rec)

        if len(ev_rows) < 4:
            audit["skipped_small_pool"] += 1
            continue
        edf = pd.DataFrame(ev_rows)
        for h in HORIZONS:
            pm = edf[f"d{h}"].mean()
            edf[f"d{h}_ex"] = edf[f"d{h}"] - pm if np.isfinite(pm) else np.nan
        rows.extend(edf.to_dict("records"))
        audit["events_kept"] += 1

    return pd.DataFrame(rows), audit
def clustered_summary(df: pd.DataFrame, col: str, date_col: str = "bd", yr_col: str = "yr") -> dict[str, Any]:
    sub = df[[date_col, yr_col, col]].dropna()
    if len(sub) == 0:
        return {"n_obs": 0, "n_days": 0, "mean": None, "median": None, "win_pct": None, "clustered_t": None,
                "mean_2025": None, "n_days_2025": 0, "mean_2026": None, "n_days_2026": 0}
    dm = sub.groupby(date_col)[col].mean()
    n_days = int(len(dm))
    sd = float(dm.std(ddof=1)) if n_days >= 2 else np.nan
    t_val = float(dm.mean() / (sd / np.sqrt(n_days))) if (n_days >= 5 and np.isfinite(sd) and sd > 1e-12) else None
    s25 = sub[sub[yr_col] == "2025"].groupby(date_col)[col].mean()
    s26 = sub[sub[yr_col] == "2026"].groupby(date_col)[col].mean()
    return {
        "n_obs": int(len(sub)),
        "n_days": n_days,
        "mean": clean_num(dm.mean(), 3),
        "median": clean_num(sub[col].median(), 3),
        "day_median": clean_num(dm.median(), 3),
        "win_pct": clean_num((dm > 0).mean() * 100.0, 1),
        "clustered_t": clean_num(t_val, 2),
        "mean_2025": clean_num(s25.mean(), 3) if len(s25) else None,
        "n_days_2025": int(len(s25)),
        "mean_2026": clean_num(s26.mean(), 3) if len(s26) else None,
        "n_days_2026": int(len(s26)),
    }


def run_ic_suite(df: pd.DataFrame, metrics: list[str], horizons: tuple[int, ...] = HORIZONS) -> dict[str, Any]:
    out: dict[str, Any] = {}
    wave_groups = [(k, g) for k, g in df.groupby(["seg", "bd"], sort=False)]
    for m in metrics:
        out[m] = {}
        for h in horizons:
            ycol = f"d{h}_ex"
            recs = []
            for (seg, bd), g in wave_groups:
                sub = g[[m, ycol]].dropna()
                if len(sub) < 4 or sub[m].nunique() < 2 or sub[ycol].nunique() < 2:
                    continue
                rho, _ = stats.spearmanr(sub[m], sub[ycol])
                if np.isfinite(rho):
                    recs.append({"bd": bd, "yr": bd[:4], "ic": float(rho)})
            out[m][f"d{h}_ex"] = clustered_summary(pd.DataFrame(recs), "ic") if recs else {"n_obs": 0, "n_days": 0}
    return out


def run_window_top3_suite(df: pd.DataFrame, metrics: list[str], horizons: tuple[int, ...] = HORIZONS) -> dict[str, Any]:
    out: dict[str, Any] = {}
    wave_groups = [(k, g) for k, g in df.groupby(["seg", "bd"], sort=False)]
    for m in metrics:
        recs = []
        for (seg, bd), g in wave_groups:
            gg = g.dropna(subset=[m]).sort_values(m, ascending=False)
            if len(gg) < 4:
                continue
            t3, b3 = gg.head(3), gg.tail(3)
            rec: dict[str, Any] = {"seg": seg, "bd": bd, "yr": bd[:4], "n_pool": len(gg)}
            for h in horizons:
                rec[f"t3_d{h}_ex"] = float(t3[f"d{h}_ex"].mean())
                rec[f"t3_minus_b3_d{h}"] = float(t3[f"d{h}"].mean() - b3[f"d{h}"].mean())
                rec[f"t3_d{h}_abs"] = float(t3[f"d{h}"].mean())
                csi_h = float(t3[f"csi_d{h}"].mean())
                for c_bps in COST_LEVELS:
                    tag = int(round(c_bps * 100))
                    rec[f"t3_d{h}_net300_{tag}bps"] = float(t3[f"d{h}"].mean() - c_bps - csi_h) if np.isfinite(csi_h) else np.nan
            recs.append(rec)
        rdf = pd.DataFrame(recs)
        res: dict[str, Any] = {}
        for h in horizons:
            res[f"d{h}_pool_ex"] = clustered_summary(rdf, f"t3_d{h}_ex")
            res[f"d{h}_top3_minus_bot3"] = clustered_summary(rdf, f"t3_minus_b3_d{h}")
            res[f"d{h}_net300_120bps"] = clustered_summary(rdf, f"t3_d{h}_net300_120bps")
            if h in (5, 10):
                res[f"d{h}_net300_0bps"] = clustered_summary(rdf, f"t3_d{h}_net300_0bps")
                res[f"d{h}_net300_30bps"] = clustered_summary(rdf, f"t3_d{h}_net300_30bps")
        out[m] = res
    return out


def run_quadrant_suite(df: pd.DataFrame) -> dict[str, Any]:
    pairs = [
        ("asym_240_vs_40", "asym_240", "asym_40"),
        ("rel_120_vs_20", "rel_120", "rel_20"),
        ("rel_240_vs_40", "rel_240", "rel_40"),
        ("asym_120_vs_20", "asym_120", "asym_20"),
    ]
    out: dict[str, Any] = {}
    for pname, col_l, col_s in pairs:
        sub = df.dropna(subset=[col_l, col_s]).copy()
        masks = {
            "Q1_persist_strong": (sub[col_l] > 0) & (sub[col_s] > 0),
            "Q2_hist_strong_recent_decay": (sub[col_l] > 0) & (sub[col_s] <= 0),
            "Q3_newly_strengthening": (sub[col_l] <= 0) & (sub[col_s] > 0),
            "Q4_persist_weak": (sub[col_l] <= 0) & (sub[col_s] <= 0),
        }
        qres: dict[str, Any] = {}
        for qn, qm in masks.items():
            g = sub[qm]
            entry = {f"d{h}_ex": clustered_summary(g, f"d{h}_ex") for h in HORIZONS}
            entry["d10_net300_120bps"] = clustered_summary(g.assign(net10=g["d10"] - COST_DEFAULT - g["csi_d10"]), "net10")
            entry["d20_net300_120bps"] = clustered_summary(g.assign(net20=g["d20"] - COST_DEFAULT - g["csi_d20"]), "net20")
            qres[qn] = entry
        # Paired date-clustered Q1 - Q2 and Q3 - Q4 spreads (only dates containing BOTH!)
        for sname, qa, qb in [("Q1_minus_Q2", "Q1_persist_strong", "Q2_hist_strong_recent_decay"),
                              ("Q3_minus_Q4", "Q3_newly_strengthening", "Q4_persist_weak"),
                              ("Q1_minus_Q4", "Q1_persist_strong", "Q4_persist_weak")]:
            ga = sub[masks[qa]]
            gb = sub[masks[qb]]
            sp_res: dict[str, Any] = {}
            for h in HORIZONS:
                col = f"d{h}_ex"
                da = ga.groupby("bd")[col].mean()
                db = gb.groupby("bd")[col].mean()
                paired = pd.DataFrame({"a": da, "b": db}).dropna()
                paired["diff"] = paired["a"] - paired["b"]
                paired = paired.reset_index().rename(columns={"index": "bd"})
                paired["yr"] = paired["bd"].astype(str).str.slice(0, 4)
                sp_res[col] = clustered_summary(paired, "diff")
            qres[sname] = sp_res
        out[pname] = qres
    return out
def run_decay_filter_suite(df: pd.DataFrame) -> dict[str, Any]:
    baselines = ("rel_120", "rel_240", "asym_120", "asym_240")
    filters = {
        "excl_rel20_le0": lambda g: g["rel_20"] > 0,
        "excl_rel40_le0": lambda g: g["rel_40"] > 0,
        "excl_asym20_le0": lambda g: g["asym_20"] > 0,
        "excl_asym40_le0": lambda g: g["asym_40"] > 0,
        "excl_both_rel20_rel40_le0": lambda g: (g["rel_20"] > 0) | (g["rel_40"] > 0),
        "excl_both_asym20_asym40_le0": lambda g: (g["asym_20"] > 0) | (g["asym_40"] > 0),
        "excl_rel40_and_asym40_le0": lambda g: (g["rel_40"] > 0) | (g["asym_40"] > 0),
    }
    wave_groups = [(k, g) for k, g in df.groupby(["seg", "bd"], sort=False)]
    out: dict[str, Any] = {}
    for base in baselines:
        out[base] = {}
        for fn, fmask_fn in filters.items():
            fill_rows, sub_rows = [], []
            n_changed, n_skipped_empty = 0, 0
            for (seg, bd), g in wave_groups:
                gg = g.dropna(subset=[base, "rel_20", "rel_40", "asym_20", "asym_40"]).sort_values(base, ascending=False)
                if len(gg) < 4:
                    continue
                b3 = gg.head(3)
                passed = gg[fmask_fn(gg)]
                if len(passed) == 0:
                    n_skipped_empty += 1
                    continue
                f3 = passed.head(3)
                changed = set(f3["code"]) != set(b3["code"])
                if changed:
                    n_changed += 1
                rec = {"seg": seg, "bd": bd, "yr": bd[:4], "changed": int(changed), "n_f3": len(f3)}
                for h in HORIZONS:
                    bm = float(b3[f"d{h}_ex"].mean())
                    fm = float(f3[f"d{h}_ex"].mean())
                    ba = float(b3[f"d{h}"].mean())
                    fa = float(f3[f"d{h}"].mean())
                    csi_h = float(b3[f"csi_d{h}"].mean())
                    rec[f"base_d{h}_ex"] = bm
                    rec[f"filt_d{h}_ex"] = fm
                    rec[f"diff_d{h}_ex"] = fm - bm
                    rec[f"base_d{h}_net300"] = (ba - COST_DEFAULT - csi_h) if np.isfinite(csi_h) else np.nan
                    rec[f"filt_d{h}_net300"] = (fa - COST_DEFAULT - csi_h) if np.isfinite(csi_h) else np.nan
                    rec[f"diff_d{h}_net300"] = (fa - ba)
                    if h in (5, 10):
                        rec[f"filt_d{h}_net300_30bps"] = (fa - 0.30 - csi_h) if np.isfinite(csi_h) else np.nan
                        rec[f"filt_d{h}_net300_0bps"] = (fa - csi_h) if np.isfinite(csi_h) else np.nan
                fill_rows.append(rec)
                # Strict subset mode: keep only passing stocks inside original Top-3
                s3 = b3[fmask_fn(b3)]
                if len(s3) > 0:
                    srec = {"bd": bd, "yr": bd[:4]}
                    for h in (5, 10, 20):
                        srec[f"diff_d{h}_ex"] = float(s3[f"d{h}_ex"].mean() - b3[f"d{h}_ex"].mean())
                    sub_rows.append(srec)

            fdf = pd.DataFrame(fill_rows)
            sdf = pd.DataFrame(sub_rows)
            entry: dict[str, Any] = {
                "n_waves_eligible": int(len(fdf)),
                "n_waves_changed": int(n_changed),
                "n_waves_all_decayed_skipped": int(n_skipped_empty),
                "pct_changed": clean_num(n_changed / len(fdf) * 100.0, 1) if len(fdf) else None,
            }
            for h in HORIZONS:
                entry[f"d{h}_baseline_ex"] = clustered_summary(fdf, f"base_d{h}_ex")
                entry[f"d{h}_filtered_ex"] = clustered_summary(fdf, f"filt_d{h}_ex")
                entry[f"d{h}_diff_fillup_ex"] = clustered_summary(fdf, f"diff_d{h}_ex")
                entry[f"d{h}_filtered_net300_120bps"] = clustered_summary(fdf, f"filt_d{h}_net300")
            entry["d10_filtered_net300_0bps"] = clustered_summary(fdf, "filt_d10_net300_0bps")
            entry["d10_filtered_net300_30bps"] = clustered_summary(fdf, "filt_d10_net300_30bps")
            entry["strict_subset_diff_d10_ex"] = clustered_summary(sdf, "diff_d10_ex") if len(sdf) else {}
            entry["changed_only_diff_d10_ex"] = clustered_summary(fdf[fdf["changed"] == 1], "diff_d10_ex") if n_changed else {}
            entry["changed_only_diff_d20_ex"] = clustered_summary(fdf[fdf["changed"] == 1], "diff_d20_ex") if n_changed else {}
            out[base][fn] = entry
    return out


def run_group_suite(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    key_metrics = ["rel_10", "rel_20", "rel_40", "rel_60", "rel_120", "rel_240",
                   "asym_20", "asym_40", "asym_120", "asym_240", "up_40", "dn_40",
                   "act_20", "act_40", "acc_rel_20_120", "acc_asym_40_240"]
    buckets = [(g, df[df["group"] == g]) for g in GROUPS_7]
    buckets += [
        ("AGG_GROWTH_科技高端制造医疗", df[df["group"].isin(["科技", "高端制造", "医疗"])]),
        ("AGG_CYCLICAL_有色能源", df[df["group"].isin(["有色", "能源"])]),
        ("AGG_NON_TECH", df[df["group"] != "科技"]),
    ]
    for gname, gdf in buckets:
        n_w = int(gdf[["seg", "bd"]].drop_duplicates().shape[0])
        if len(gdf) == 0 or n_w == 0:
            out[gname] = {"n_waves": 0, "power_flag": "empty"}
            continue
        pwr = "adequate" if n_w >= 30 else ("moderate" if n_w >= 15 else "underpowered_small_sample")
        top3 = run_window_top3_suite(gdf, key_metrics, horizons=(5, 10, 20))
        q_asym = run_quadrant_suite(gdf)["asym_240_vs_40"]
        q_rel = run_quadrant_suite(gdf)["rel_120_vs_20"]
        filt = run_decay_filter_suite(gdf)
        out[gname] = {
            "n_stock_days": int(len(gdf)),
            "n_waves": n_w,
            "n_days": int(gdf["bd"].nunique()),
            "power_flag": pwr,
            "top3_metrics": {m: {k: top3[m][k] for k in ("d5_pool_ex", "d10_pool_ex", "d20_pool_ex", "d10_net300_120bps")} for m in key_metrics},
            "quad_asym_240_vs_40_Q1_minus_Q2": q_asym["Q1_minus_Q2"],
            "quad_rel_120_vs_20_Q1_minus_Q2": q_rel["Q1_minus_Q2"],
            "filter_asym240_excl_asym40_d10": filt["asym_240"]["excl_asym40_le0"]["d10_diff_fillup_ex"],
            "filter_asym120_excl_rel40_d10": filt["asym_120"]["excl_rel40_le0"]["d10_diff_fillup_ex"],
            "filter_rel120_excl_rel20_d10": filt["rel_120"]["excl_rel20_le0"]["d10_diff_fillup_ex"],
            "filter_rel240_excl_rel40_d10": filt["rel_240"]["excl_rel40_le0"]["d10_diff_fillup_ex"],
        }
    return out
def build_ndfeb_live_snapshot(
    nd_codes: list[str],
    pc: pd.DataFrame,
    pr: pd.DataFrame,
    st_map: dict[str, tuple[np.ndarray, np.ndarray]],
    nm_map: dict[str, str],
    lu_thresh_map: dict[str, float],
    as_of: str = "2026-12-22",
) -> dict[str, Any]:
    dts = list(pc.index)
    assert as_of in dts, f"{as_of} missing from price matrix (max={dts[-1]})"
    ti = dts.index(as_of)
    valid_c = [c for c in nd_codes if c in pc.columns]
    feats, fmeta = compute_pool_features(valid_c, pc, pr, ti, lu_thresh_map)
    rows = []
    for c in valid_c:
        f = feats[c]
        s_hist = pc[c].iloc[: ti + 1].dropna()
        days_hist = int(len(s_hist))
        # Exact available-since-IPO return note if < 240 days
        avail_note = None
        if days_hist <= 240 and days_hist >= 2:
            avail_note = f"only_{days_hist}d_hist_since_{s_hist.index[0]}"
        r20, r40, a20, a40, r120, r240, a120, a240 = (
            f["rel_20"], f["rel_40"], f["asym_20"], f["asym_40"],
            f["rel_120"], f["rel_240"], f["asym_120"], f["asym_240"],
        )
        def _quad(lv: float, sv: float) -> str:
            if not (np.isfinite(lv) and np.isfinite(sv)):
                return "NA_short_history"
            if lv > 0 and sv > 0: return "Q1_persist_strong"
            if lv > 0 and sv <= 0: return "Q2_hist_strong_recent_decay"
            if lv <= 0 and sv > 0: return "Q3_newly_strengthening"
            return "Q4_persist_weak"
        q_a = _quad(a240, a40)
        q_r = _quad(r120, r20)
        d_rel20 = bool(np.isfinite(r20) and r20 <= 0)
        d_rel40 = bool(np.isfinite(r40) and r40 <= 0)
        d_asym20 = bool(np.isfinite(a20) and a20 <= 0)
        d_asym40 = bool(np.isfinite(a40) and a40 <= 0)
        hist_str_decay = bool((q_a == "Q2_hist_strong_recent_decay") or (np.isfinite(r240) and r240 > 0 and d_rel40) or (np.isfinite(r120) and r120 > 0 and d_rel20))
        if np.isfinite(r20) and r20 > 0 and np.isfinite(a40) and a40 > 0:
            overall = "PASS_recent_strong"
        elif hist_str_decay:
            overall = "DECAY_WARN_hist_strong_recent_weak"
        elif np.isfinite(r20) and r20 > 0:
            overall = "WATCH_new_1m_strength"
        else:
            overall = "WEAK_avoid"
        row = {
            "code": c, "name": nm_map.get(c, c), "is_st_2026_12_22": is_st_pit(st_map, c, as_of),
            "close_2026_12_22": clean_num(pc.iat[ti, pc.columns.get_loc(c)], 3),
            "days_history_to_asof": days_hist, "history_note": avail_note,
            "rel_pct": {f"{w}d": clean_num(f[f"rel_{w}"], 2) for w in WINDOWS},
            "abs_pct": {f"{w}d": clean_num(f[f"abs_{w}"], 2) for w in WINDOWS},
            "asym_pct": {f"{w}d": clean_num(f[f"asym_{w}"], 2) for w in WINDOWS},
            "up_pct": {f"{w}d": clean_num(f[f"up_{w}"], 2) for w in WINDOWS},
            "dn_pct": {f"{w}d": clean_num(f[f"dn_{w}"], 2) for w in WINDOWS},
            "act_5pct_cnt": {f"{w}d": int(f[f"act_{w}"]) if np.isfinite(f[f"act_{w}"]) else None for w in WINDOWS},
            "lu_cnt": {f"{w}d": int(f[f"lu_{w}"]) if np.isfinite(f[f"lu_{w}"]) else None for w in WINDOWS},
            "acc_rel_20_120": clean_num(f["acc_rel_20_120"], 2),
            "acc_rel_40_240": clean_num(f["acc_rel_40_240"], 2),
            "acc_asym_40_240": clean_num(f["acc_asym_40_240"], 2),
            "quad_asym_240_vs_40": q_a, "quad_rel_120_vs_20": q_r,
            "decay_flags": {
                "rel20_le0": d_rel20, "rel40_le0": d_rel40, "asym20_le0": d_asym20, "asym40_le0": d_asym40,
                "hist_strong_recent_decay": hist_str_decay,
            },
            "overall_status": overall,
        }
        rows.append(row)
    rows.sort(key=lambda r: (r["rel_pct"]["20d"] if r["rel_pct"]["20d"] is not None else -999.0), reverse=True)
    return {"as_of": as_of, "n_stocks": len(rows), "window_up_dn_meta": fmeta, "stocks": rows}


def reconcile_with_rd083(re_df: pd.DataFrame, wre: pd.DataFrame) -> dict[str, Any]:
    m = re_df.merge(wre[["seg", "bd", "code", "d1", "d5", "d10", "d20", "csi_d10"]], on=["seg", "bd", "code"], suffixes=("_w1", "_r83"))
    out = {"matched_rows": int(len(m)), "rd83_total_rows": int(len(wre)), "w1_total_rows": int(len(re_df))}
    for c in ("d1", "d5", "d10", "d20", "csi_d10"):
        diff = (m[f"{c}_w1"] - m[f"{c}_r83"]).abs().dropna()
        out[f"{c}_median_abs_diff"] = clean_num(diff.median(), 5) if len(diff) else None
        out[f"{c}_max_abs_diff"] = clean_num(diff.max(), 4) if len(diff) else None
    return out
def main() -> None:
    assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported"
    pools, latest_pools, pool_src = load_pools()
    csi = load_csi300()

    ssot = pd.read_parquet(SSOT_PQ)
    ssot["c1_buy"] = ssot["c1_buy"].astype("boolean").fillna(False).astype(bool)
    c1_ssot = ssot[ssot["c1_buy"]].copy()
    c1_events = [
        {"td": str(r.trade_date)[:10], "bd": str(r.buy_date)[:10], "seg": str(r.l3_name_1),
         "group": str(r.group_1), "in_latest_pool": str(r.l3_name_1) in latest_pools}
        for r in c1_ssot.itertuples(index=False)
    ]

    wre = pd.read_parquet(RD83_PQ)
    re_waves_u = wre[["seg", "td", "bd"]].drop_duplicates().sort_values(["bd", "seg"])
    re_events = [
        {"td": str(r.td)[:10], "bd": str(r.bd)[:10], "seg": str(r.seg), "group": "有色", "in_latest_pool": True}
        for r in re_waves_u.itertuples(index=False)
    ]

    rd84 = pd.read_parquet(RD84_PQ)
    rd84_bds = set(rd84["bd"].astype(str).str.slice(0, 10).unique())

    all_segs = {e["seg"] for e in c1_events} | {e["seg"] for e in re_events} | {NDFEB_SEG}
    all_codes = sorted({c for s in all_segs for c in pools.get(s, [])} | set(wre["code"].astype(str).str.slice(0, 6).unique()))
    lu_thresh_map = {c: limit_up_thresh(c) for c in all_codes}

    mats, _ = load_prices(all_codes, start_dt="2023-10-01")
    pc = mats["ac"]
    pr = pc.pct_change(fill_method=None) * 100.0
    st_map, nm_map = load_st_and_names(all_codes)

    c1_df, c1_audit = build_panel(c1_events, pools, mats, pr, csi, st_map, lu_thresh_map)
    re_df, re_audit = build_panel(re_events, pools, mats, pr, csi, st_map, lu_thresh_map)
    c1_latest_df = c1_df[c1_df["in_latest_pool"]].copy()
    ndfeb_df = re_df[re_df["seg"] == NDFEB_SEG].copy()

    all_metrics = [f"{fam}_{w}" for fam in ("rel", "asym", "up", "dn", "act", "lu") for w in WINDOWS] + [
        "acc_rel_20_120", "acc_rel_40_240", "acc_asym_40_240", "acc_asym_20_120"
    ]
    core_metrics = [f"{fam}_{w}" for fam in ("rel", "asym", "up", "dn", "act") for w in WINDOWS] + [
        "acc_rel_20_120", "acc_rel_40_240", "acc_asym_40_240", "acc_asym_20_120"
    ]

    report: dict[str, Any] = {
        "meta": {
            "track": "RD085_W1_Recency_and_Elasticity_Decay",
            "price_max_date": str(pc.index[-1]),
            "price_min_date": str(pc.index[0]),
            "csi300_max_date": max(csi.keys()),
            "total_unique_codes": len(all_codes),
            "default_friction_bps": 120,
            "sensitivity_friction_bps": [0, 30, 120],
            "yfinance_imported": "yfinance" in sys.modules,
            "sample_reconciliation": {
                "ssot_c1_buy_total": int(len(c1_ssot)),
                "ssot_c1_in_latest_json": int(sum(e["in_latest_pool"] for e in c1_events)),
                "ssot_c1_renamed_recovered_from_20261215": int(sum(not e["in_latest_pool"] for e in c1_events)),
                "c1_full_waves_kept": int(c1_audit["events_kept"]),
                "c1_full_unique_days": int(c1_df["bd"].nunique()),
                "c1_latest_only_waves_kept": int(c1_latest_df[["seg", "bd"]].drop_duplicates().shape[0]),
                "c1_latest_only_with_d10": int(c1_latest_df.dropna(subset=["d10"])[["seg", "bd"]].drop_duplicates().shape[0]),
                "rd84_unique_bds": len(rd84_bds),
                "re_waves_kept": int(re_audit["events_kept"]),
                "re_ndfeb_waves_kept": int(ndfeb_df[["seg", "bd"]].drop_duplicates().shape[0]),
            },
            "audits": {"c1_full": c1_audit, "re_90": re_audit, "rd83_return_parity": reconcile_with_rd083(re_df, wre)},
        },
        "c1_full_all_groups": {
            "n_stock_days": int(len(c1_df)),
            "n_waves": int(c1_df[["seg", "bd"]].drop_duplicates().shape[0]),
            "cross_sectional_ic": run_ic_suite(c1_df, all_metrics),
            "window_top3": run_window_top3_suite(c1_df, all_metrics),
            "quadrants": run_quadrant_suite(c1_df),
            "decay_exclusion_filters": run_decay_filter_suite(c1_df),
        },
        "c1_latest_only_199_recon": {
            "n_stock_days": int(len(c1_latest_df)),
            "n_waves": int(c1_latest_df[["seg", "bd"]].drop_duplicates().shape[0]),
            "window_top3_d10": {m: run_window_top3_suite(c1_latest_df, [m], horizons=(5, 10, 20))[m] for m in ("rel_20", "rel_40", "rel_120", "rel_240", "asym_20", "asym_40", "asym_120", "asym_240", "act_20", "act_40", "acc_rel_20_120", "acc_asym_40_240")},
            "quadrants_asym_240_vs_40": run_quadrant_suite(c1_latest_df)["asym_240_vs_40"],
            "quadrants_rel_120_vs_20": run_quadrant_suite(c1_latest_df)["rel_120_vs_20"],
            "decay_exclusion_filters": run_decay_filter_suite(c1_latest_df),
        },
        "rare_earth_90_waves": {
            "n_stock_days": int(len(re_df)),
            "n_waves": int(re_df[["seg", "bd"]].drop_duplicates().shape[0]),
            "cross_sectional_ic": run_ic_suite(re_df, core_metrics),
            "window_top3": run_window_top3_suite(re_df, core_metrics),
            "quadrants": run_quadrant_suite(re_df),
            "decay_exclusion_filters": run_decay_filter_suite(re_df),
        },
        "ndfeb_15_waves_spotlight": {
            "n_stock_days": int(len(ndfeb_df)),
            "n_waves": int(ndfeb_df[["seg", "bd"]].drop_duplicates().shape[0]),
            "power_flag": "underpowered_small_sample",
            "window_top3": run_window_top3_suite(ndfeb_df, ["rel_20", "rel_40", "rel_60", "rel_120", "rel_240", "asym_20", "asym_40", "asym_60", "asym_120", "asym_240", "up_40", "dn_40", "act_20", "act_40", "acc_rel_20_120", "acc_asym_40_240"]),
            "quadrants": run_quadrant_suite(ndfeb_df),
            "decay_exclusion_filters": run_decay_filter_suite(ndfeb_df),
        },
        "group_heterogeneity_7groups": run_group_suite(c1_df),
        "ndfeb_live_snapshot_2026_12_22": build_ndfeb_live_snapshot(pools[NDFEB_SEG], pc, pr, st_map, nm_map, lu_thresh_map, as_of="2026-12-22"),
    }

    assert "yfinance" not in sys.modules, "HARD BAN: yfinance imported"
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    print("META:", json.dumps(report["meta"]["sample_reconciliation"], ensure_ascii=False))
    print("RD83_PARITY:", json.dumps(report["meta"]["audits"]["rd83_return_parity"], ensure_ascii=False))
    print("NDFEB_LIVE_STATUS:", [(r["code"], r["name"], r["rel_pct"]["20d"], r["asym_pct"]["40d"], r["overall_status"]) for r in report["ndfeb_live_snapshot_2026_12_22"]["stocks"]])


if __name__ == "__main__":
    main()

