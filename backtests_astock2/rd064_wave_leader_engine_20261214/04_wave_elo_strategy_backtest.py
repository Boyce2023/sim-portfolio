#!/opt/homebrew/bin/python3.13
import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
RD064_DIR = ROOT / "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
L51_DIR = ROOT / "sim-portfolio/l51_factor_lab"
RD061_DIR = ROOT / "sim-portfolio/backtests_astock2/rd061_tgb_theme_cross_audit_20261213"
RD062_DIR = ROOT / "sim-portfolio/backtests_astock2/rd062_mainline_master_l52_20261214"
for _p in (str(RD064_DIR), str(L50_DIR), str(L51_DIR), str(RD061_DIR), str(RD062_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import l51_lab_core as core  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
from l50_px_builder import calc_fee_rates, _round2  # noqa: E402
import stage1_experiments as exp_lib  # noqa: E402

IS_LO, DEV_END, L52_FULL_END = "2021-01-04", "2025-12-31", "2026-12-02"
LIVE_FULL_END = "2026-12-11"
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"
L52_PARITY = {
    "nDays": 254, "EW_FULL_30": 121.99, "EW_FULL_80": 80.28, "EW_FULL_120": 57.46,
    "2Slot_FULL_30": 69.54, "Act_1S_FULL_30": 552.88, "Act_1S_Ex3": 190.54, "OOS26_1S_30": 4.85,
}
ERA_SLICES = [
    ("DEV25", "2021-01-04", "2025-12-31"),
    ("P1a_21_24Q3", "2021-01-04", "2024-09-23"),
    ("P1b_24Q4", "2024-10-11", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("26H1", "2026-01-01", "2026-06-30"),
    ("26H2", "2026-07-01", "2026-12-31"),
    ("OOS26", "2026-01-01", "2026-12-31"),
]
TO_TIERS = [
    ("LT13T", 0.0, 13000.0),
    ("13_17T", 13000.0, 17000.0),
    ("17_20T", 17000.0, 20000.0),
    ("GE20T", 20000.0, 1e12),
]
SMOOTH_GRID_YI = [11000.0, 12000.0, 13000.0, 14000.0, 15000.0, 16000.0, 17000.0, 18000.0, 19000.0, 20000.0, 21000.0, 22000.0]


def _is_bj(c: Any) -> bool:
    s = str(c).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def _load_mkt_amt_map(cutoff: str) -> dict[str, float]:
    """Load T-day total A-share turnover (yi) strictly <= cutoff."""
    mr = pd.read_parquet(
        DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet",
        columns=["trade_date", "mkt_amt_yi"],
        filters=[("trade_date", "<=", cutoff)],
    ).drop_duplicates("trade_date")
    mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
    mr = mr[mr["trade_date"] <= cutoff]
    return dict(zip(mr["trade_date"], pd.to_numeric(mr["mkt_amt_yi"], errors="coerce").fillna(10000.0)))


def load_full_px_up_to(cutoff: str = LIVE_FULL_END) -> dict[str, Any]:
    """Load l50_px strictly <= cutoff; if cutoff > 2026-12-08, extend causally to cutoff from a_daily + stock_flow_chip_pit."""
    px = ref._get_px(min(cutoff, "2026-12-08"))
    if cutoff <= str(px["dates"][-1]):
        return px
    last_d = str(px["dates"][-1])
    ad = pd.read_parquet(
        DATA_DIR / "cn_hk_price_db/a_daily.parquet",
        columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "qfq_factor"],
        filters=[("date", ">", pd.Timestamp(last_d)), ("date", "<=", pd.Timestamp(cutoff))],
    )
    ad = ad[~ad["ticker"].astype(str).map(_is_bj)].copy()
    if ad.empty:
        return px
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ext_dates = sorted(ad["ds"].unique().tolist())
    sf = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "is_st", "mkt"],
        filters=[("date", ">", last_d), ("date", "<=", cutoff)],
    )
    sf = sf[sf["mkt"].isin(["SH10", "SZ10", "20cm"])].copy()
    sf["ds"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)

    T0, N0, Te = int(px["T"]), int(px["N"]), len(ext_dates)
    T = T0 + Te
    cal = np.array(list(px["dates"]) + ext_dates, dtype="<U10")
    base_codes = set(px["codes"].tolist())
    extra_c = sorted({c for c in sf["code6"].unique() if c not in base_codes and not _is_bj(c)})
    codes = np.array(list(px["codes"]) + extra_c, dtype="<U6")
    tickers = np.array(list(px["tickers"]) + [f"{c}.{'SH' if c.startswith(('6', '9')) else 'SZ'}" for c in extra_c], dtype="<U9")
    N = len(codes)
    d2i = {str(d): i for i, d in enumerate(cal)}
    c2m = {str(c): j for j, c in enumerate(codes)}
    t2m = {str(tk): j for j, tk in enumerate(tickers)}
    board_id = np.array([3 if c.startswith(("688", "689")) else (2 if c.startswith(("300", "301")) else 1) for c in codes], dtype=np.int8)
    board_id[:N0] = px["board_id"]

    out: dict[str, Any] = {
        "dates": cal, "T": T, "N": N, "d2i": d2i, "c2m": c2m, "t2m": t2m,
        "tickers": tickers, "codes": codes, "board_id": board_id,
    }
    for k, fill in [("ao", np.nan), ("ah", np.nan), ("al", np.nan), ("ac_ff", np.nan), ("pac", np.nan), ("amt_yi", 0.0)]:
        arr = np.full((T, N), fill, dtype=np.float32)
        arr[:T0, :N0] = px[k]
        out[k] = arr
    for k in ("ht", "is_st", "is_zt", "is_yizi", "is_dt", "is_locked_dt", "buyable_open", "sellable_open"):
        arr = np.zeros((T, N), dtype=bool)
        arr[:T0, :N0] = px[k]
        out[k] = arr

    sf["ti"] = sf["ds"].map(d2i).fillna(-1).to_numpy(np.int32)
    sf["jj"] = sf["code6"].map(c2m).fillna(-1).to_numpy(np.int32)
    ok_s = (sf["ti"] >= T0) & (sf["jj"] >= 0)
    out["is_st"][sf.loc[ok_s, "ti"].to_numpy(), sf.loc[ok_s, "jj"].to_numpy()] = sf.loc[ok_s, "is_st"].fillna(False).to_numpy(bool)

    ad["ti"] = ad["ds"].map(d2i).fillna(-1).to_numpy(np.int32)
    ad["jj"] = ad["ticker"].astype(str).map(t2m).fillna(-1).to_numpy(np.int32)
    ad = ad[(ad["ti"] >= T0) & (ad["jj"] >= 0)]
    ti, jj = ad["ti"].to_numpy(np.int32), ad["jj"].to_numpy(np.int32)
    cl_v, op_v, hi_v, lo_v = ad["close"].to_numpy(np.float32), ad["open"].to_numpy(np.float32), ad["high"].to_numpy(np.float32), ad["low"].to_numpy(np.float32)
    vl_v, ac_v, qf_v, am_v = ad["volume"].to_numpy(np.float32), ad["adj_close"].to_numpy(np.float32), ad["qfq_factor"].to_numpy(np.float32), ad["amount"].to_numpy(np.float32)
    ok_p = np.isfinite(cl_v) & (cl_v > 0) & np.isfinite(op_v) & (op_v > 0) & np.isfinite(vl_v) & (vl_v > 0)
    ac_u = np.where(np.isfinite(ac_v) & (ac_v > 0), ac_v, cl_v).astype(np.float32)
    qr = np.where(ok_p & (cl_v > 0), ac_u / cl_v, np.nan).astype(np.float32)
    ti_p, jj_p = ti[ok_p], jj[ok_p]
    out["ht"][ti_p, jj_p] = True
    out["ao"][ti_p, jj_p] = (op_v[ok_p] * qr[ok_p]).astype(np.float32)
    out["ah"][ti_p, jj_p] = (hi_v[ok_p] * qr[ok_p]).astype(np.float32)
    out["al"][ti_p, jj_p] = (lo_v[ok_p] * qr[ok_p]).astype(np.float32)
    out["ac_ff"][ti_p, jj_p] = ac_u[ok_p]
    out["amt_yi"][ti_p, jj_p] = np.nan_to_num(am_v[ok_p], 0.0) / 1e8
    for t in range(T0, T):
        m_na = np.isnan(out["ac_ff"][t]) & np.isfinite(out["ac_ff"][t - 1])
        if m_na.any():
            out["ac_ff"][t, m_na] = out["ac_ff"][t - 1, m_na]
    out["pac"][T0:T] = out["ac_ff"][T0 - 1 : T - 1]
    eq_hl = np.abs(hi_v[ok_p] - lo_v[ok_p]) <= np.maximum(hi_v[ok_p] * 1e-4, 1e-4)
    qf_e = np.where(np.isfinite(qf_v[ok_p]) & (qf_v[ok_p] > 0), qf_v[ok_p], 1.0 / np.maximum(qr[ok_p], 1e-6))
    is20_e = board_id[jj_p] >= 2
    lim_e = np.where(out["is_st"][ti_p, jj_p], np.where(is20_e, 0.20, 0.10), np.where(is20_e, 0.20, 0.10)).astype(np.float32)
    ref_pc = (out["pac"][ti_p, jj_p] * qf_e).astype(np.float32)
    zt_px, dt_px = _round2(ref_pc * (1.0 + lim_e)).astype(np.float32), _round2(ref_pc * (1.0 - lim_e)).astype(np.float32)
    op_ret = np.where(out["pac"][ti_p, jj_p] > 0, out["ao"][ti_p, jj_p] / out["pac"][ti_p, jj_p] - 1.0, np.nan).astype(np.float32)
    zt_e = np.isfinite(zt_px) & (cl_v[ok_p] >= zt_px - 0.005)
    dt_e = np.isfinite(dt_px) & (cl_v[ok_p] <= dt_px + 0.005)
    yz_e = eq_hl & zt_e
    ydt_e = eq_hl & (op_ret <= -lim_e + 0.0025)
    zto_e = np.isfinite(zt_px) & (op_ret >= lim_e - 0.0025)
    out["is_zt"][ti_p, jj_p], out["is_dt"][ti_p, jj_p], out["is_yizi"][ti_p, jj_p] = zt_e, dt_e, yz_e
    out["is_locked_dt"][ti_p, jj_p] = dt_e & (hi_v[ok_p] <= dt_px + 0.005)
    out["buyable_open"][ti_p, jj_p] = (~out["is_st"][ti_p, jj_p]) & (~yz_e) & (~zto_e) & np.isfinite(out["ao"][ti_p, jj_p]) & (out["ao"][ti_p, jj_p] > 0)
    out["sellable_open"][ti_p, jj_p] = (~ydt_e) & np.isfinite(out["ao"][ti_p, jj_p]) & (out["ao"][ti_p, jj_p] > 0) & np.isfinite(dt_px) & (op_ret > -lim_e + 0.0025)
    j_c3 = json.loads((ROOT / "sim-portfolio/backtests_astock/sandbox_lab/index_klines_5y_cache.json").read_text(encoding="utf-8")).get("sh000300", {})
    c3_ext = pd.Series({str(k)[:10]: float(v) for k, v in j_c3.items()}).reindex(cal[T0:]).ffill().bfill().to_numpy(np.float64)
    out["c300_c"] = np.concatenate([px["c300_c"], c3_ext])
    return out


def verify_l52_parity(df: pd.DataFrame, base52: dict[str, Any], px: dict[str, Any]) -> dict[str, Any]:
    """Assert exact L5.2 baseline parity (nDays=254, EW30=121.99x, EW80=80.28x, Act1S30=552.88x, OOS26_1S=4.85x)."""
    r = rext.evaluate_strategy_ext(
        df, base52["sc_l52"], base52["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
        tier_vec=base52["tr"], tie_vec=base52["tie"], veto_mask=base52["veto"], px=px, end_date=L52_FULL_END,
    )
    ex = core.eval_80bps_and_ex(df, base52["sc_l52"], base52["hd"], base52["tr"], base52["tie"], base52["veto"], px, L52_FULL_END)
    ew, s2, p5f, p5o = r["EW_Top1"], r["TwoSlot"]["30bps"], r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]
    got = {
        "nDays": int(ew["n_signal_days"]), "EW_FULL_30": ew["FULL_30"]["mult"], "EW_FULL_80": ex["EW80_FU"],
        "EW_FULL_120": ew["FULL_120"]["mult"], "2Slot_FULL_30": s2["FULL"]["mult"],
        "Act_1S_FULL_30": p5f["Actual_Start0"], "Act_1S_Ex3": p5f["Actual_Start0_Ex3"], "OOS26_1S_30": p5o["Actual_Start0"],
    }
    for k, exp in L52_PARITY.items():
        assert abs(got[k] - exp) < 0.02, f"L5.2 parity mismatch on {k}: expected {exp}, got {got[k]}"
    return {"parity": got, "ref_ext": r, "ex80": ex, "p5_raw": r["perturb5_raw_mults"]}


def _uni_stats(rets_pct: list[float], pfx: str) -> dict[str, Any]:
    if not rets_pct:
        return {f"{pfx}_N": 0, f"{pfx}_WR": np.nan, f"{pfx}_Mean": np.nan, f"{pfx}_Med": np.nan, f"{pfx}_Ex3": np.nan, f"{pfx}_Ex5": np.nan}
    a = np.sort(np.asarray(rets_pct, dtype=np.float64))
    return {
        f"{pfx}_N": int(len(a)),
        f"{pfx}_WR": round(float((a > 0).mean() * 100.0), 1),
        f"{pfx}_Mean": round(float(a.mean()), 2),
        f"{pfx}_Med": round(float(np.median(a)), 2),
        f"{pfx}_Ex3": round(float(a[:-3].mean()), 2) if len(a) > 3 else np.nan,
        f"{pfx}_Ex5": round(float(a[:-5].mean()), 2) if len(a) > 5 else np.nan,
    }


def eval_era_and_turnover_slices(
    top1_by_ent: dict[int, int], df: pd.DataFrame, hd: np.ndarray, px: dict[str, Any],
    mkt_map: dict[str, float], end_date: str,
) -> list[dict[str, Any]]:
    """Break down Top-1 trades (80bps) by Era (P1a/P1b/P2/26H1/26H2) & T-1 Market Turnover tiers."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    cb80, cs80 = calc_fee_rates(80.0)
    sig_ti, jj = df["sig_ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32)
    recs: list[dict[str, Any]] = []
    for et, r0 in sorted(top1_by_ent.items()):
        ds_e = str(dates[et])
        if CUTOFF_924_LO <= ds_e <= CUTOFF_924_HI or ds_e > end_date:
            continue
        ds_s = str(dates[int(sig_ti[r0])])
        m = int(jj[r0])
        _, _, net80 = ref._trace_trade_px(px, m, et, i1_cut, int(hd[r0]), float(px["ao"][et, m]), cb80, cs80)
        recs.append({"sig_date": ds_s, "ent_date": ds_e, "ret80_pct": net80 * 100.0, "mkt_yi": mkt_map.get(ds_s, 10000.0)})
    if not recs:
        return []
    rdf = pd.DataFrame(recs)
    rows: list[dict[str, Any]] = []
    for nm, lo, hi in ERA_SLICES:
        if lo > end_date:
            continue
        sub = rdf[(rdf["sig_date"] >= lo) & (rdf["sig_date"] <= min(hi, end_date))]
        rows.append({"slice_type": "ERA", "slice": nm, **_uni_stats(sub["ret80_pct"].tolist(), "S80")})
    for nm, lo_y, hi_y in TO_TIERS:
        sub = rdf[(rdf["mkt_yi"] >= lo_y) & (rdf["mkt_yi"] < hi_y)]
        rows.append({"slice_type": "TURNOVER", "slice": nm, **_uni_stats(sub["ret80_pct"].tolist(), "S80")})
    return rows


def eval_joint50_l52(
    df: pd.DataFrame, base52: dict[str, Any], px: dict[str, Any],
    perturb_fn: Any, end_date: str, n_runs: int = 50,
) -> dict[str, Any]:
    """50-run +-10% simultaneous perturbation of L5.2 core + injected parameters."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    cb30, cs30 = calc_fee_rates(30.0)
    jj, sig_ti, hd = df["j"].to_numpy(np.int32), df["sig_ti"].to_numpy(np.int32), base52["hd"]
    tr_cache: dict[tuple[int, int], tuple[int, np.ndarray, float]] = {}
    s2_cache: dict[tuple[int, int, float], tuple[int, np.ndarray, float]] = {}
    rng = np.random.default_rng(20261214)
    ew_ms, s2_ms, a1_ms, o26_ms = [], [], [], []
    for _ in range(n_runs):
        sc_pre_p, c6_p = core._build_perturbed_l5_pre(df, base52, rng)
        dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
        br = base52["br"]
        old_pb = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
        new_pb = np.where((dma20 >= -0.03 * rng.uniform(0.9, 1.1)) & (dma20 <= 0.08 * rng.uniform(0.9, 1.1)), 15.0 * rng.uniform(0.9, 1.1), 0.0)
        sc_pre_p = np.where((br == "PB") & (sc_pre_p > -1e8), sc_pre_p - old_pb + new_pb, sc_pre_p)
        sc_p = perturb_fn(sc_pre_p, c6_p, rng)
        top1, pool, *_ = ref._pick_and_sort_pool(df, sc_p, hd, None, None, -2.0, 4.5, 95.0, base52["tr"], base52["tie"], base52["veto"], i1_cut)
        dr_l: list[list[float]] = [[] for _ in range(i1_cut + 1)]
        tr30_p = {}
        for et, r0 in sorted(top1.items()):
            if CUTOFF_924_LO <= str(dates[et]) <= CUTOFF_924_HI:
                continue
            k = (r0, int(hd[r0]))
            if k not in tr_cache:
                tr_cache[k] = ref._trace_trade_px(px, int(jj[r0]), et, i1_cut, int(hd[r0]), float(px["ao"][et, int(jj[r0])]), cb30, cs30)
            ex_t, dr_t, net_t = tr_cache[k]
            tr30_p[et] = (ex_t, dr_t, net_t, int(sig_ti[r0]))
            for si, rv in enumerate(dr_t):
                if et + si <= i1_cut:
                    dr_l[et + si].append(float(rv))
        p30_a = np.array([float(np.mean(x)) if x else 0.0 for x in dr_l], dtype=np.float64)
        ew_ms.append(float(np.prod(1.0 + p30_a[i0_full:])))
        a1_ms.append(ref._replay_single_slot(tr30_p, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_full, i1_cut, 0)["mult"])
        if i0_o26 < i1_cut:
            o26_ms.append(ref._replay_single_slot(tr30_p, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_o26, i1_cut, 0)["mult"])
        s2_ms.append(rext.eval_k_slot_portfolio(px, df, pool, sig_ti, jj, hd, None, None, base52["veto"], i0_full, i1_cut, K=2, rt_bps=30.0, trace_cache=s2_cache)["FULL"]["mult"])
    return {
        "Joint50_EW_Med": round(float(np.median(ew_ms)), 2),
        "Joint50_2S_Med": round(float(np.median(s2_ms)), 2),
        "Joint50_Act1S_Med": round(float(np.median(a1_ms)), 2),
        "Joint50_Act1S_P10": round(float(np.percentile(a1_ms, 10)), 2),
        "Joint50_OOS26_Med": round(float(np.median(o26_ms)), 2) if o26_ms else np.nan,
    }


def _trace_fixed_or_l52(
    px: dict[str, Any], m: int, ent_t: int, i1_cut: int, hb: int, exit_mode: str,
    cb: float, cs: float,
) -> tuple[int, np.ndarray, float]:
    """Causal execution trace from T+1 open (`ao[ent_t, m]`) using either L5.2 trailing or fixed N-day exit."""
    px_in = float(px["ao"][ent_t, m])
    if exit_mode == "l52_trail":
        return ref._trace_trade_px(px, m, ent_t, i1_cut, hb, px_in, cb, cs)
    ht, ao, ac_ff, sell_o = px["ht"], px["ao"], px["ac_ff"], px["sellable_open"]
    target_ex = min(ent_t + hb - 1, i1_cut)
    last_ac, prev_eq = px_in, 1.0
    d_list: list[float] = []
    ex_t, ex_px = i1_cut, px_in
    for d in range(ent_t, i1_cut + 1):
        if d >= target_ex and d > ent_t and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break
        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + cb))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq
        if d == i1_cut or (d >= target_ex and exit_mode == "close_n"):
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = d
            break
    net_r = float((ex_px * (1.0 - cs)) / (px_in * (1.0 + cb)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r


def eval_standalone_d15(
    cands_df: pd.DataFrame, px: dict[str, Any], mkt_map: dict[str, float],
    hb: int = 10, exit_mode: str = "l52_trail", top_k_per_day: int = 1,
    end_date: str = LIVE_FULL_END, label: str = "TRACK_B",
) -> dict[str, Any]:
    """Full D15 evaluation on standalone candidate pool (sig_ti, j, score) strictly <= end_date."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    i0_dev = i0_full
    i1_dev = int(np.searchsorted(dates, DEV_END, side="right")) - 1
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    i0_26h2 = int(np.searchsorted(dates, "2026-07-01", side="left"))
    fees = {b: calc_fee_rates(b) for b in (30.0, 80.0, 120.0)}

    sub = cands_df[(cands_df["sig_date"] <= end_date) & (cands_df["ent_ti"] < i1_cut)].copy()
    sub = sub[~((sub["ent_date"] >= CUTOFF_924_LO) & (sub["ent_date"] <= CUTOFF_924_HI))]
    sub = sub.sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)

    Tw = i1_cut + 1
    day_r = {b: [[] for _ in range(Tw)] for b in (30.0, 80.0, 120.0)}
    tr_1s = {b: {} for b in (30.0, 80.0, 120.0)}
    ew_recs: list[dict[str, Any]] = []
    pool_by_ent: dict[int, list[tuple[int, int, int]]] = {}
    for et, grp in sub.groupby("ent_ti", sort=True):
        et_i = int(et)
        rows = [(int(r.sig_ti), int(r.j), int(r.hb) if "hb" in grp.columns else hb) for r in grp.itertuples(index=False)]
        pool_by_ent[et_i] = rows
        picked = rows[:top_k_per_day]
        for rk_i, (sti, m_j, h_i) in enumerate(picked):
            for b in (30.0, 80.0, 120.0):
                cb, cs = fees[b]
                ex_t, dr_t, net_t = _trace_fixed_or_l52(px, m_j, et_i, i1_cut, h_i, exit_mode, cb, cs)
                if rk_i == 0:
                    tr_1s[b][et_i] = (ex_t, dr_t, net_t, sti)
                for si, rv in enumerate(dr_t):
                    if et_i + si <= i1_cut:
                        day_r[b][et_i + si].append(float(rv))
                if b == 80.0 and rk_i == 0:
                    sd = str(dates[sti])
                    ew_recs.append({
                        "sig_date": sd, "entry_date": str(dates[et_i]),
                        "exit_date": str(dates[min(ex_t, i1_cut)]),
                        "ret80": net_t, "mkt_yi": mkt_map.get(sd, 10000.0),
                    })


    ew_df = pd.DataFrame(ew_recs)
    hf = np.array([1.0 if x else 0.0 for x in day_r[80.0]], dtype=np.float64)
    p30 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[30.0]], dtype=np.float64)
    p80 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[80.0]], dtype=np.float64)
    p120 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[120.0]], dtype=np.float64)
    ew_df_in = ew_df.assign(ret=ew_df["ret80"]) if not ew_df.empty else ew_df

    out: dict[str, Any] = {"label": label, "nDays": len(ew_recs), "exit": f"{exit_mode}_{hb}d", "top_k": top_k_per_day}
    for wn, lo, hi in [("DEV25", IS_LO, DEV_END), ("OOS26", "2026-01-01", end_date), ("26H1", "2026-01-01", "2026-06-30"), ("26H2", "2026-07-01", end_date), ("FULL", IS_LO, end_date)]:
        if lo > end_date:
            continue
        m30 = ref._slice_metrics(dates[:Tw], p30, hf, c300[:Tw], ew_df_in, lo, hi)
        m80 = ref._slice_metrics(dates[:Tw], p80, hf, c300[:Tw], ew_df_in, lo, hi)
        m120 = ref._slice_metrics(dates[:Tw], p120, hf, c300[:Tw], ew_df_in, lo, hi)
        out[f"EW30_{wn}"] = m30["mult"]
        out[f"EW80_{wn}"] = m80["mult"]
        out[f"EW120_{wn}"] = m120["mult"]
        out[f"EW80_Ex300_{wn}"] = m80["ex300_pct"]
        out[f"EW80_MDD_{wn}"] = m80["mdd_pct"]

    if not ew_df.empty:
        r80_pct = (ew_df["ret80"].to_numpy(np.float64) * 100.0)
        out.update(_uni_stats(r80_pct.tolist(), "ALL80"))
        out["ALL80_Ex5_mult"] = round(float(np.prod(np.sort(1.0 + ew_df["ret80"].to_numpy(np.float64))[:-5])), 2) if len(ew_df) > 5 else np.nan
        for nm, lo, hi in ERA_SLICES:
            if lo > end_date:
                continue
            s = ew_df[(ew_df["sig_date"] >= lo) & (ew_df["sig_date"] <= min(hi, end_date))]
            st = _uni_stats((s["ret80"].to_numpy(np.float64) * 100.0).tolist(), nm)
            out[f"{nm}_N"] = st[f"{nm}_N"]
            out[f"{nm}_WR"] = st[f"{nm}_WR"]
            out[f"{nm}_Mean80"] = st[f"{nm}_Mean"]
            out[f"{nm}_Med80"] = st[f"{nm}_Med"]
        for nm, lo_y, hi_y in TO_TIERS:
            s = ew_df[(ew_df["mkt_yi"] >= lo_y) & (ew_df["mkt_yi"] < hi_y)]
            st = _uni_stats((s["ret80"].to_numpy(np.float64) * 100.0).tolist(), nm)
            out[f"TO_{nm}_N"] = st[f"{nm}_N"]
            out[f"TO_{nm}_WR"] = st[f"{nm}_WR"]
            out[f"TO_{nm}_Mean80"] = st[f"{nm}_Mean"]
            out[f"TO_{nm}_Med80"] = st[f"{nm}_Med"]

    for wn, a_i0, a_i1 in [("DEV25", i0_dev, min(i1_dev, i1_cut)), ("OOS26", i0_o26, i1_cut), ("26H2", i0_26h2, i1_cut), ("FULL", i0_full, i1_cut)]:
        if a_i0 >= a_i1:
            continue
        s1_80 = ref._replay_single_slot(tr_1s[80.0], dates[:Tw], c300[:Tw], a_i0, a_i1, 0)
        s1_120 = ref._replay_single_slot(tr_1s[120.0], dates[:Tw], c300[:Tw], a_i0, a_i1, 0)
        out[f"Act1S80_{wn}"] = s1_80["mult"]
        out[f"Act1S120_{wn}"] = s1_120["mult"]
        out[f"Act1S80_Ex3_{wn}"] = s1_80["ex3_mult"]
        out[f"Act1S80_Ex300_{wn}"] = s1_80["ex300_pct"]
        out[f"Act1S80_WR_{wn}"] = s1_80["wr_pct"]
        out[f"Act1S80_MDD_{wn}"] = s1_80["mdd_pct"]
    mc_full, _ = rext.eval_mc50_perturb5_window(tr_1s[80.0], dates[:Tw], c300[:Tw], i0_full, i1_cut, 0.05, 50, 42, None)
    out["MC50_80_Med"] = mc_full["Perturb5_Med"]
    out["MC50_80_P10"] = mc_full["Perturb5_P10"]
    out["_tr80"] = tr_1s[80.0]
    out["_p80"] = p80
    out["_pool"] = pool_by_ent
    return out


def eval_combined_l52_plus_trackb(
    df_l52: pd.DataFrame, base52: dict[str, Any], sc_l52_use: np.ndarray,
    cands_b: pd.DataFrame, px: dict[str, Any], mkt_map: dict[str, float],
    hb_b: int = 10, exit_mode_b: str = "l52_trail", dormant_days: int = 0,
    end_date: str = L52_FULL_END, label: str = "COMB_L52_PLUS_TB",
) -> dict[str, Any]:
    """Simulate causal 1-Slot & 2-Slot portfolio: L5.2 Core priority + Track B filler on L5.2 empty/dormant days."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    i0_dev = i0_full
    i1_dev = int(np.searchsorted(dates, DEV_END, side="right")) - 1
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    i0_26h2 = int(np.searchsorted(dates, "2026-07-01", side="left"))
    fees = {b: calc_fee_rates(b) for b in (30.0, 80.0, 120.0)}

    top1_a, pool_a, sig_ti_a, _, _, hd_a, jj_a = ref._pick_and_sort_pool(
        df_l52, sc_l52_use, base52["hd"], None, None, -2.0, 4.5, 95.0,
        base52["tr"], base52["tie"], base52["veto"], i1_cut,
    )
    sgpb_mask = (base52["br"] == "SG") | (base52["br"] == "PB")
    sgpb_ets = {et for et, r0 in top1_a.items() if sgpb_mask[r0]}

    sub_b = cands_b[(cands_b["sig_date"] <= end_date) & (cands_b["ent_ti"] < i1_cut)].copy()
    sub_b = sub_b[~((sub_b["ent_date"] >= CUTOFF_924_LO) & (sub_b["ent_date"] <= CUTOFF_924_HI))]
    sub_b = sub_b.sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True])
    top1_b = {int(et): (int(g.iloc[0]["sig_ti"]), int(g.iloc[0]["j"])) for et, g in sub_b.groupby("ent_ti", sort=True)}

    tr_comb: dict[float, dict[int, tuple[int, np.ndarray, float, int]]] = {b: {} for b in (30.0, 80.0, 120.0)}
    src_map: dict[int, str] = {}
    last_a_et, last_sgpb_et = -999, -999
    for et in range(i0_full, i1_cut):
        ds_e = str(dates[et])
        if CUTOFF_924_LO <= ds_e <= CUTOFF_924_HI:
            continue
        if et in top1_a:
            last_a_et = et
            if et in sgpb_ets:
                last_sgpb_et = et
            r0 = top1_a[et]
            m, h_i, sti = int(jj_a[r0]), int(hd_a[r0]), int(sig_ti_a[r0])
            for b in (30.0, 80.0, 120.0):
                cb, cs = fees[b]
                ex_t, dr_t, net_t = ref._trace_trade_px(px, m, et, i1_cut, h_i, float(px["ao"][et, m]), cb, cs)
                tr_comb[b][et] = (ex_t, dr_t, net_t, sti)
            src_map[et] = "L52"
        elif et in top1_b:
            gap_ok = (et - last_a_et >= dormant_days) if dormant_days > 0 else True
            if not gap_ok:
                continue
            sti, m = top1_b[et]
            for b in (30.0, 80.0, 120.0):
                cb, cs = fees[b]
                ex_t, dr_t, net_t = _trace_fixed_or_l52(px, m, et, i1_cut, hb_b, exit_mode_b, cb, cs)
                tr_comb[b][et] = (ex_t, dr_t, net_t, sti)
            src_map[et] = "TB"

    Tw = i1_cut + 1
    out: dict[str, Any] = {"label": label, "dormant_days": dormant_days, "n_L52_days": sum(1 for v in src_map.values() if v == "L52"), "n_TB_days": sum(1 for v in src_map.values() if v == "TB")}
    for wn, a_i0, a_i1 in [("DEV25", i0_dev, i1_dev), ("OOS26", i0_o26, i1_cut), ("26H1", i0_o26, i0_26h2 - 1), ("26H2", i0_26h2, i1_cut), ("FULL", i0_full, i1_cut)]:
        s1_30 = ref._replay_single_slot(tr_comb[30.0], dates[:Tw], c300[:Tw], a_i0, a_i1, 0)
        s1_80 = ref._replay_single_slot(tr_comb[80.0], dates[:Tw], c300[:Tw], a_i0, a_i1, 0)
        s1_120 = ref._replay_single_slot(tr_comb[120.0], dates[:Tw], c300[:Tw], a_i0, a_i1, 0)
        out[f"1S30_{wn}"] = s1_30["mult"]
        out[f"1S80_{wn}"] = s1_80["mult"]
        out[f"1S120_{wn}"] = s1_120["mult"]
        out[f"1S80_Ex3_{wn}"] = s1_80["ex3_mult"]
        out[f"1S80_MDD_{wn}"] = s1_80["mdd_pct"]
        out[f"1S80_Ex300_{wn}"] = s1_80["ex300_pct"]
        out[f"1S80_WR_{wn}"] = s1_80["wr_pct"]
        out[f"1S80_N_{wn}"] = s1_80["n"]
    mc80, _ = rext.eval_mc50_perturb5_window(tr_comb[80.0], dates[:Tw], c300[:Tw], i0_full, i1_cut, 0.05, 50, 42, None)
    out["MC50_80_Med"] = mc80["Perturb5_Med"]
    out["MC50_80_P10"] = mc80["Perturb5_P10"]
    return out




def load_pit_upstream(cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load strictly-PIT Wave-Elo, Anti-White-Horse, and Daily L2 Ignition tables <= cutoff."""
    elo_cols = [
        "as_of_date", "snapshot_type", "code6", "l1_id", "l2_id", "stock_ml_rank",
        "core_tier", "total_score", "raw_elo", "wave_elo_score", "wave_elo_rank_in_l2",
        "wave_elo_pct_in_l2", "lead_cnt", "miss_streak", "fatigue_stage", "defected_flag",
    ]
    elo = pd.read_parquet(RD064_DIR / "stock_wave_elo_pit_5y.parquet", columns=elo_cols, filters=[("as_of_date", "<=", cutoff)])
    elo["as_of_date"] = elo["as_of_date"].astype(str).str[:10]
    elo["code6"] = elo["code6"].astype(str).str.zfill(6)
    elo = elo[(elo["as_of_date"] <= cutoff) & (~elo["code6"].map(_is_bj))].copy()

    awh_cols = [
        "date", "code6", "is_delisted", "is_st", "is_financial", "float_mv_yi",
        "fund_full_cnt", "amt_yi", "zt_cnt_60d", "real_turn_20d", "dd120",
        "archetype_tag", "anti_whitehorse_youzi_score",
    ]
    awh = pd.read_parquet(RD064_DIR / "anti_whitehorse_score_pit_5y.parquet", columns=awh_cols, filters=[("date", "<=", cutoff)])
    awh["date"] = awh["date"].astype(str).str[:10]
    awh["code6"] = awh["code6"].astype(str).str.zfill(6)
    awh = awh[(awh["date"] <= cutoff) & (~awh["code6"].map(_is_bj))].copy()

    ign = pd.read_parquet(RD064_DIR / "daily_l2_ignition_5y_pit.parquet", filters=[("trade_date", "<=", cutoff)])
    ign["trade_date"] = ign["trade_date"].astype(str).str[:10]
    ign["as_of_date"] = ign["as_of_date"].astype(str).str[:10]
    ign = ign[ign["trade_date"] <= cutoff].copy()
    return elo, awh, ign


def build_track_a_features(
    df_l52: pd.DataFrame, elo_df: pd.DataFrame, awh_df: pd.DataFrame, mkt_map: dict[str, float],
) -> dict[str, np.ndarray]:
    """Attach strictly-PIT Wave-Elo & Anti-White-Horse arrays aligned 1-to-1 with df_l52 rows."""
    n = len(df_l52)
    base_idx = pd.DataFrame({"_row": np.arange(n, dtype=np.int32), "date": df_l52["date"].astype(str).to_numpy(), "code6": df_l52["code6"].astype(str).str.zfill(6).to_numpy()})
    base_idx["sig_dt"] = pd.to_datetime(base_idx["date"])

    e1 = elo_df[elo_df["stock_ml_rank"] == 1].copy()
    e1["as_dt"] = pd.to_datetime(e1["as_of_date"])
    e1 = e1.sort_values(["as_dt", "code6", "snapshot_type"], kind="mergesort").drop_duplicates(["as_dt", "code6"], keep="last")
    m_elo = pd.merge_asof(
        base_idx.sort_values(["sig_dt", "code6"], kind="mergesort"),
        e1[["as_dt", "code6", "core_tier", "total_score", "wave_elo_score", "wave_elo_pct_in_l2", "lead_cnt", "miss_streak", "defected_flag"]].sort_values(["as_dt", "code6"], kind="mergesort"),
        left_on="sig_dt", right_on="as_dt", by="code6", direction="backward",
    ).sort_values("_row", kind="mergesort").reset_index(drop=True)

    m_awh = base_idx[["_row", "date", "code6"]].merge(
        awh_df[["date", "code6", "archetype_tag", "anti_whitehorse_youzi_score", "real_turn_20d", "dd120", "fund_full_cnt", "float_mv_yi"]].drop_duplicates(["date", "code6"]),
        on=["date", "code6"], how="left",
    ).sort_values("_row", kind="mergesort").reset_index(drop=True)

    w_elo = pd.to_numeric(m_elo["wave_elo_score"], errors="coerce").fillna(1000.0).to_numpy(np.float64)
    elo_pct = pd.to_numeric(m_elo["wave_elo_pct_in_l2"], errors="coerce").fillna(0.5).to_numpy(np.float64)
    lead_c = pd.to_numeric(m_elo["lead_cnt"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    miss_s = pd.to_numeric(m_elo["miss_streak"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    defect = m_elo["defected_flag"].fillna(False).to_numpy(bool)
    tier = m_elo["core_tier"].fillna("无归属").astype(str).to_numpy()
    is_t12 = np.isin(tier, ["T1_双硬核核心", "T2_中军与新切活票"])

    awh_sc = pd.to_numeric(m_awh["anti_whitehorse_youzi_score"], errors="coerce").fillna(50.0).to_numpy(np.float64)
    arch = m_awh["archetype_tag"].fillna("").astype(str).to_numpy()
    rt20 = pd.to_numeric(m_awh["real_turn_20d"], errors="coerce").fillna(pd.to_numeric(df_l52["real_turn_20d"], errors="coerce")).fillna(5.0).to_numpy(np.float64)
    dd120 = pd.to_numeric(m_awh["dd120"], errors="coerce").fillna(pd.to_numeric(df_l52["dd120"], errors="coerce")).fillna(-15.0).to_numpy(np.float64)
    ff = pd.to_numeric(df_l52["fund_full_cnt"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    mv = pd.to_numeric(df_l52["float_mv_yi"], errors="coerce").fillna(50.0).to_numpy(np.float64)
    mkt = pd.Series(base_idx["date"]).map(mkt_map).fillna(10000.0).to_numpy(np.float64)
    rtr = pd.to_numeric(df_l52["real_turn_ratio"], errors="coerce").fillna(1.0).to_numpy(np.float64)

    u_elo = exp_lib._pwl(w_elo, [960.0, 1000.0, 1060.0, 1140.0], [-0.5, 0.0, 0.6, 1.0], 1000.0)
    u_awh = exp_lib._pwl(awh_sc, [35.0, 52.0, 68.0, 82.0], [-0.8, 0.0, 0.6, 1.0], 50.0)
    u_comp = 0.55 * u_elo + 0.45 * u_awh
    return {
        "w_elo": w_elo, "elo_pct": elo_pct, "lead_c": lead_c, "miss_s": miss_s, "defect": defect,
        "is_t12": is_t12, "awh_sc": awh_sc, "arch": arch, "rt20": rt20, "dd120": dd120,
        "ff": ff, "mv": mv, "mkt": mkt, "rtr": rtr, "u_elo": u_elo, "u_awh": u_awh, "u_comp": u_comp,
        "is_wh": (ff >= 300.0) | (arch == "A_公募重仓老白马"),
        "is_b1": (arch == "B_游资中腰活龙") & (rt20 <= 12.0) & (dd120 <= -10.0),
        "is_b2": (arch == "B_游资中腰活龙") & ((rt20 > 12.0) | (dd120 > -10.0)),
    }


def _sp_a(out: list[dict[str, Any]], grp: str, nm: str, br: str, md: str, sw: str, pval: float, delta_fn=None, veto_fn=None) -> None:
    out.append({"group": grp, "name": nm, "branch": br, "mode": md, "switch": sw, "pval": pval, "delta_fn": delta_fn, "veto_fn": veto_fn})


def build_track_a_specs() -> list[dict[str, Any]]:
    """Track A experiment matrix: Soft Rerank, Absence/Fatigue/Defection Demotion, White-Horse Crowding, Non-Bumping Guards."""
    specs: list[dict[str, Any]] = []
    regimes = [("ALL", 0.0, 1e12), ("GE13T", 13000.0, 1e12), ("13_20T", 13000.0, 20000.0), ("GE17T", 17000.0, 1e12), ("GE20T", 20000.0, 1e12)]

    # 1. Soft Re-ranking & Score Tilts (Wave-Elo, Anti-White-Horse, Unified Composite)
    for sw, lo_y, hi_y in [("ALL", 0.0, 1e12), ("GE13T", 13000.0, 1e12), ("13_20T", 13000.0, 20000.0)]:
        for w in (4.0, 8.0):
            for md in ("rerank_only", "passed_unclamp"):
                for br in ("ALL", "NONPOL"):
                    _sp_a(specs, "A1_SOFT", f"{md[:2].upper()}_ELO_W{int(w)}_{sw}_{br}", br, md, sw, w,
                          delta_fn=lambda f, ws, ts, l=lo_y, h=hi_y, w0=w: np.where((f["mkt"] >= l * ts) & (f["mkt"] < h), f["u_elo"] * (w0 * ws), 0.0))
                    _sp_a(specs, "A1_SOFT", f"{md[:2].upper()}_AWH_W{int(w)}_{sw}_{br}", br, md, sw, w,
                          delta_fn=lambda f, ws, ts, l=lo_y, h=hi_y, w0=w: np.where((f["mkt"] >= l * ts) & (f["mkt"] < h), f["u_awh"] * (w0 * ws), 0.0))
                    _sp_a(specs, "A1_SOFT", f"{md[:2].upper()}_COMP_W{int(w)}_{sw}_{br}", br, md, sw, w,
                          delta_fn=lambda f, ws, ts, l=lo_y, h=hi_y, w0=w: np.where((f["mkt"] >= l * ts) & (f["mkt"] < h), f["u_comp"] * (w0 * ws), 0.0))

    # 2. Demoting Fatigued / Absent / Defected Leaders (Testing miss>=2 vs lead>=4 vs defected)
    for sw, lo_y, hi_y in regimes:
        for br in ("ALL", "NONPOL"):
            _sp_a(specs, "A2_DEMOTE", f"NB_MISS2_{sw}_{br}", br, "non_bumping", sw, lo_y,
                  veto_fn=lambda f, ts, l=lo_y, h=hi_y: (f["mkt"] >= l * ts) & (f["mkt"] < h) & (f["miss_s"] >= 2.0))
            _sp_a(specs, "A2_DEMOTE", f"NB_MISS2_DEF_{sw}_{br}", br, "non_bumping", sw, lo_y,
                  veto_fn=lambda f, ts, l=lo_y, h=hi_y: (f["mkt"] >= l * ts) & (f["mkt"] < h) & ((f["miss_s"] >= 2.0) | f["defect"]))
            _sp_a(specs, "A2_DEMOTE", f"NB_LEAD4_ACT_{sw}_{br}", br, "non_bumping", sw, lo_y,
                  veto_fn=lambda f, ts, l=lo_y, h=hi_y: (f["mkt"] >= l * ts) & (f["mkt"] < h) & (f["lead_c"] >= 4.0) & (f["miss_s"] == 0.0))
        for w in (-4.0, -8.0):
            _sp_a(specs, "A2_DEMOTE", f"SOFT_MISS2_W{int(abs(w))}_{sw}_ALL", "ALL", "passed_unclamp", sw, w,
                  delta_fn=lambda f, ws, ts, l=lo_y, h=hi_y, w0=w: np.where((f["mkt"] >= l * ts) & (f["mkt"] < h) & (f["miss_s"] >= 2.0), w0 * ws, 0.0))
            _sp_a(specs, "A2_DEMOTE", f"SOFT_DEF_W{int(abs(w))}_{sw}_ALL", "ALL", "passed_unclamp", sw, w,
                  delta_fn=lambda f, ws, ts, l=lo_y, h=hi_y, w0=w: np.where((f["mkt"] >= l * ts) & (f["mkt"] < h) & f["defect"], w0 * ws, 0.0))

    # 3. White-Horse Crowding & Healthy B1 Routing (with 13_20T Regime-Aware Switch vs GE17T / GE20T)
    for sw, lo_y, hi_y in regimes:
        for br in ("ALL", "NONPOL"):
            _sp_a(specs, "A3_WH_GUARD", f"NB_FF300_{sw}_{br}", br, "non_bumping", sw, lo_y,
                  veto_fn=lambda f, ts, l=lo_y, h=hi_y: (f["mkt"] >= l * ts) & (f["mkt"] < h) & (f["ff"] >= 300.0 * ts))
            _sp_a(specs, "A3_WH_GUARD", f"NB_WH_OR_MISS2_{sw}_{br}", br, "non_bumping", sw, lo_y,
                  veto_fn=lambda f, ts, l=lo_y, h=hi_y: (f["mkt"] >= l * ts) & (f["mkt"] < h) & ((f["ff"] >= 300.0 * ts) | (f["miss_s"] >= 2.0)))
            _sp_a(specs, "A3_WH_GUARD", f"NB_LOW_AWH45_{sw}_{br}", br, "non_bumping", sw, lo_y,
                  veto_fn=lambda f, ts, l=lo_y, h=hi_y: (f["mkt"] >= l * ts) & (f["mkt"] < h) & (f["awh_sc"] < 45.0 * ts))
            _sp_a(specs, "A3_WH_GUARD", f"NB_B2HOT_OR_MISS2_{sw}_{br}", br, "non_bumping", sw, lo_y,
                  veto_fn=lambda f, ts, l=lo_y, h=hi_y: (f["mkt"] >= l * ts) & (f["mkt"] < h) & (f["is_b2"] | (f["miss_s"] >= 2.0)))
    # 4. Regime-Aware Unified Bundles (13_20T prefers Youzi Mid-Cap + Elo; >=20T keeps WH but guards miss2/def/churn)
    _sp_a(specs, "A4_UNIFIED", "BND_REGIME_AWH_ELO_NB", "NONPOL", "non_bumping", "REGIME", 13000.0,
          veto_fn=lambda f, ts: ((f["mkt"] >= 13000.0 * ts) & (f["mkt"] < 20000.0) & (f["ff"] >= 300.0 * ts)) | ((f["mkt"] >= 13000.0 * ts) & ((f["miss_s"] >= 2.0) | f["defect"])))
    _sp_a(specs, "A4_UNIFIED", "BND_COMP8_RR_PLUS_NB_REGIME", "ALL", "passed_unclamp", "REGIME", 8.0,
          delta_fn=lambda f, ws, ts: np.where(f["mkt"] >= 13000.0 * ts, f["u_comp"] * (8.0 * ws) + np.where(f["miss_s"] >= 2.0, -6.0 * ws, 0.0), 0.0))
    _sp_a(specs, "A4_UNIFIED", "BND_B1_PLUS_MISS2_NB_13T", "NONPOL", "non_bumping", "GE13T", 13000.0,
          veto_fn=lambda f, ts: (f["mkt"] >= 13000.0 * ts) & ((f["miss_s"] >= 2.0) | f["defect"] | ((f["mkt"] < 20000.0) & (f["ff"] >= 300.0 * ts))))
    return specs


def build_track_b_universe(
    cutoff: str, px: dict[str, Any], elo: pd.DataFrame, awh: pd.DataFrame, ign: pd.DataFrame, mkt_map: dict[str, float],
) -> pd.DataFrame:
    """Build strictly-PIT Track B candidate pool on full 5Y (active+delisted, 0 .BJ, excl T+1 yizi, incl zhaban)."""
    ign_sub = ign[
        (ign["member_cnt"] >= 8)
        & ((ign["daily_l2_r1_rank"] <= 8) | (ign["daily_l2_ex5_rank"] <= 8) | (ign["daily_l2_zt_cnt"] >= 2))
    ].copy()
    eom_mem = elo[(elo["snapshot_type"] == "eom") & (elo["stock_ml_rank"] <= 2)][
        ["as_of_date", "l2_id", "code6", "stock_ml_rank", "core_tier", "total_score"]
    ].drop_duplicates(["as_of_date", "l2_id", "code6"])

    cand = ign_sub.merge(eom_mem, on=["as_of_date", "l2_id"], how="inner")
    cand["trade_dt"] = pd.to_datetime(cand["trade_date"])

    elo_upd = elo[["as_of_date", "snapshot_type", "code6", "l2_id", "wave_elo_score", "wave_elo_pct_in_l2", "wave_elo_rank_in_l2", "lead_cnt", "miss_streak", "defected_flag"]].copy()
    elo_upd["as_dt"] = pd.to_datetime(elo_upd["as_of_date"])
    elo_upd = elo_upd.sort_values(["as_dt", "code6", "l2_id", "snapshot_type"], kind="mergesort").drop_duplicates(["as_dt", "code6", "l2_id"], keep="last")
    cand = pd.merge_asof(
        cand.sort_values(["trade_dt", "code6", "l2_id"], kind="mergesort"),
        elo_upd[["as_dt", "code6", "l2_id", "wave_elo_score", "wave_elo_pct_in_l2", "wave_elo_rank_in_l2", "lead_cnt", "miss_streak", "defected_flag"]].sort_values(["as_dt", "code6", "l2_id"], kind="mergesort"),
        left_on="trade_dt", right_on="as_dt", by=["code6", "l2_id"], direction="backward",
    )

    cand = cand.merge(
        awh.rename(columns={"date": "trade_date"}).drop_duplicates(["trade_date", "code6"]),
        on=["trade_date", "code6"], how="inner",
    )
    cand = cand[(~cand["is_st"].fillna(False)) & (~cand["is_financial"].fillna(False))].copy()

    sf = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "ret", "dist_ma20", "reg_risk_10d", "tox_90d", "is_zt", "is_yizi", "lhb_lasa_buy_pct"],
        filters=[("date", "<=", cutoff)],
    )
    sf["trade_date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    sf = sf[(sf["trade_date"] <= cutoff) & (~sf["code6"].map(_is_bj))].drop(columns=["date"]).drop_duplicates(["trade_date", "code6"])
    cand = cand.merge(sf, on=["trade_date", "code6"], how="left")

    d2i, c2m = px["d2i"], px["c2m"]
    cand["sig_ti"] = cand["trade_date"].map(d2i).fillna(-1).astype(np.int32)
    cand["ent_ti"] = cand["sig_ti"] + 1
    cand["j"] = cand["code6"].map(c2m).fillna(-1).astype(np.int32)
    cand = cand[(cand["sig_ti"] >= 0) & (cand["ent_ti"] < int(px["T"])) & (cand["j"] >= 0)].copy()

    et_a = cand["ent_ti"].to_numpy(np.int32)
    jj_a = cand["j"].to_numpy(np.int32)
    buy_ok = px["buyable_open"][et_a, jj_a]
    ao_v = px["ao"][et_a, jj_a].astype(np.float64)
    pac_v = px["pac"][et_a, jj_a].astype(np.float64)
    gap_pct = np.where((pac_v > 0) & np.isfinite(ao_v), (ao_v / pac_v - 1.0) * 100.0, 99.0)
    cand["buyable_open"] = buy_ok
    cand["t1_open_gap_pct"] = gap_pct
    cand["sig_date"] = cand["trade_date"]
    cand["ent_date"] = px["dates"][et_a]
    cand["mkt_yi"] = cand["sig_date"].map(mkt_map).fillna(10000.0).to_numpy(np.float64)
    return cand[cand["buyable_open"] & (cand["reg_risk_10d"].fillna(0) == 0) & (cand["tox_90d"].fillna(0) == 0)].reset_index(drop=True)


def score_track_b_variant(
    cand: pd.DataFrame, ign_mode: str, rank_mode: str, mkt_lo: float, mkt_hi: float,
    gap_lo: float = -2.5, gap_hi: float = 5.0, min_amt_yi: float = 4.0,
) -> pd.DataFrame:
    """Filter and score strictly-PIT Track B candidates (zero lookahead)."""
    m = (
        (cand["mkt_yi"] >= mkt_lo) & (cand["mkt_yi"] < mkt_hi)
        & (cand["amt_yi"].fillna(0.0) >= min_amt_yi)
        & (cand["t1_open_gap_pct"] >= gap_lo) & (cand["t1_open_gap_pct"] <= gap_hi)
        & (cand["is_yizi"].fillna(0) == 0)
    )
    if ign_mode == "IGN_TOP3":
        m &= (cand["daily_l2_r1_rank"] <= 3) & (cand["daily_l2_ex1"] >= 0.015) & (cand["daily_l2_amt_surge"].fillna(0) >= 1.20) & (cand["daily_l2_breadth_up"] >= 0.65)
    elif ign_mode == "IGN_EARLY":
        m &= (cand["daily_l2_r5_rank"] <= 5) & (cand["daily_l2_ex5"] >= 0.025) & (cand["daily_l2_ex1"] >= 0.010) & (cand["daily_l2_amt_surge"].fillna(0) >= 1.15) & (cand["daily_l2_breadth_up"] >= 0.60)
    elif ign_mode == "IGN_HOT_PB":
        m &= (cand["daily_l2_ex5_rank"] <= 6) & (cand["daily_l2_ex5"] >= 0.030) & (cand["ret"].fillna(0).between(-0.035, 0.045)) & (cand["dist_ma20"].fillna(0).between(-0.03, 0.12)) & (cand["is_zt"].fillna(0) == 0)
    elif ign_mode == "IGN_ZT_RES":
        m &= (cand["daily_l2_zt_cnt"] >= 2) & (cand["daily_l2_r1_rank"] <= 5) & (cand["daily_l2_ex1"] >= 0.012) & (cand["daily_l2_breadth_up"] >= 0.62)

    sub = cand[m].copy()
    if sub.empty:
        return sub

    elo_pct = sub["wave_elo_pct_in_l2"].fillna(0.5).to_numpy(np.float64)
    lead_c = sub["lead_cnt"].fillna(0).to_numpy(np.float64)
    miss_s = sub["miss_streak"].fillna(0).to_numpy(np.float64)
    defect = sub["defected_flag"].fillna(False).to_numpy(bool)
    awh = sub["anti_whitehorse_youzi_score"].fillna(50.0).to_numpy(np.float64) / 100.0
    is_t12 = sub["core_tier"].isin(["T1_双硬核核心", "T2_中军与新切活票"]).to_numpy(np.float64)
    tot = sub["total_score"].fillna(25.0).to_numpy(np.float64) / 100.0
    rt20 = sub["real_turn_20d"].fillna(5.0).to_numpy(np.float64)
    dd120 = sub["dd120"].fillna(-15.0).to_numpy(np.float64)
    ff = sub["fund_full_cnt"].fillna(0.0).to_numpy(np.float64)
    mkt_v = sub["mkt_yi"].to_numpy(np.float64)
    ign_boost = np.clip(sub["daily_l2_ex1"].fillna(0.0).to_numpy(np.float64) * 5.0, 0.0, 0.25)

    elo_adj = elo_pct + np.where((lead_c >= 1) & (miss_s == 0), 0.15, 0.0) - np.where(miss_s >= 2, 0.45, 0.0) - np.where(defect, 0.25, 0.0)
    if rank_mode == "STATIC_TOT":
        sc = tot + 0.10 * is_t12 + ign_boost
    elif rank_mode == "ELO_ONLY":
        sc = elo_adj + 0.15 * is_t12 + ign_boost
    elif rank_mode == "AWH_ONLY":
        sc = awh + 0.15 * is_t12 + ign_boost
    elif rank_mode == "FS_HEALTHY_B1":
        keep = (miss_s < 2) & (~defect) & (rt20 <= 12.0) & (dd120 <= -10.0) & (sub["is_t12_ok"] if "is_t12_ok" in sub else (is_t12 > 0.5))
        sub = sub[keep].copy()
        if sub.empty:
            return sub
        idx_k = np.flatnonzero(keep)
        sc = 0.45 * elo_adj[idx_k] + 0.40 * awh[idx_k] + 0.15 * is_t12[idx_k] + ign_boost[idx_k]
    elif rank_mode == "FS_REGIME":
        keep = (miss_s < 2) & (~defect) & (is_t12 > 0.5) & ((mkt_v >= 20000.0) | ((ff < 250.0) & (rt20 <= 12.0)))
        sub = sub[keep].copy()
        if sub.empty:
            return sub
        idx_k = np.flatnonzero(keep)
        w_awh = np.where(mkt_v[idx_k] >= 20000.0, 0.15, 0.45)
        w_elo = np.where(mkt_v[idx_k] >= 20000.0, 0.65, 0.40)
        sc = w_elo * elo_adj[idx_k] + w_awh * awh[idx_k] + 0.15 * is_t12[idx_k] + ign_boost[idx_k]
    else:  # FS_COMP
        sc = 0.45 * elo_adj + 0.40 * awh + 0.15 * is_t12 + ign_boost

    sub["score"] = sc
    return sub.sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True]).drop_duplicates(["ent_ti", "code6"], keep="first").reset_index(drop=True)


def run_track_a_full(
    df_all: pd.DataFrame, elo: pd.DataFrame, awh: pd.DataFrame, mkt_map: dict[str, float],
    out_dir: Path, end_date: str = L52_FULL_END,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Track A: DEV25 screen -> freeze winners -> single 2026 OOS unbox + Joint50 + 1.1T..2.2T smooth plateau."""
    df_dev = df_all[df_all["date"].astype(str) <= DEV_END].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    px_dev = load_full_px_up_to(DEV_END)
    b52_dev = exp_lib.build_exact_l52_base(df_dev, px_dev, DEV_END)
    fv_dev = build_track_a_features(df_dev, elo[elo["as_of_date"] <= DEV_END], awh[awh["date"] <= DEV_END], mkt_map)
    ev = core.Dev25Evaluator(df_dev, {**b52_dev, "sc_l51": b52_dev["sc_l52"]}, px_dev)
    b_d = {k: v for k, v in ev.base_res.items() if not k.startswith("_")}

    dev_rows: list[dict[str, Any]] = [{"group": "BASE", "name": "L52_BASELINE", "branch": "ALL", "mode": "base", "switch": "ALL", **b_d, "diff_days": 0, "diff_dmean80": 0.0, "add_n": 0, "drop_n": 0, "dev_score": 1.0}]
    specs = build_track_a_specs()
    spec_map = {s["name"]: s for s in specs}
    for sp in specs:
        d_vec = sp["delta_fn"](fv_dev, 1.0, 1.0) if sp["delta_fn"] else None
        v_vec = sp["veto_fn"](fv_dev, 1.0) if sp["veto_fn"] else None
        sc_n = exp_lib.apply_l52_variant(df_dev, b52_dev, delta=d_vec, veto_mask=v_vec, branch_target=sp["branch"], mode=sp["mode"])
        rv = ev.eval_variant(sc_n)
        au = ev.autopsy_trades(sc_n, rv["_top1"])
        vd = {k: v for k, v in rv.items() if not k.startswith("_")}
        sc_dev = (
            0.30 * (vd["EW_IS_80"] / max(b_d["EW_IS_80"], 1e-6))
            + 0.30 * (vd["EW_VL_80"] / max(b_d["EW_VL_80"], 1e-6))
            + 0.20 * (vd["2S_DEV_80"] / max(b_d["2S_DEV_80"], 1e-6))
            + 0.20 * (vd["MC50_Med"] / max(b_d["MC50_Med"], 1e-6))
        )
        dev_rows.append({"group": sp["group"], "name": sp["name"], "branch": sp["branch"], "mode": sp["mode"], "switch": sp["switch"], **vd, **au, "dev_score": round(sc_dev, 4)})
    dev_df = pd.DataFrame(dev_rows)
    del df_dev, px_dev, b52_dev, fv_dev, ev; gc.collect()

    # Freeze top candidates per mechanism strictly on DEV25 (ZERO 2026 peeking)
    frozen = ["L52_BASELINE"]
    for grp in ("A1_SOFT", "A2_DEMOTE", "A3_WH_GUARD", "A4_UNIFIED"):
        sub = dev_df[(dev_df["group"] == grp) & ((dev_df["diff_days"] >= 2) | (dev_df["add_n"] + dev_df["drop_n"] >= 2))].sort_values("dev_score", ascending=False)
        for nm in sub["name"].head(2).tolist():
            if nm not in frozen:
                frozen.append(nm)
    for extra in ("NB_MISS2_ALL_ALL", "NB_MISS2_GE13T_NONPOL", "NB_LEAD4_ACT_ALL_ALL", "NB_FF300_13_20T_NONPOL", "NB_FF300_GE17T_NONPOL", "NB_FF300_GE20T_ALL", "BND_REGIME_AWH_ELO_NB"):
        if extra in spec_map and extra not in frozen:
            frozen.append(extra)

    # Single Blind 2026 OOS Unboxing + Full D15 + Joint50 + Era/Turnover Slices
    df_fu = df_all[df_all["date"].astype(str) <= end_date].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    px_fu = load_full_px_up_to(end_date)
    b52_fu = exp_lib.build_exact_l52_base(df_fu, px_fu, end_date)
    fv_fu = build_track_a_features(df_fu, elo, awh, mkt_map)
    par = verify_l52_parity(df_fu, b52_fu, px_fu) if end_date == L52_FULL_END else None
    p5_ref = par["p5_raw"] if par else None

    unbox_rows: list[dict[str, Any]] = []
    slice_rows: list[dict[str, Any]] = []
    for nm in frozen:
        if nm == "L52_BASELINE":
            sc_u = b52_fu["sc_l52"]
            pfn = lambda sc_p, c6, rng: s4a._apply_npol_ge2(df_fu, np.where((sc_p >= 95.0) & c6, -1e9, sc_p), b52_fu["br"])
        else:
            sp = spec_map[nm]
            d_v = sp["delta_fn"](fv_fu, 1.0, 1.0) if sp["delta_fn"] else None
            v_v = sp["veto_fn"](fv_fu, 1.0) if sp["veto_fn"] else None
            sc_u = exp_lib.apply_l52_variant(df_fu, b52_fu, delta=d_v, veto_mask=v_v, branch_target=sp["branch"], mode=sp["mode"])
            def pfn(sc_p, c6, rng, _sp=sp):
                ws, ts = float(rng.uniform(0.9, 1.1)), float(rng.uniform(0.9, 1.1))
                b_tmp = {**b52_fu, "sc_l52": s4a._apply_npol_ge2(df_fu, np.where((sc_p >= 95.0) & c6, -1e9, sc_p), b52_fu["br"]), "sc_pre_l52": sc_p}
                dv = _sp["delta_fn"](fv_fu, ws, ts) if _sp["delta_fn"] else None
                vv = _sp["veto_fn"](fv_fu, ts) if _sp["veto_fn"] else None
                return exp_lib.apply_l52_variant(df_fu, b_tmp, delta=dv, veto_mask=vv, branch_target=_sp["branch"], mode=_sp["mode"])

        r = rext.evaluate_strategy_ext(df_fu, sc_u, b52_fu["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0, tier_vec=b52_fu["tr"], tie_vec=b52_fu["tie"], veto_mask=b52_fu["veto"], px=px_fu, l48_p5_ref=p5_ref, end_date=end_date)
        ex = core.eval_80bps_and_ex(df_fu, sc_u, b52_fu["hd"], b52_fu["tr"], b52_fu["tie"], b52_fu["veto"], px_fu, end_date)
        j50 = eval_joint50_l52(df_fu, b52_fu, px_fu, pfn, end_date, n_runs=50)
        ew, s2, p5f, p5o = r["EW_Top1"], r["TwoSlot"]["30bps"], r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]
        top1_u, *_ = ref._pick_and_sort_pool(df_fu, sc_u, b52_fu["hd"], None, None, -2.0, 4.5, 95.0, b52_fu["tr"], b52_fu["tie"], b52_fu["veto"], int(np.searchsorted(px_fu["dates"], end_date, side="right")) - 1)
        s_rows = eval_era_and_turnover_slices(top1_u, df_fu, b52_fu["hd"], px_fu, mkt_map, end_date)
        for sr in s_rows:
            slice_rows.append({"name": nm, **sr})
        unbox_rows.append({
            "name": nm, "nDays": int(ew["n_signal_days"]),
            "EW_IS_30": ew["TRAIN_30"]["mult"], "EW_VL_30": ew["VAL_30"]["mult"], "EW_26_30": ew["OOS26_30"]["mult"],
            "EW_FU_30": ew["FULL_30"]["mult"], "EW_FU_80": ex["EW80_FU"], "EW_FU_120": ew["FULL_120"]["mult"],
            "EW80_26": ex["EW80_26"], "EW_Ex3": ew["FULL_30"]["ex3_mult"], "EW_Ex5": ex["EW_Ex5_30"],
            "EW_Ex300": ew["FULL_30"]["ex300_pct"], "2S_30": s2["FULL"]["mult"], "2S_80": ex["2S80_FU"],
            "Act1S_30": p5f["Actual_Start0"], "Act1S_80": ex["Act1S80_FU"], "Act1S_120": ex["Act1S120_FU"],
            "Act1S_Ex3": p5f["Actual_Start0_Ex3"], "OOS26_1S": p5o["Actual_Start0"], "OOS26_WR": p5o["Actual_Start0_WR"],
            "OOS26_Ex300": p5o["Actual_Start0_Ex300"], "MC50_Med": p5f["Perturb5_Med"], "MC50_P10": p5f["Perturb5_P10"], **j50,
        })
    # Smooth 1.1T..2.2T plateau sweep on top NB guards
    for nm_base, fn_cond in [("NB_MISS2_NONPOL", lambda f: (f["miss_s"] >= 2.0) | f["defect"]), ("NB_FF300_NONPOL", lambda f: f["ff"] >= 300.0)]:
        for thr_yi in SMOOTH_GRID_YI:
            vv = (fv_fu["mkt"] >= thr_yi) & fn_cond(fv_fu)
            sc_s = exp_lib.apply_l52_variant(df_fu, b52_fu, veto_mask=vv, branch_target="NONPOL", mode="non_bumping")
            ex_s = core.eval_80bps_and_ex(df_fu, sc_s, b52_fu["hd"], b52_fu["tr"], b52_fu["tie"], b52_fu["veto"], px_fu, end_date)
            r_s = rext.evaluate_strategy_ext(df_fu, sc_s, b52_fu["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0, tier_vec=b52_fu["tr"], tie_vec=b52_fu["tie"], veto_mask=b52_fu["veto"], px=px_fu, end_date=end_date)
            slice_rows.append({
                "name": f"{nm_base}_{thr_yi/10000:.1f}T", "slice_type": "SMOOTH_PLATEAU", "slice": f"{thr_yi/10000:.1f}T",
                "S80_N": int(r_s["EW_Top1"]["n_signal_days"]), "S80_WR": r_s["MC50_Perturb5"]["OOS26"]["Actual_Start0_WR"],
                "S80_Mean": ex_s["EW80_FU"], "S80_Med": ex_s["EW80_26"], "S80_Ex3": ex_s["Act1S80_FU"], "S80_Ex5": r_s["MC50_Perturb5"]["OOS26"]["Actual_Start0"],
            })
    return dev_df, pd.DataFrame(unbox_rows), pd.DataFrame(slice_rows)


def run_track_b_full(
    elo: pd.DataFrame, awh: pd.DataFrame, ign: pd.DataFrame, mkt_map: dict[str, float],
    df_l52: pd.DataFrame, out_dir: Path, end_date: str = LIVE_FULL_END,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Track B: Standalone Native Front-Sight DEV25 screen -> single 2026 OOS unbox + L5.2 Combined Portfolio."""
    px_fu = load_full_px_up_to(end_date)
    cand_fu = build_track_b_universe(end_date, px_fu, elo, awh, ign, mkt_map)
    cand_dev = cand_fu[cand_fu["sig_date"] <= DEV_END].copy()

    # Phase 1: DEV25 grid strictly <= 2025-12-31 (ZERO 2026 data used)
    dev_grid = [
        (ign_m, rk_m, sw, lo_y, hi_y, ex_m, hb, tk)
        for ign_m in ("IGN_TOP3", "IGN_EARLY", "IGN_HOT_PB", "IGN_ZT_RES")
        for rk_m in ("FS_COMP", "FS_HEALTHY_B1", "FS_REGIME", "ELO_ONLY", "AWH_ONLY", "STATIC_TOT")
        for sw, lo_y, hi_y in [("ALL", 0.0, 1e12), ("GE13T", 13000.0, 1e12), ("GE17T", 17000.0, 1e12)]
        for ex_m, hb in [("close_n", 5), ("close_n", 10), ("l52_trail", 10)]
        for tk in (1,)
        if not (rk_m in ("ELO_ONLY", "AWH_ONLY", "STATIC_TOT") and (sw != "GE13T" or ex_m != "close_n" or hb != 10))
    ]
    dev_rows: list[dict[str, Any]] = []
    for ign_m, rk_m, sw, lo_y, hi_y, ex_m, hb, tk in dev_grid:
        sc_df = score_track_b_variant(cand_dev, ign_m, rk_m, lo_y, hi_y)
        lbl = f"{ign_m}__{rk_m}__{sw}__{ex_m}_{hb}d"
        if sc_df.empty or sc_df["ent_ti"].nunique() < 15:
            continue
        res = eval_standalone_d15(sc_df, px_fu, mkt_map, hb=hb, exit_mode=ex_m, top_k_per_day=tk, end_date=DEV_END, label=lbl)
        dev_rows.append({
            "phase": "DEV25", "ign": ign_m, "rank_mode": rk_m, "switch": sw, "exit": f"{ex_m}_{hb}d", "top_k": tk,
            "nDays": res["nDays"], "EW80_DEV25": res["EW80_DEV25"], "EW80_Ex300_DEV25": res["EW80_Ex300_DEV25"],
            "Act1S80_DEV25": res.get("Act1S80_DEV25", np.nan), "WR": res.get("ALL80_WR", np.nan),
            "Mean80": res.get("ALL80_Mean", np.nan), "Med80": res.get("ALL80_Med", np.nan),
            "Ex3_80": res.get("ALL80_Ex3", np.nan), "Ex5_mult": res.get("ALL80_Ex5_mult", np.nan),
        })
    dev_b_df = pd.DataFrame(dev_rows).sort_values("EW80_DEV25", ascending=False)

    # Freeze top DEV25 specs + ablations + Top-2 / 15d variants for single 2026 OOS unbox
    frozen_cfgs: list[tuple[str, str, str, float, float, str, int, int]] = []
    seen_lbl = set()
    for r in dev_b_df[dev_b_df["rank_mode"].isin(["FS_COMP", "FS_HEALTHY_B1", "FS_REGIME"]) & (dev_b_df["nDays"] >= 40)].head(6).itertuples(index=False):
        ex_p, hb_s = r.exit.rsplit("_", 1)
        hb_i = int(hb_s[:-1])
        lo_y = 13000.0 if r.switch == "GE13T" else (17000.0 if r.switch == "GE17T" else 0.0)
        cfg = (r.ign, r.rank_mode, r.switch, lo_y, 1e12, ex_p, hb_i, 1)
        if r.label if hasattr(r, "label") else (r.ign, r.rank_mode, r.switch, r.exit) not in seen_lbl:
            seen_lbl.add((r.ign, r.rank_mode, r.switch, r.exit))
            frozen_cfgs.append(cfg)
            frozen_cfgs.append((r.ign, r.rank_mode, r.switch, lo_y, 1e12, ex_p, hb_i, 2))
    # Explicit ablations & 15d check on top ignition mode
    best_ign = dev_b_df.iloc[0]["ign"] if not dev_b_df.empty else "IGN_TOP3"
    for rk_m in ("FS_COMP", "FS_HEALTHY_B1", "FS_REGIME", "ELO_ONLY", "AWH_ONLY", "STATIC_TOT"):
        for sw, lo_y in [("ALL", 0.0), ("GE13T", 13000.0), ("GE17T", 17000.0)]:
            if rk_m in ("ELO_ONLY", "AWH_ONLY", "STATIC_TOT") and sw != "GE13T":
                continue
            cfg = (best_ign, rk_m, sw, lo_y, 1e12, "close_n", 10, 1)
            if (cfg[0], cfg[1], cfg[2], "close_n_10d") not in seen_lbl:
                seen_lbl.add((cfg[0], cfg[1], cfg[2], "close_n_10d"))
                frozen_cfgs.append(cfg)
    frozen_cfgs.append((best_ign, "FS_HEALTHY_B1", "GE13T", 13000.0, 1e12, "close_n", 15, 1))

    # Phase 2: Single Blind 2026 OOS Unboxing + Combined Portfolio (L5.2 + Track B)
    unbox_rows: list[dict[str, Any]] = []
    px_52 = load_full_px_up_to(L52_FULL_END)
    b52_fu = exp_lib.build_exact_l52_base(df_l52, px_52, L52_FULL_END)
    comb_rows: list[dict[str, Any]] = []
    cand_52_end = cand_fu[cand_fu["sig_date"] <= L52_FULL_END].copy()

    for ign_m, rk_m, sw, lo_y, hi_y, ex_m, hb_i, tk in frozen_cfgs:
        sc_df = score_track_b_variant(cand_fu, ign_m, rk_m, lo_y, hi_y)
        lbl = f"{ign_m}__{rk_m}__{sw}__{ex_m}_{hb_i}d__Top{tk}"
        if sc_df.empty:
            continue
        res = eval_standalone_d15(sc_df, px_fu, mkt_map, hb=hb_i, exit_mode=ex_m, top_k_per_day=tk, end_date=end_date, label=lbl)
        row_clean = {k: v for k, v in res.items() if not k.startswith("_")}
        row_clean.update({"phase": "UNBOX_5Y", "ign": ign_m, "rank_mode": rk_m, "switch": sw})
        unbox_rows.append(row_clean)

    # Combined Portfolio on top 3 Track B Top-1 winners
    top_tb_cfgs = [c for c in frozen_cfgs if c[7] == 1 and c[1] in ("FS_COMP", "FS_HEALTHY_B1", "FS_REGIME")][:3]
    for ign_m, rk_m, sw, lo_y, hi_y, ex_m, hb_i, _ in top_tb_cfgs:
        sc_52 = score_track_b_variant(cand_52_end, ign_m, rk_m, lo_y, hi_y)
        if sc_52.empty:
            continue
        for dm in (0, 5, 10):
            c_res = eval_combined_l52_plus_trackb(df_l52, b52_fu, b52_fu["sc_l52"], sc_52, px_52, mkt_map, hb_b=min(hb_i, 10), exit_mode_b=ex_m, dormant_days=dm, end_date=L52_FULL_END, label=f"COMB_{ign_m}_{rk_m}_{sw}_D{dm}")
            comb_rows.append(c_res)
    return dev_b_df, pd.DataFrame(unbox_rows), pd.DataFrame(comb_rows)


def verify_truncation_2024(df_all: pd.DataFrame, mkt_map: dict[str, float]) -> dict[str, Any]:
    """Verify 2024-12-31 physical truncation drift == 0.0 on Track A & Track B features/scores."""
    cutoff = "2024-12-31"
    elo_fu, awh_fu, ign_fu = load_pit_upstream(LIVE_FULL_END)
    elo_tr, awh_tr, ign_tr = load_pit_upstream(cutoff)
    df_24 = df_all[df_all["date"].astype(str) <= cutoff].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    px_24 = load_full_px_up_to(cutoff)
    fv_fu = build_track_a_features(df_24, elo_fu, awh_fu, mkt_map)
    fv_tr = build_track_a_features(df_24, elo_tr, awh_tr, mkt_map)
    max_a = max(float(np.max(np.abs(np.nan_to_num(fv_fu[k]) - np.nan_to_num(fv_tr[k])))) for k in ("w_elo", "elo_pct", "lead_c", "miss_s", "awh_sc", "u_comp"))

    cand_fu = build_track_b_universe(LIVE_FULL_END, load_full_px_up_to(LIVE_FULL_END), elo_fu, awh_fu, ign_fu, mkt_map)
    cand_fu_24 = cand_fu[cand_fu["sig_date"] <= cutoff].copy()
    cand_tr_24 = build_track_b_universe(cutoff, px_24, elo_tr, awh_tr, ign_tr, mkt_map)
    sc_fu = score_track_b_variant(cand_fu_24, "IGN_TOP3", "FS_COMP", 0.0, 1e12).sort_values(["sig_date", "l2_id", "code6"]).reset_index(drop=True)
    sc_tr = score_track_b_variant(cand_tr_24, "IGN_TOP3", "FS_COMP", 0.0, 1e12).sort_values(["sig_date", "l2_id", "code6"]).reset_index(drop=True)
    max_b = float(np.max(np.abs(sc_fu["score"].to_numpy() - sc_tr["score"].to_numpy()))) if len(sc_fu) == len(sc_tr) and len(sc_fu) > 0 else 999.0
    return {"track_a_max_drift": max_a, "track_b_rows": int(len(sc_tr)), "track_b_max_drift": max_b, "pass": (max_a == 0.0 and max_b == 0.0)}


def run_all(out_dir: Path) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    df_all = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    mkt_map = _load_mkt_amt_map(LIVE_FULL_END)
    elo, awh, ign = load_pit_upstream(LIVE_FULL_END)

    print("[1/3] Running Track A (L5.2 DEV25 freeze -> single 2026 OOS unbox)...", flush=True)
    dev_a, unbox_a, slice_a = run_track_a_full(df_all, elo, awh, mkt_map, out_dir, end_date=L52_FULL_END)
    dev_a["table"] = "TRACK_A_DEV25"
    unbox_a["table"] = "TRACK_A_UNBOX"
    slice_a["table"] = "TRACK_A_SLICES"
    pd.concat([unbox_a, dev_a, slice_a], ignore_index=True).to_csv(out_dir / "rd064_l52_inject_results.csv", index=False)
    print(f"[Track A DONE] DEV25={len(dev_a)} Unbox={len(unbox_a)} Slices={len(slice_a)}", flush=True)

    print("[2/3] Running Track B (Standalone Front-Sight DEV25 -> single 2026 OOS unbox + L5.2 Comb)...", flush=True)
    df_l52_fu = df_all[df_all["date"].astype(str) <= L52_FULL_END].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    dev_b, unbox_b, comb_b = run_track_b_full(elo, awh, ign, mkt_map, df_l52_fu, out_dir, end_date=LIVE_FULL_END)
    dev_b["table"] = "TRACK_B_DEV25"
    unbox_b["table"] = "TRACK_B_UNBOX"
    comb_b["table"] = "TRACK_B_COMB"
    pd.concat([unbox_b, comb_b, dev_b], ignore_index=True).to_csv(out_dir / "rd064_standalone_frontsight_results.csv", index=False)
    print(f"[Track B DONE] DEV25={len(dev_b)} Unbox={len(unbox_b)} Comb={len(comb_b)}", flush=True)

    print("[3/3] Running 2024-12-31 Physical Truncation Verification...", flush=True)
    tr_res = verify_truncation_2024(df_all, mkt_map)
    (out_dir / "rd064_trunc24_verify.json").write_text(json.dumps(tr_res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ALL DONE in {time.time()-t0:.1f}s] trunc24={tr_res}", flush=True)


def build_track_c_features(
    df_l52: pd.DataFrame, elo: pd.DataFrame, ign: pd.DataFrame, awh: pd.DataFrame, mkt_map: dict[str, float],
) -> dict[str, np.ndarray]:
    """Attach strictly-PIT DAILY 82-track strength (same frequency as L5.2's W4A/SW2_R20) + Wave-Elo + AWH."""
    fv = build_track_a_features(df_l52, elo, awh, mkt_map)
    n = len(df_l52)
    ig = ign.sort_values(["l2_id", "trade_date"], kind="mergesort").copy()
    ig["_lp1"] = np.log1p(np.clip(ig["daily_l2_r1"].fillna(0.0).to_numpy(np.float64), -0.9, 1.0))
    ig["dl2_r20"] = np.expm1(ig.groupby("l2_id", sort=False)["_lp1"].rolling(20, min_periods=5).sum().reset_index(level=0, drop=True).to_numpy(np.float64))

    eom1 = elo[(elo["snapshot_type"] == "eom") & (elo["stock_ml_rank"] == 1)][["as_of_date", "code6", "l2_id"]].drop_duplicates(["as_of_date", "code6"])
    eom1["as_dt"] = pd.to_datetime(eom1["as_of_date"])
    idx_df = pd.DataFrame({"_row": np.arange(n, dtype=np.int32), "date": df_l52["date"].astype(str).to_numpy(), "code6": df_l52["code6"].astype(str).str.zfill(6).to_numpy()})
    idx_df["sig_dt"] = pd.to_datetime(idx_df["date"])
    m_l2 = pd.merge_asof(
        idx_df.sort_values(["sig_dt", "code6"], kind="mergesort"),
        eom1[["as_dt", "code6", "l2_id"]].sort_values(["as_dt", "code6"], kind="mergesort"),
        left_on="sig_dt", right_on="as_dt", by="code6", direction="backward", allow_exact_matches=False,
    ).sort_values("_row", kind="mergesort").reset_index(drop=True)
    m_ig = m_l2[["_row", "date", "l2_id"]].merge(
        ig.rename(columns={"trade_date": "date"})[["date", "l2_id", "daily_l2_ex1", "daily_l2_r5", "daily_l2_ex5", "dl2_r20", "daily_l2_amt_surge", "daily_l2_breadth_up", "daily_l2_zt_cnt"]],
        on=["date", "l2_id"], how="left",
    ).sort_values("_row", kind="mergesort").reset_index(drop=True)

    ex1 = m_ig["daily_l2_ex1"].fillna(0.0).to_numpy(np.float64)
    ex5 = m_ig["daily_l2_ex5"].fillna(0.0).to_numpy(np.float64)
    r20 = m_ig["dl2_r20"].fillna(0.0).to_numpy(np.float64)
    asg = m_ig["daily_l2_amt_surge"].fillna(1.0).to_numpy(np.float64)
    ztc = m_ig["daily_l2_zt_cnt"].fillna(0.0).to_numpy(np.float64)
    br_u = m_ig["daily_l2_breadth_up"].fillna(0.5).to_numpy(np.float64)
    sw2_r20 = df_l52["sw2_r20"].fillna(0.0).to_numpy(np.float64)
    sw2_sg = np.round(np.interp(sw2_r20, [0.02, 0.08, 0.18], [6.0, 15.0, 22.0]), 2)
    sw2_pb = np.round(np.interp(sw2_r20, [0.025, 0.10, 0.22], [6.0, 15.0, 20.0]), 2)
    u_dl2_d = 0.40 * exp_lib._pwl(ex5, [-0.03, 0.0, 0.03, 0.08], [-1.0, 0.0, 0.6, 1.0], 0.0) + 0.30 * exp_lib._pwl(ex1, [-0.015, 0.0, 0.015, 0.035], [-0.8, 0.0, 0.6, 1.0], 0.0) + 0.30 * exp_lib._pwl(asg, [0.7, 1.0, 1.3, 1.8], [-0.5, 0.0, 0.5, 1.0], 1.0)
    u_dl2_20 = exp_lib._pwl(r20, [-0.04, 0.02, 0.10, 0.22], [-0.8, 0.0, 0.7, 1.0], 0.0)
    awh_reg = np.where((fv["mkt"] >= 13000.0) & (fv["mkt"] < 20000.0), fv["u_awh"], 0.0)
    fv.update({"dl2_ex1": ex1, "dl2_ex5": ex5, "dl2_r20": r20, "dl2_asg": asg, "dl2_zt": ztc, "dl2_bu": br_u, "u_dl2_d": u_dl2_d, "u_dl2_20": u_dl2_20, "awh_reg": awh_reg, "sw2_sg": sw2_sg, "sw2_pb": sw2_pb})
    return fv



def _apply_track_c_spec(df: pd.DataFrame, b52: dict[str, Any], fv: dict[str, np.ndarray], spec_id: str) -> np.ndarray:
    br = b52["br"]
    if spec_id == "C1_STRIP_W4A_ONLY":
        return exp_lib.apply_l52_variant(df, b52, delta=None, branch_target="NONPOL", mode="replace_w4a")
    if spec_id == "C1_REP_W4A_DL2_ELO_W8":
        dv = 6.0 * fv["u_dl2_d"] + 3.0 * fv["u_elo"] + 3.0 * fv["awh_reg"]
        return exp_lib.apply_l52_variant(df, b52, delta=dv, branch_target="NONPOL", mode="replace_w4a")
    if spec_id == "C1_REP_W4A_DL2_ELO_W10":
        dv = 8.0 * fv["u_dl2_d"] + 4.0 * fv["u_elo"] + 3.0 * fv["awh_reg"]
        return exp_lib.apply_l52_variant(df, b52, delta=dv, branch_target="NONPOL", mode="replace_w4a")
    if spec_id == "C2_REP_T4_DL2_ELO_SGPB":
        dv = 8.0 * fv["u_dl2_d"] + 4.0 * fv["u_elo"] + 3.0 * fv["awh_reg"] + np.where(fv["is_t12"], 2.0, -3.0)
        return exp_lib.apply_l52_variant(df, b52, delta=dv, branch_target="SGPB", mode="replace_t4_sgpb")
    if spec_id == "C3_REP_SW2_T4_DL2_SGPB":
        sc0 = b52["sc_pre_l52"].copy()
        m_sg, m_pb = (br == "SG") & (sc0 > -1e8), (br == "PB") & (sc0 > -1e8)
        sc0 = np.where(m_sg, sc0 - b52["t4_sgpb"] - fv["sw2_sg"], np.where(m_pb, sc0 - b52["t4_sgpb"] - fv["sw2_pb"], sc0))
        dv = np.where(m_sg | m_pb, 12.0 * fv["u_dl2_20"] + 8.0 * fv["u_dl2_d"] + 4.0 * fv["u_elo"] + 3.0 * fv["awh_reg"] + 8.0, 0.0)
        sc_n = np.where(m_sg | m_pb, sc0 + dv, sc0)
        sc_n = np.where((sc_n >= 95.0) & b52["c6_mask"], -1e9, sc_n)
        return s4a._apply_npol_ge2(df, sc_n, br)
    if spec_id == "C4_REP_W4A_PLUS_NB_MISS2":
        sc_c1 = _apply_track_c_spec(df, b52, fv, "C1_REP_W4A_DL2_ELO_W8")
        ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
        top1_c1, *_ = ref._pick_and_sort_pool(df, sc_c1, b52["hd"], None, None, -2.0, 4.5, 95.0, b52["tr"], b52["tie"], b52["veto"], b52["i1_cut"])
        bad = [et for et, r0 in top1_c1.items() if br[r0] != "POL" and fv["mkt"][r0] >= 13000.0 and fv["miss_s"][r0] >= 2.0]
        if bad:
            sc_c1[np.isin(ent_ti, bad)] = -1e9
        return sc_c1
    raise ValueError(spec_id)


def run_track_c_and_wl_pb(out_dir: Path) -> None:
    """Run Track C (fair same-frequency daily 82-track replacement) + WL_PB_13k unbox + 50/50 Orthogonal Sleeve."""
    df_all = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    mkt_map = _load_mkt_amt_map(LIVE_FULL_END)
    elo, awh, ign = load_pit_upstream(LIVE_FULL_END)

    df_dev = df_all[df_all["date"].astype(str) <= DEV_END].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    px_dev = load_full_px_up_to(DEV_END)
    b52_dev = exp_lib.build_exact_l52_base(df_dev, px_dev, DEV_END)
    fv_dev = build_track_c_features(df_dev, elo[elo["as_of_date"] <= DEV_END], ign[ign["trade_date"] <= DEV_END], awh[awh["date"] <= DEV_END], mkt_map)
    ev = core.Dev25Evaluator(df_dev, {**b52_dev, "sc_l51": b52_dev["sc_l52"]}, px_dev)
    c_ids = ["C1_STRIP_W4A_ONLY", "C1_REP_W4A_DL2_ELO_W8", "C1_REP_W4A_DL2_ELO_W10", "C2_REP_T4_DL2_ELO_SGPB", "C3_REP_SW2_T4_DL2_SGPB", "C4_REP_W4A_PLUS_NB_MISS2"]
    print("=== TRACK C DEV25 ===")
    for cid in c_ids:
        sc_n = _apply_track_c_spec(df_dev, b52_dev, fv_dev, cid)
        rv = ev.eval_variant(sc_n)
        print(f"  {cid:26s} nD={rv['nDays']:3d} IS80={rv['EW_IS_80']:5.2f}x VL80={rv['EW_VL_80']:5.2f}x DEV80={rv['EW_DEV_80']:5.2f}x 2S80={rv['2S_DEV_80']:5.2f}x 1S80={rv['Act1S_DEV_80']:6.2f}x MC50={rv['MC50_Med']:5.1f}/{rv['MC50_P10']:5.1f}")
    del df_dev, px_dev, b52_dev, fv_dev, ev; gc.collect()

    df_fu = df_all[df_all["date"].astype(str) <= L52_FULL_END].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    px_fu = load_full_px_up_to(L52_FULL_END)
    b52_fu = exp_lib.build_exact_l52_base(df_fu, px_fu, L52_FULL_END)
    fv_fu = build_track_c_features(df_fu, elo, ign, awh, mkt_map)
    c_unbox = []
    print("=== TRACK C SINGLE 2026 OOS UNBOX ===")
    for cid in c_ids:
        sc_u = _apply_track_c_spec(df_fu, b52_fu, fv_fu, cid)
        r = rext.evaluate_strategy_ext(df_fu, sc_u, b52_fu["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0, tier_vec=b52_fu["tr"], tie_vec=b52_fu["tie"], veto_mask=b52_fu["veto"], px=px_fu, end_date=L52_FULL_END)
        ex = core.eval_80bps_and_ex(df_fu, sc_u, b52_fu["hd"], b52_fu["tr"], b52_fu["tie"], b52_fu["veto"], px_fu, L52_FULL_END)
        ew, s2, p5f, p5o = r["EW_Top1"], r["TwoSlot"]["30bps"], r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]
        row = {"table": "TRACK_C_UNBOX", "name": cid, "nDays": int(ew["n_signal_days"]), "EW_IS_30": ew["TRAIN_30"]["mult"], "EW_VL_30": ew["VAL_30"]["mult"], "EW_26_30": ew["OOS26_30"]["mult"], "EW_FU_30": ew["FULL_30"]["mult"], "EW_FU_80": ex["EW80_FU"], "EW_FU_120": ew["FULL_120"]["mult"], "EW80_26": ex["EW80_26"], "EW_Ex3": ew["FULL_30"]["ex3_mult"], "EW_Ex5": ex["EW_Ex5_30"], "2S_30": s2["FULL"]["mult"], "2S_80": ex["2S80_FU"], "Act1S_30": p5f["Actual_Start0"], "Act1S_80": ex["Act1S80_FU"], "Act1S_120": ex["Act1S120_FU"], "Act1S_Ex3": p5f["Actual_Start0_Ex3"], "OOS26_1S": p5o["Actual_Start0"], "OOS26_WR": p5o["Actual_Start0_WR"], "OOS26_Ex300": p5o["Actual_Start0_Ex300"], "MC50_Med": p5f["Perturb5_Med"], "MC50_P10": p5f["Perturb5_P10"]}
        c_unbox.append(row)
        print(f"  {cid:26s} nD={row['nDays']:3d} EW80={row['EW_FU_80']:6.2f}x EW80_26={row['EW80_26']:.2f}x 2S80={row['2S_80']:5.2f}x 1S80={row['Act1S_80']:6.2f}x OOS26_1S={row['OOS26_1S']:.2f}x MC50={row['MC50_Med']:.1f}/{row['MC50_P10']:.1f}")

    # Append Track C rows cleanly to rd064_l52_inject_results.csv
    p_a = out_dir / "rd064_l52_inject_results.csv"
    if p_a.exists():
        old_a = pd.read_csv(p_a)
        old_a = old_a[old_a["table"] != "TRACK_C_UNBOX"]
        pd.concat([old_a, pd.DataFrame(c_unbox)], ignore_index=True).to_csv(p_a, index=False)

    # Also unbox WL_PB_13k (WaveElo Top-5 + AWH>=55 + T1/T2 + Pullback) & 50/50 Orthogonal Sleeve
    px_live = load_full_px_up_to(LIVE_FULL_END)
    cand = build_track_b_universe(LIVE_FULL_END, px_live, elo, awh, ign, mkt_map)
    m_wlpb = (
        (cand["mkt_yi"] >= 13000.0) & (cand["amt_yi"].fillna(0) >= 5.0)
        & (cand["t1_open_gap_pct"].between(-2.5, 4.5)) & (cand["is_yizi"].fillna(0) == 0)
        & (cand["wave_elo_rank_in_l2"].fillna(99) <= 5) & (cand["lead_cnt"].fillna(0) >= 1)
        & (cand["miss_streak"].fillna(0) == 0) & (~cand["defected_flag"].fillna(False))
        & (cand["core_tier"].isin(["T1_双硬核核心", "T2_中军与新切活票"])) & (cand["anti_whitehorse_youzi_score"].fillna(0) >= 55.0)
        & (cand["daily_l2_ex5_rank"] <= 6) & (cand["daily_l2_ex5"] >= 0.025) & (cand["is_in_active_wave"])
        & (cand["ret"].fillna(0).between(-0.03, 0.035)) & (cand["dist_ma20"].fillna(0).between(-0.02, 0.08)) & (cand["real_turn_20d"].fillna(99) <= 12.0)
    )
    sc_wl = cand[m_wlpb].copy()
    sc_wl["score"] = (10.0 - sc_wl["wave_elo_rank_in_l2"].fillna(5)) + 0.03 * sc_wl["anti_whitehorse_youzi_score"].fillna(50) + sc_wl["daily_l2_ex1"].fillna(0) * 10.0
    sc_wl = sc_wl.sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True]).drop_duplicates(["ent_ti", "code6"]).reset_index(drop=True)
    r_wl10 = eval_standalone_d15(sc_wl, px_live, mkt_map, hb=10, exit_mode="close_n", top_k_per_day=1, end_date=LIVE_FULL_END, label="WL_PB__GE13T__close_n_10d__Top1")
    r_wltr = eval_standalone_d15(sc_wl, px_live, mkt_map, hb=10, exit_mode="l52_trail", top_k_per_day=1, end_date=LIVE_FULL_END, label="WL_PB__GE13T__l52_trail_10d__Top1")
    print("=== WL_PB_13K UNBOX ===")
    for rr in (r_wl10, r_wltr):
        print(f"  {rr['label']:34s} nD={rr['nDays']:3d} DEV25={rr['EW80_DEV25']:.2f}x OOS26={rr['EW80_OOS26']:.2f}x (26H1={rr['EW80_26H1']:.2f}x 26H2={rr['EW80_26H2']:.2f}x) FULL={rr['EW80_FULL']:.2f}x 1S80_FU={rr['Act1S80_FULL']:.2f}x WR={rr['ALL80_WR']:.1f}% Mean={rr['ALL80_Mean']:+.2f}%")

    # 50/50 Orthogonal Sleeve (L5.2 1S + WL_PB_13k 1S daily MTM) & Idle-Cash Combined
    sc_wl52 = sc_wl[sc_wl["sig_date"] <= L52_FULL_END].copy()
    c_wl_d0 = eval_combined_l52_plus_trackb(df_fu, b52_fu, b52_fu["sc_l52"], sc_wl52, px_fu, mkt_map, hb_b=10, exit_mode_b="l52_trail", dormant_days=0, end_date=L52_FULL_END, label="COMB_WL_PB_GE13T_D0")
    c_wl_d10 = eval_combined_l52_plus_trackb(df_fu, b52_fu, b52_fu["sc_l52"], sc_wl52, px_fu, mkt_map, hb_b=10, exit_mode_b="l52_trail", dormant_days=10, end_date=L52_FULL_END, label="COMB_WL_PB_GE13T_D10")
    print("=== WL_PB COMB ===")
    for cc in (c_wl_d0, c_wl_d10):
        print(f"  {cc['label']:24s} L52={cc['n_L52_days']} TB={cc['n_TB_days']} | 1S80_DEV={cc['1S80_DEV25']:.2f}x 1S80_26={cc['1S80_OOS26']:.2f}x (26H2={cc['1S80_26H2']:.2f}x) 1S80_FU={cc['1S80_FULL']:.2f}x MC50={cc['MC50_80_Med']:.1f}/{cc['MC50_80_P10']:.1f}")
    p_b = out_dir / "rd064_standalone_frontsight_results.csv"
    if p_b.exists():
        old_b = pd.read_csv(p_b)
        old_b = old_b[~old_b["label"].isin([r_wl10["label"], r_wltr["label"], c_wl_d0["label"], c_wl_d10["label"]])]
        add_b = [{k: v for k, v in r_wl10.items() if not k.startswith("_")} | {"table": "TRACK_B_UNBOX", "phase": "UNBOX_5Y", "ign": "WL_PB", "rank_mode": "WL_TOP5", "switch": "GE13T"},
                 {k: v for k, v in r_wltr.items() if not k.startswith("_")} | {"table": "TRACK_B_UNBOX", "phase": "UNBOX_5Y", "ign": "WL_PB", "rank_mode": "WL_TOP5", "switch": "GE13T"},
                 {**c_wl_d0, "table": "TRACK_B_COMB"}, {**c_wl_d10, "table": "TRACK_B_COMB"}]
        pd.concat([old_b, pd.DataFrame(add_b)], ignore_index=True).to_csv(p_b, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("verify_parity", "trunc24", "track_c", "all"), default="all")
    ap.add_argument("--truncate-date", default=None)
    ap.add_argument("--out-dir", default=str(RD064_DIR))
    args = ap.parse_args()
    out_p = Path(args.out_dir)
    if args.mode == "verify_parity":
        df_m = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
        px_m = load_full_px_up_to(L52_FULL_END)
        b52 = exp_lib.build_exact_l52_base(df_m, px_m, L52_FULL_END)
        print("[PARITY PASS]", verify_l52_parity(df_m, b52, px_m)["parity"])
    elif args.mode == "trunc24":
        df_m = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
        print("[TRUNC24]", verify_truncation_2024(df_m, _load_mkt_amt_map(LIVE_FULL_END)))
    elif args.mode == "track_c":
        run_track_c_and_wl_pb(out_p)
    else:
        run_all(out_p)
        run_track_c_and_wl_pb(out_p)
