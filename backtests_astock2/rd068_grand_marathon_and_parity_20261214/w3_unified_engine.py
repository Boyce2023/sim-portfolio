#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w3_unified_engine.py — RD068 Locked Unified Backtest Referee Engine (for Wave 3 & Wave 4A-4D)."""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"

import argparse
from decimal import Decimal, ROUND_HALF_UP
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
L50_DIR = SIM / "backtests_astock2/l50_ground_up_20261209"
L51_DIR = SIM / "l51_factor_lab"
RD062_DIR = SIM / "backtests_astock2/rd062_mainline_master_l52_20261214"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
RD067_DIR = SIM / "backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
RD068_DIR = SIM / "backtests_astock2/rd068_grand_marathon_and_parity_20261214"

for _p in (str(RD068_DIR), str(L50_DIR), str(L51_DIR), str(RD062_DIR), str(RD064_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402
import w0_mother_panel_audit as w0m  # noqa: E402

IS_LO, IS_HI = "2021-01-04", "2024-12-31"
VAL_LO, VAL_HI = "2025-01-01", "2025-12-31"
DEV_LO, DEV_HI = "2021-01-04", "2025-12-31"
OOS26_LO, OOS26_HI = "2026-01-01", "2026-12-08"
H2_EXJUL_LO, H2_EXJUL_HI = "2026-08-01", "2026-12-08"
FULL_LO, FULL_HI = "2021-01-04", "2026-12-08"
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"

WINDOWS_ALL = [
    ("IS", IS_LO, IS_HI),
    ("VAL", VAL_LO, VAL_HI),
    ("DEV25", DEV_LO, DEV_HI),
    ("OOS26", OOS26_LO, OOS26_HI),
    ("26H2_exJul", H2_EXJUL_LO, H2_EXJUL_HI),
    ("FULL", FULL_LO, FULL_HI),
]
FRICTIONS = (80.0, 120.0, 150.0, 200.0)
A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"


def calc_limit_prices_decimal(
    prev_close: float, is_20cm: bool, is_st: bool, trade_date: str,
) -> tuple[float, float]:
    """Exact A-share Decimal ROUND_HALF_UP limit-up / limit-down prices."""
    if not (np.isfinite(prev_close) and prev_close > 0):
        raise ValueError(f"Invalid prev_close={prev_close} on {trade_date}")
    if is_st:
        lim = Decimal("0.20") if is_20cm else (Decimal("0.05") if str(trade_date) < "2026-07-06" else Decimal("0.10"))
    else:
        lim = Decimal("0.20") if is_20cm else Decimal("0.10")
    pc = Decimal(f"{float(prev_close):.4f}")
    zt = float((pc * (Decimal("1") + lim)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    dt = float((pc * (Decimal("1") - lim)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return zt, dt


def lookup_code_idx_strict(px: dict[str, Any], code6: str) -> int:
    c = str(code6).zfill(6)
    if c not in px["c2m"]:
        raise KeyError(f"STRICT_PX_LOOKUP_FAIL: code6={c} missing from l50_px")
    return int(px["c2m"][c])


def lookup_date_idx_strict(px: dict[str, Any], ds: str) -> int:
    d = str(ds)[:10]
    if d not in px["d2i"]:
        raise KeyError(f"STRICT_PX_LOOKUP_FAIL: date={d} missing from l50_px")
    return int(px["d2i"][d])


def lookup_open_px_strict(px: dict[str, Any], t: int, m: int) -> float:
    T, N = int(px["T"]), int(px["N"])
    if not (0 <= t < T and 0 <= m < N):
        raise KeyError(f"STRICT_PX_OOB: t={t}/{T}, m={m}/{N}")
    v = float(px["ao"][t, m])
    if not (np.isfinite(v) and v > 0):
        raise KeyError(f"STRICT_PX_INVALID_OPEN: date={px['dates'][t]} code={px['codes'][m]} ao={v}")
    return v


def compute_avm20_matrix(px: dict[str, Any]) -> np.ndarray:
    """Strictly causal 20-day amount ratio matrix [T, N] from unified l50_px."""
    T, N = int(px["T"]), int(px["N"])
    ht = px["ht"]
    amt = np.where(ht, px["amt_yi"], 0.0).astype(np.float64)
    avm = np.ones((T, N), dtype=np.float32)
    cs_a = np.zeros((T + 1, N), dtype=np.float64)
    cs_c = np.zeros((T + 1, N), dtype=np.int32)
    cs_a[1:] = np.cumsum(amt, axis=0)
    cs_c[1:] = np.cumsum(ht.astype(np.int32), axis=0)
    for t in range(T):
        lo = max(0, t - 19)
        c_w = cs_c[t + 1] - cs_c[lo]
        s_w = cs_a[t + 1] - cs_a[lo]
        ma = np.where(c_w > 0, s_w / np.maximum(c_w, 1), 0.0)
        avm[t] = np.where(ht[t] & (ma > 0.05), amt[t] / np.maximum(ma, 0.05), 1.0)
    return avm


def load_unified_mother_and_px(
    end_date: str = FULL_HI, verify_trunc24: bool = True, build_avm20: bool = True,
) -> dict[str, Any]:
    """Load unified FULL mother panel (master + hydrated sanity), L5.3 bundle & 2024-12-31 zero-drift assert."""
    df_m = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    df_s = pd.read_parquet(L50_DIR / "l50_sanity_20261208.parquet")
    for c in df_m.columns:
        assert c not in w0m.TABLE2_FORBIDDEN_7, f"TABLE2_FWD_LEAK: {c}"
        assert not any(sub in c.lower() for sub in w0m.FIN_FORBIDDEN_SUBS), f"FIN_VAL_LEAK: {c}"
    px = ref._get_px(end_date)
    df_s_hyd = w0m.hydrate_sanity_l48(df_s, px, end_date)
    df_all = pd.concat([df_m, df_s_hyd], ignore_index=True)
    df_all = df_all[df_all["date"].astype(str).str[:10] <= end_date].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del df_m, df_s, df_s_hyd
    gc.collect()
    assert int(df_all["code6"].astype(str).map(w0m._is_bj).sum()) == 0, "BJ_STOCK_LEAK"

    bun_full = w0m.compute_l53_bundle(df_all, px, end_date)
    trunc24: dict[str, Any] = {"verified": False}
    if verify_trunc24 and end_date >= IS_HI:
        bun_tr = w0m.compute_l53_bundle(df_all, px, IS_HI)
        m24 = bun_full["df"]["date"].astype(str).str[:10].to_numpy() <= IS_HI
        _md = lambda a, b: float(np.max(np.abs(np.where(a > -1e8, a, 0.0) - np.where(b > -1e8, b, 0.0))))
        d52 = _md(bun_full["sc52"][m24], bun_tr["sc52"])
        d53 = _md(bun_full["sc53"][m24], bun_tr["sc53"])
        d53h = _md(bun_full["sc53_pol_hyb"][m24], bun_tr["sc53_pol_hyb"])
        d_elo = float(np.max(np.abs(bun_full["ta_d"]["miss_s"][m24] - bun_tr["ta_d"]["miss_s"])))
        br_eq = bool(np.array_equal(bun_full["b52"]["br"][m24], bun_tr["b52"]["br"]))
        assert max(d52, d53, d53h, d_elo) == 0.0 and br_eq, f"TRUNC24_DRIFT: {d52},{d53},{d53h},{d_elo}"
        trunc24 = {"verified": True, "d52": d52, "d53": d53, "d53h": d53h, "d_elo": d_elo, "br_eq": br_eq}
        del bun_tr
        gc.collect()

    mr = pd.read_parquet(
        DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet",
        columns=["trade_date", "mkt_amt_yi"],
        filters=[("trade_date", "<=", end_date)],
    ).drop_duplicates("trade_date")
    mkt_map = dict(zip(mr["trade_date"].astype(str).str[:10], pd.to_numeric(mr["mkt_amt_yi"], errors="coerce").fillna(10000.0)))
    avm20_mat = compute_avm20_matrix(px) if build_avm20 else None
    del df_all
    gc.collect()
    return {"df": bun_full["df"], "px": px, "bun53": bun_full, "mkt_map": mkt_map, "avm20_mat": avm20_mat, "trunc24": trunc24}


def trace_trade(
    px: dict[str, Any], m: int, ent_t: int, i1_cut: int, hb: int,
    c_buy: float, c_sell: float, exit_cfg: dict[str, Any] | None = None,
    avm20_mat: np.ndarray | None = None, px_in_override: float | None = None,
) -> tuple[int, np.ndarray, float]:
    """Strict causal T+1 trade tracer (raises KeyError on missing price; supports all exit modes)."""
    px_in = lookup_open_px_strict(px, ent_t, m) if px_in_override is None else float(px_in_override)
    if not (np.isfinite(px_in) and px_in > 0):
        raise ValueError(f"STRICT_PX_INVALID_OVERRIDE: ent_t={ent_t} m={m} px_in={px_in}")
    if exit_cfg is None or exit_cfg.get("mode", "base") == "base":
        return ref._trace_trade_px(px, m, ent_t, i1_cut, hb, px_in, c_buy, c_sell)

    c = exit_cfg
    ht, ao, ah, al, ac_ff = px["ht"], px["ao"], px["ah"], px["al"], px["ac_ff"]
    is_zt, is_dt, sell_o = px["is_zt"], px["is_dt"], px["sellable_open"]
    mode = str(c.get("mode", "trail"))
    zt_ride = int(c.get("zt_ride", 3))
    pk_thr = float(c.get("pk_thr", 0.20))
    dd_thr = float(c.get("dd_thr", 0.09))
    min_age = int(c.get("min_age", 4))
    m5_fac = float(c.get("m5_fac", 0.998))
    use_m5 = bool(c.get("use_m5", True))
    use_trail = bool(c.get("use_trail", True))
    stop_loss = c.get("stop_loss", None)

    last_ac, pk, prev_eq, pending = px_in, 0.0, 1.0, False
    d_list: list[float] = []
    ex_t, ex_px = i1_cut, px_in

    for d in range(ent_t, i1_cut + 1):
        need_open = pending or (mode == "open_n" and d >= min(ent_t + hb - 1, i1_cut) and d > ent_t)
        if need_open and ht[d, m] and sell_o[d, m]:
            ex_px = lookup_open_px_strict(px, d, m)
            end_eq = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break

        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + c_buy))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq

        if d == i1_cut or (mode == "close_n" and d >= min(ent_t + hb - 1, i1_cut) and ht[d, m] and (not bool(is_dt[d, m]))):
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = d
            break

        if not pending and mode not in ("close_n", "open_n"):
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            age = d - ent_t + 1
            zt_d = bool(is_zt[d, m])
            if not (zt_d and age < hb + zt_ride):
                win = ac_ff[max(0, d - 4) : d + 1, m]
                fin = np.isfinite(win) & (win > 0)
                m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                trig_trail = use_trail and (not zt_d) and (age >= min_age) and (pk >= pk_thr) and (cr < pk - dd_thr) and ((not use_m5) or (cur_ac < m5 * m5_fac))
                trig_hb = age >= hb
                trig_extra = False
                if not zt_d:
                    if stop_loss is not None and cr <= float(stop_loss):
                        trig_extra = True
                    bo = c.get("blowoff")
                    if bo and age >= 2 and avm20_mat is not None and float(avm20_mat[d, m]) >= float(c.get("bo_avm", 2.0)) and cr >= float(c.get("bo_pk", 0.10)):
                        op_d = float(ao[d, m]) if np.isfinite(ao[d, m]) and ao[d, m] > 0 else cur_ac
                        hi_d = float(ah[d, m]) if np.isfinite(ah[d, m]) else cur_ac
                        lo_d = float(al[d, m]) if np.isfinite(al[d, m]) else cur_ac
                        shad = (hi_d - max(op_d, cur_ac)) / max(cur_ac, 1e-6)
                        clv_d = (cur_ac - lo_d) / max(hi_d - lo_d, 1e-6)
                        is_yin = (cur_ac < op_d) or (clv_d <= float(c.get("bo_clv", 0.40)))
                        is_shad = shad >= float(c.get("bo_shad", 0.04))
                        trig_extra = trig_extra or (is_yin if bo == "yin" else (is_shad if bo == "shad" else (is_yin or is_shad)))
                if trig_trail or trig_hb or trig_extra:
                    pending = True

    net_r = float((ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r


def prep_cands_pool(
    cands_df: pd.DataFrame, px: dict[str, Any], end_date: str = FULL_HI, excl_924: bool = True,
) -> pd.DataFrame:
    """Strictly map candidate pool to l50_px indices (asserts 100% code6 & sig_date coverage; zero silent drops)."""
    if cands_df.empty:
        return pd.DataFrame()
    d2i, c2m, dates = px["d2i"], px["c2m"], px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    df = cands_df.copy()
    df["sig_date"] = df["sig_date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df[df["sig_date"] <= end_date].copy()
    if df.empty:
        return df

    # Hard assertion: 100% non-BJ code coverage & date coverage (no silent dict.get drops)
    bj_bad = df["code6"].map(w0m._is_bj)
    if bj_bad.any():
        raise ValueError(f"BJ_LEAK_IN_CANDS: {df.loc[bj_bad, 'code6'].unique()[:5].tolist()}")
    miss_d = sorted(set(df["sig_date"]) - set(d2i))
    if miss_d:
        raise KeyError(f"STRICT_DATE_COVERAGE_FAIL: {len(miss_d)} missing dates e.g. {miss_d[:5]}")
    miss_c = sorted(set(df["code6"]) - set(c2m))
    if miss_c:
        raise KeyError(f"STRICT_CODE_COVERAGE_FAIL: {len(miss_c)} missing codes e.g. {miss_c[:5]}")

    df["sig_ti"] = df["sig_date"].map(d2i).astype(np.int32)
    df["ent_ti"] = df["sig_ti"] + 1
    df["j"] = df["code6"].map(c2m).astype(np.int32)
    df = df[df["ent_ti"] < i1_cut].copy()
    if excl_924:
        df = df[~((df["sig_date"] >= CUTOFF_924_LO) & (df["sig_date"] <= CUTOFF_924_HI))].copy()
    if df.empty:
        return df

    et_a, j_a = df["ent_ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32)
    ao, buy_o = px["ao"], px["buyable_open"]
    df = df.loc[buy_o[et_a, j_a] & np.isfinite(ao[et_a, j_a]) & (ao[et_a, j_a] > 0)].copy()
    if df.empty:
        return df
    df["ent_date"] = dates[df["ent_ti"].to_numpy(np.int32)]
    if excl_924:
        df = df[~((df["ent_date"] >= CUTOFF_924_LO) & (df["ent_date"] <= CUTOFF_924_HI))].copy()
    if "tie" not in df.columns:
        df["tie"] = 0.0
    if "exit_mode" not in df.columns:
        df["exit_mode"] = "l52_trail"
    if "branch" not in df.columns:
        df["branch"] = "UNK"
    df = df.sort_values(
        ["ent_ti", "score", "tie", "code6"], ascending=[True, False, False, True], kind="mergesort",
    ).drop_duplicates(["ent_ti", "code6"], keep="first").reset_index(drop=True)
    return df


def build_l53_cands_df(
    df: pd.DataFrame, mkt_map: dict[str, float],
    sc_vec: np.ndarray, br_vec: np.ndarray, hd_vec: np.ndarray,
    tr_vec: np.ndarray, tie_vec: np.ndarray, veto_vec: np.ndarray | None,
    end_date: str = FULL_HI, sweet_lo: float = -2.0, sweet_hi: float = 4.5, thr: float = 95.0,
) -> pd.DataFrame:
    """Build L5.3 candidate DataFrame matching exact l50_referee ranking."""
    ds = df["date"].astype(str).str[:10].to_numpy()
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    veto = np.zeros(len(df), dtype=bool) if veto_vec is None else np.asarray(veto_vec, dtype=bool)
    m = np.isfinite(sc_vec) & (sc_vec >= thr) & buy_ok & (~veto) & (gap >= sweet_lo) & (gap <= sweet_hi) & (ds <= end_date)
    if not m.any():
        return pd.DataFrame()
    return pd.DataFrame({
        "sig_date": ds[m],
        "code6": df["code6"].astype(str).str.zfill(6).to_numpy()[m],
        "name": df["name"].astype(str).to_numpy()[m],
        "score": tr_vec[m].astype(np.float64) * 1000.0 + sc_vec[m],
        "raw_score": sc_vec[m].astype(np.float64),
        "tier": tr_vec[m].astype(np.int32),
        "tie": np.nan_to_num(tie_vec[m].astype(np.float64), nan=0.0),
        "hold_d": hd_vec[m].astype(np.int16),
        "exit_mode": "l52_trail",
        "branch": br_vec[m].astype(str),
        "mkt_yi": pd.Series(ds[m]).map(mkt_map).fillna(10000.0).to_numpy(np.float64),
    })


def _exit_cfg_for_mode(exit_mode: str, custom_cfg: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if custom_cfg is not None:
        return custom_cfg
    if exit_mode in ("l52_trail", "base"):
        return None
    if exit_mode == "close_n":
        return {"mode": "close_n"}
    if exit_mode == "open_n":
        return {"mode": "open_n"}
    if exit_mode == "fast_trail":
        return {"mode": "trail", "pk_thr": 0.12, "dd_thr": 0.06, "min_age": 2, "zt_ride": 2, "use_m5": False}
    if exit_mode == "fast_trail_sp":
        return {"mode": "trail", "pk_thr": 0.10, "dd_thr": 0.05, "min_age": 2, "zt_ride": 2, "use_m5": False}
    raise ValueError(f"Unknown exit_mode={exit_mode}")


def sim_ew(
    pool_df: pd.DataFrame, px: dict[str, Any], i1_cut: int, rt_bps: float,
    exit_cfg_by_branch: dict[str, dict[str, Any] | None] | None = None,
    avm20_mat: np.ndarray | None = None, tcache: dict[Any, Any] | None = None,
    excl_924: bool = True,
) -> tuple[np.ndarray, pd.DataFrame, dict[int, tuple[int, np.ndarray, float, int]]]:
    """Causal daily equal-weight simulator on Top1 picks per entry day."""
    dates = px["dates"]
    Tw = i1_cut + 1
    cb, cs = calc_fee_rates(rt_bps)
    cache = {} if tcache is None else tcache
    if pool_df.empty:
        return np.zeros(Tw, dtype=np.float64), pd.DataFrame(), {}

    top1 = pool_df.drop_duplicates("ent_ti", keep="first").reset_index(drop=True)
    day_r: list[list[float]] = [[] for _ in range(Tw)]
    traces: dict[int, tuple[int, np.ndarray, float, int]] = {}
    recs: list[dict[str, Any]] = []
    cfg_tag = json.dumps(exit_cfg_by_branch, sort_keys=True) if exit_cfg_by_branch else ""

    for r in top1.itertuples(index=False):
        et, sti, mj, hb = int(r.ent_ti), int(r.sig_ti), int(r.j), int(r.hold_d)
        if et >= i1_cut:
            continue
        if excl_924 and (CUTOFF_924_LO <= str(dates[et]) <= CUTOFF_924_HI):
            continue
        br = str(r.branch)
        exm = str(r.exit_mode)
        ecfg = _exit_cfg_for_mode(exm, (exit_cfg_by_branch or {}).get(br))
        ck = (mj, et, hb, exm, cfg_tag, float(rt_bps))
        if ck not in cache:
            cache[ck] = trace_trade(px, mj, et, i1_cut, hb, cb, cs, ecfg, avm20_mat)
        ex_t, dr_t, net_r = cache[ck]
        traces[et] = (ex_t, dr_t, net_r, sti)
        for si, rv in enumerate(dr_t):
            if et + si < Tw:
                day_r[et + si].append(float(rv))
        recs.append({
            "et": et, "ex_t": int(ex_t), "sig_ti": sti, "j": mj,
            "sig_date": str(r.sig_date), "entry_date": str(dates[et]),
            "exit_date": str(dates[min(ex_t, i1_cut)]), "code6": str(r.code6),
            "name": str(getattr(r, "name", "")), "branch": br, "hold_d": hb,
            "exit_mode": exm, "ret": float(net_r),
        })
    p_ew = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
    return p_ew, pd.DataFrame(recs), traces


def sim_2slot(
    pool_df: pd.DataFrame, px: dict[str, Any], i0: int, i1_cut: int, rt_bps: float,
    exit_cfg_by_branch: dict[str, dict[str, Any] | None] | None = None,
    avm20_mat: np.ndarray | None = None, tcache: dict[Any, Any] | None = None,
    excl_924: bool = True,
) -> tuple[np.ndarray, pd.DataFrame, list[tuple[int, int, np.ndarray, float]]]:
    """Causal 2-slot (50%/slot) simulator matching w1a/w2a/w2b parity with direct ExTopK support."""
    dates = px["dates"]
    Tw = i1_cut + 1
    cb, cs = calc_fee_rates(rt_bps)
    cache = {} if tcache is None else tcache
    if pool_df.empty:
        return np.zeros(Tw, dtype=np.float64), pd.DataFrame(), []

    pool_by_ent: dict[int, list[tuple[int, int, int, str, str, str]]] = {}
    for et, g in pool_df.groupby("ent_ti", sort=False):
        pool_by_ent[int(et)] = [
            (int(r.sig_ti), int(r.j), int(r.hold_d), str(r.exit_mode), str(r.branch), str(r.code6))
            for r in g.itertuples(index=False)
        ]

    slot_dr = np.zeros((2, Tw), dtype=np.float64)
    slots_free, slots_code = [i0, i0], [-1, -1]
    recs: list[dict[str, Any]] = []
    raw_slots: list[tuple[int, int, np.ndarray, float]] = []
    cfg_tag = json.dumps(exit_cfg_by_branch, sort_keys=True) if exit_cfg_by_branch else ""

    for t in range(i0, i1_cut):
        ds_t = str(dates[t])
        if excl_924 and (CUTOFF_924_LO <= ds_t <= CUTOFF_924_HI):
            continue
        free_s = [s for s in (0, 1) if t >= slots_free[s]]
        cands = pool_by_ent.get(t)
        if not free_s or not cands:
            continue
        held_m = {slots_code[s] for s in (0, 1) if t < slots_free[s]}
        picked = next((c for c in cands if c[0] >= i0 and c[1] not in held_m), None)
        if picked is None:
            continue
        s = free_s[0]
        sti, mj, hb, exm, br, c6 = picked
        ecfg = _exit_cfg_for_mode(exm, (exit_cfg_by_branch or {}).get(br))
        ck = (mj, t, hb, exm, cfg_tag, float(rt_bps))
        if ck not in cache:
            cache[ck] = trace_trade(px, mj, t, i1_cut, hb, cb, cs, ecfg, avm20_mat)
        ex_t, dr_t, net_r = cache[ck]
        dur = min(len(dr_t), Tw - t)
        slot_dr[s, t : t + dur] = dr_t[:dur]
        slots_free[s], slots_code[s] = int(ex_t) + 1, mj
        recs.append({"et": t, "ex_t": int(ex_t), "j": mj, "code6": c6, "branch": br,
                     "entry_date": ds_t, "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(net_r)})
        raw_slots.append((s, t, dr_t[:dur], float(net_r)))
    return 0.5 * slot_dr[0] + 0.5 * slot_dr[1], pd.DataFrame(recs), raw_slots


def _check_eod_exit_signal(
    pos: dict[str, Any], px: dict[str, Any], t: int, cur_ac: float,
    avm20_mat: np.ndarray | None,
) -> bool:
    """Strictly causal EOD exit signal check for next-day open exit (pending=True)."""
    m, age, hb = pos["m"], t - pos["ent_t"] + 1, pos["hb"]
    cr = cur_ac / pos["px_in"] - 1.0
    pos["pk"] = max(pos["pk"], cr)
    zt_d = bool(px["is_zt"][t, m])
    ecfg = pos.get("ecfg")
    if ecfg is None:
        if zt_d and age < hb + 3:
            return False
        win = px["ac_ff"][max(0, t - 4) : t + 1, m]
        fin = np.isfinite(win) & (win > 0)
        m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
        return bool((not zt_d and age >= 4 and pos["pk"] >= 0.20 and cr < pos["pk"] - 0.09 and cur_ac < m5 * 0.998) or (age >= hb))

    mode = str(ecfg.get("mode", "trail"))
    if mode in ("close_n", "open_n"):
        return False
    zt_ride = int(ecfg.get("zt_ride", 3))
    if zt_d and age < hb + zt_ride:
        return False
    win = px["ac_ff"][max(0, t - 4) : t + 1, m]
    fin = np.isfinite(win) & (win > 0)
    m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
    use_m5 = bool(ecfg.get("use_m5", True))
    use_trail = bool(ecfg.get("use_trail", True))
    trig_trail = (
        use_trail and (not zt_d) and (age >= int(ecfg.get("min_age", 4)))
        and (pos["pk"] >= float(ecfg.get("pk_thr", 0.20)))
        and (cr < pos["pk"] - float(ecfg.get("dd_thr", 0.09)))
        and ((not use_m5) or (cur_ac < m5 * float(ecfg.get("m5_fac", 0.998))))
    )
    trig_hb = age >= hb
    trig_extra = False
    if not zt_d:
        sl = ecfg.get("stop_loss", None)
        if sl is not None and cr <= float(sl):
            trig_extra = True
        bo = ecfg.get("blowoff")
        if bo and age >= 2 and avm20_mat is not None and float(avm20_mat[t, m]) >= float(ecfg.get("bo_avm", 2.0)) and cr >= float(ecfg.get("bo_pk", 0.10)):
            op_d = float(px["ao"][t, m]) if np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0 else cur_ac
            hi_d = float(px["ah"][t, m]) if np.isfinite(px["ah"][t, m]) else cur_ac
            lo_d = float(px["al"][t, m]) if np.isfinite(px["al"][t, m]) else cur_ac
            shad = (hi_d - max(op_d, cur_ac)) / max(cur_ac, 1e-6)
            clv_d = (cur_ac - lo_d) / max(hi_d - lo_d, 1e-6)
            is_yin = (cur_ac < op_d) or (clv_d <= float(ecfg.get("bo_clv", 0.40)))
            is_shad = shad >= float(ecfg.get("bo_shad", 0.04))
            trig_extra = trig_extra or (is_yin if bo == "yin" else (is_shad if bo == "shad" else (is_yin or is_shad)))
    return bool(trig_trail or trig_hb or trig_extra)


def _pool_to_top1_map(pool_df: pd.DataFrame) -> dict[int, dict[str, Any]]:
    if pool_df is None or pool_df.empty:
        return {}
    t1 = pool_df.drop_duplicates("ent_ti", keep="first")
    return {
        int(r.ent_ti): {
            "sig_ti": int(r.sig_ti), "j": int(r.j), "hold_d": int(r.hold_d),
            "exit_mode": str(r.exit_mode), "branch": str(r.branch), "code6": str(r.code6),
        }
        for r in t1.itertuples(index=False)
    }


def sim_1slot(
    main_pool: pd.DataFrame, px: dict[str, Any], i0: int, i1_cut: int, rt_bps: float,
    filler_pool: pd.DataFrame | None = None,
    yield_mode: str = "none",
    eod_main_sig_tis: set[int] | None = None,
    yield_swap_slip_bps: float = 0.0,
    yield_entry_px_override: dict[tuple[int, str], float] | None = None,
    exit_cfg_by_branch: dict[str, dict[str, Any] | None] | None = None,
    avm20_mat: np.ndarray | None = None,
    excl_924: bool = True,
    assert_yield_active: bool = False,
    close_at_end: bool = True,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Unified 100% single-slot simulator with strict price checks & explicit yield modes."""
    dates, ht, ac_ff, is_dt, sell_o = px["dates"], px["ht"], px["ac_ff"], px["is_dt"], px["sellable_open"]
    cb, cs = calc_fee_rates(rt_bps)
    Tw = i1_cut - i0 + 1
    dr = np.zeros(Tw, dtype=np.float64)
    main_map = _pool_to_top1_map(main_pool)
    fill_raw = _pool_to_top1_map(filler_pool) if filler_pool is not None else {}
    fill_map = {et: v for et, v in fill_raw.items() if et not in main_map}

    if yield_mode == "theoretical_same0925":
        trig_sig_tis = {et - 1 for et in main_map if et > 0}
    elif yield_mode in ("causal_eod_same0925", "causal_eod_no_sameday_swap", "causal_eod_0930_override"):
        if eod_main_sig_tis is None:
            raise ValueError(f"yield_mode={yield_mode} requires eod_main_sig_tis")
        trig_sig_tis = set(eod_main_sig_tis)
    elif yield_mode == "none":
        trig_sig_tis = set()
    else:
        raise ValueError(f"Unsupported yield_mode={yield_mode}")

    trades: list[dict[str, Any]] = []
    stats = {
        "n_main": 0, "n_fill": 0, "n_yield_triggered": 0, "n_yield_executed": 0,
        "n_yield_blocked_dt_susp": 0, "n_yield_false_alarm": 0, "n_main_missed": 0,
        "px_lookups": 0, "px_valid": 0, "yield_coverage": 1.0,
    }
    cash, pos, last_ex = 1.0, None, -999

    for wt, t in enumerate(range(i0, i1_cut + 1)):
        ds_t = str(dates[t])
        prev_eq = 1.0 if wt == 0 else (cash if pos is None else pos["sh"] * pos["last_ac"])
        is_924 = excl_924 and (CUTOFF_924_LO <= ds_t <= CUTOFF_924_HI)
        just_yielded_today = False

        if pos is not None:
            m = pos["m"]
            ecfg = pos.get("ecfg")
            need_open = pos["pending"] or pos["yield_exit"] or (
                ecfg is not None and ecfg.get("mode") == "open_n" and t >= min(pos["ent_t"] + pos["hb"] - 1, i1_cut) and t > pos["ent_t"]
            )
            if need_open:
                if ht[t, m] and sell_o[t, m]:
                    ex_px = lookup_open_px_strict(px, t, m)
                    stats["px_lookups"] += 1; stats["px_valid"] += 1
                    proc = pos["sh"] * ex_px * (1.0 - cs)
                    was_yield = bool(pos["yield_exit"])
                    trades.append({
                        "et": pos["ent_t"], "ex_t": t, "j": m, "code6": pos["code6"],
                        "branch": pos["branch"], "src": pos["src"], "was_yield_exit": was_yield,
                        "entry_date": str(dates[pos["ent_t"]]), "exit_date": ds_t,
                        "ret": float(proc / pos["cb_val"] - 1.0),
                    })
                    cash = proc
                    pos = None
                    if was_yield:
                        stats["n_yield_executed"] += 1
                        just_yielded_today = True
                        if yield_mode == "causal_eod_no_sameday_swap":
                            last_ex = t
                        else:
                            last_ex = t - 1
                    else:
                        last_ex = t
                elif pos["yield_exit"]:
                    pos["yield_exit"] = False
                    stats["n_yield_blocked_dt_susp"] += 1

        if t < i1_cut and not is_924:
            if pos is None and (t - last_ex >= 1):
                picked, src = None, ""
                if t in main_map and main_map[t]["sig_ti"] >= i0:
                    picked, src = main_map[t], "MAIN"
                elif (not just_yielded_today) and (t in fill_map) and fill_map[t]["sig_ti"] >= i0:
                    picked, src = fill_map[t], "FILL"
                elif just_yielded_today and (t not in main_map):
                    stats["n_yield_false_alarm"] += 1
                if picked is not None:
                    m, hb_i, exm, br, c6 = picked["j"], picked["hold_d"], picked["exit_mode"], picked["branch"], picked["code6"]
                    px_e = lookup_open_px_strict(px, t, m)
                    stats["px_lookups"] += 1; stats["px_valid"] += 1
                    if just_yielded_today and src == "MAIN":
                        if yield_mode == "causal_eod_0930_override" and yield_entry_px_override is not None:
                            if (t, c6) not in yield_entry_px_override:
                                raise KeyError(f"STRICT_0930_PX_MISSING: ({dates[t]}, {c6})")
                            px_e = float(yield_entry_px_override[(t, c6)])
                        elif yield_swap_slip_bps > 0.0:
                            px_e = px_e * (1.0 + yield_swap_slip_bps / 10000.0)
                    ecfg = _exit_cfg_for_mode(exm, (exit_cfg_by_branch or {}).get(br))
                    pos = {
                        "m": m, "ent_t": t, "px_in": px_e, "cb_val": cash, "code6": c6,
                        "sh": (cash / (1.0 + cb)) / px_e, "last_ac": px_e, "pk": 0.0,
                        "pending": False, "yield_exit": False, "hb": hb_i, "exm": exm,
                        "ecfg": ecfg, "branch": br, "src": src,
                    }
                    cash = 0.0
                    stats["n_main" if src == "MAIN" else "n_fill"] += 1
            elif pos is not None and pos["src"] == "FILL" and t in main_map:
                stats["n_main_missed"] += 1

        if pos is not None:
            m = pos["m"]
            cur_ac = float(ac_ff[t, m]) if (ht[t, m] and np.isfinite(ac_ff[t, m]) and ac_ff[t, m] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            end_eq = pos["sh"] * cur_ac
            can_close = ht[t, m] and (not bool(is_dt[t, m]))
            age = t - pos["ent_t"] + 1
            ecfg = pos.get("ecfg")
            is_close_n = (ecfg is not None and ecfg.get("mode") == "close_n")
            if (t == i1_cut and close_at_end) or (is_close_n and age >= pos["hb"] and can_close and not pos["pending"]):
                proc = end_eq * (1.0 - cs)
                trades.append({
                    "et": pos["ent_t"], "ex_t": t, "j": m, "code6": pos["code6"],
                    "branch": pos["branch"], "src": pos["src"], "was_yield_exit": False,
                    "entry_date": str(dates[pos["ent_t"]]), "exit_date": ds_t,
                    "ret": float(proc / pos["cb_val"] - 1.0),
                })
                cash, pos, last_ex, end_eq = proc, None, t, proc
            elif t == i1_cut and (not close_at_end):
                trades.append({
                    "et": pos["ent_t"], "ex_t": t, "j": m, "code6": pos["code6"],
                    "branch": pos["branch"], "src": pos["src"], "was_yield_exit": False,
                    "entry_date": str(dates[pos["ent_t"]]), "exit_date": ds_t,
                    "ret": float(end_eq / pos["cb_val"] - 1.0),
                })
            elif not pos["pending"]:
                if _check_eod_exit_signal(pos, px, t, cur_ac, avm20_mat):
                    pos["pending"] = True
                if yield_mode != "none" and pos["src"] == "FILL" and (t in trig_sig_tis) and (not pos["pending"]):
                    pos["yield_exit"] = True
                    stats["n_yield_triggered"] += 1
        else:
            end_eq = cash
        dr[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    stats["yield_coverage"] = float(stats["px_valid"] / max(stats["px_lookups"], 1))
    assert stats["yield_coverage"] == 1.0, f"YIELD_COVERAGE_FAIL: {stats}"
    if assert_yield_active and yield_mode != "none" and len(fill_map) > 0:
        assert stats["n_yield_triggered"] > 0, f"YIELD_ZERO_TRIGGER: {stats}"
    return dr, pd.DataFrame(trades), stats


def sim_dual_sleeve(dr_main: np.ndarray, dr_sub: np.ndarray, w_main: float = 0.70, w_sub: float = 0.30) -> np.ndarray:
    """Daily rebalanced dual-sleeve blend (for Wave 4D multi-sleeve / independent account comparison)."""
    assert abs(w_main + w_sub - 1.0) < 1e-6 and len(dr_main) == len(dr_sub)
    return w_main * np.asarray(dr_main, dtype=np.float64) + w_sub * np.asarray(dr_sub, dtype=np.float64)


def slice_metrics_full(
    dates: np.ndarray, daily_ret: np.ndarray, c300: np.ndarray,
    trades_df: pd.DataFrame, lo: str, hi: str, excl_924: bool = True,
) -> dict[str, Any]:
    """Four-hard-numbers slice metrics: mult, CSI300 net excess, WR, mean/med, MDD, Calmar, direct ExTop1/3/5."""
    m = (dates >= lo) & (dates <= hi)
    if excl_924:
        m = m & ~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI))
    idx = np.flatnonzero(m)
    if not len(idx):
        return {
            "mult": 1.0, "mdd_pct": 0.0, "calmar": 0.0, "ex300_pct": 0.0,
            "wr_pct": 0.0, "mean_pct": 0.0, "med_pct": 0.0,
            "direct_ex1": 1.0, "direct_ex3": 1.0, "direct_ex5": 1.0, "n": 0,
        }
    dr = daily_ret[idx]
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    years = max(len(idx) / 242.0, 0.1)
    cagr = (mult ** (1.0 / years) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 0.1 else (cagr if cagr > 0 else 0.0)
    i0_c = max(0, int(idx[0]) - 1)
    cm = float(c300[idx[-1]] / max(c300[i0_c], 1e-9)) if len(c300) else 1.0
    ex300 = ((mult - 1.0) - (cm - 1.0)) * 100.0

    if trades_df is not None and not trades_df.empty:
        ed = trades_df["entry_date"].astype(str)
        mt = (ed >= lo) & (ed <= hi)
        if excl_924:
            mt = mt & ~((ed >= CUTOFF_924_LO) & (ed <= CUTOFF_924_HI))
        sub = trades_df[mt]
    else:
        sub = pd.DataFrame()
    n = int(len(sub))
    if n > 0:
        rets = sub["ret"].to_numpy(np.float64)
        wr = float((rets > 0).mean() * 100.0)
        mean_p = float(np.mean(rets) * 100.0)
        med_p = float(np.median(rets) * 100.0)
        sf = np.sort(1.0 + rets)
        ex1 = float(np.prod(sf[:-1])) if n > 1 else 1.0
        ex3 = float(np.prod(sf[:-3])) if n > 3 else 1.0
        ex5 = float(np.prod(sf[:-5])) if n > 5 else 1.0
    else:
        wr, mean_p, med_p, ex1, ex3, ex5 = 0.0, 0.0, 0.0, 1.0, 1.0, 1.0
    return {
        "mult": round(mult, 2), "mdd_pct": round(mdd, 2), "calmar": round(calmar, 2),
        "ex300_pct": round(ex300, 1), "wr_pct": round(wr, 1),
        "mean_pct": round(mean_p, 2), "med_pct": round(med_p, 2),
        "direct_ex1": round(ex1, 2), "direct_ex3": round(ex3, 2), "direct_ex5": round(ex5, 2), "n": n,
    }


def direct_ex_top_k_ew(
    traces: dict[int, tuple[int, np.ndarray, float, int]],
    dates: np.ndarray, c300: np.ndarray, lo: str, hi: str, k: int, excl_924: bool = True,
) -> float:
    """Direct ExTopK on EW (no substitute unlock)."""
    in_w = [(et, tr[2]) for et, tr in traces.items()
            if (lo <= str(dates[et]) <= hi) and (not excl_924 or not (CUTOFF_924_LO <= str(dates[et]) <= CUTOFF_924_HI))]
    if len(in_w) <= k:
        return 1.0
    drop_ets = {x[0] for x in sorted(in_w, key=lambda x: x[1], reverse=True)[:k]}
    Tw = len(dates)
    d_r: list[list[float]] = [[] for _ in range(Tw)]
    for et, (_, dr_t, _, _) in traces.items():
        if et in drop_ets:
            continue
        for si, rv in enumerate(dr_t):
            if et + si < Tw:
                d_r[et + si].append(float(rv))
    p_ex = np.array([float(np.mean(x)) if x else 0.0 for x in d_r], dtype=np.float64)
    return slice_metrics_full(dates, p_ex, c300, pd.DataFrame(), lo, hi, excl_924=excl_924)["mult"]


def direct_ex_top_k_2s(
    raw_slots: list[tuple[int, int, np.ndarray, float]],
    dates: np.ndarray, c300: np.ndarray, lo: str, hi: str, k: int, excl_924: bool = True,
) -> float:
    """Direct ExTopK on 2Slot realized trades (no substitute unlock)."""
    in_w = [(i, x[3]) for i, x in enumerate(raw_slots)
            if (lo <= str(dates[x[1]]) <= hi) and (not excl_924 or not (CUTOFF_924_LO <= str(dates[x[1]]) <= CUTOFF_924_HI))]
    if len(in_w) <= k:
        return 1.0
    drop_i = {z[0] for z in sorted(in_w, key=lambda z: z[1], reverse=True)[:k]}
    sdr = np.zeros((2, len(dates)), dtype=np.float64)
    for i, (s, t, seg, _) in enumerate(raw_slots):
        if i not in drop_i:
            sdr[s, t : t + len(seg)] = seg
    return slice_metrics_full(dates, 0.5 * sdr[0] + 0.5 * sdr[1], c300, pd.DataFrame(), lo, hi, excl_924=excl_924)["mult"]


def rerun_ex_top_k_1s(
    main_pool: pd.DataFrame, base_1s_trades: pd.DataFrame, px: dict[str, Any],
    i0: int, i1_cut: int, rt_bps: float, k: int,
    filler_pool: pd.DataFrame | None = None, yield_mode: str = "none",
    eod_main_sig_tis: set[int] | None = None,
    exit_cfg_by_branch: dict[str, dict[str, Any] | None] | None = None,
    avm20_mat: np.ndarray | None = None, excl_924: bool = True,
) -> float:
    """Reference control ONLY: mask top-k realized 1S trades and rerun (shows substitute-unlock inflation)."""
    if base_1s_trades.empty or len(base_1s_trades) <= k:
        return 1.0
    drop_ets = set(base_1s_trades.sort_values("ret", ascending=False)["et"].head(k).tolist())
    mp = main_pool[~main_pool["ent_ti"].isin(drop_ets)].copy()
    fp = filler_pool[~filler_pool["ent_ti"].isin(drop_ets)].copy() if (filler_pool is not None and not filler_pool.empty) else filler_pool
    dr, tdf, _ = sim_1slot(mp, px, i0, i1_cut, rt_bps, fp, yield_mode, eod_main_sig_tis, 0.0, None, exit_cfg_by_branch, avm20_mat, excl_924)
    dates, c300 = px["dates"], px["c300_c"]
    return slice_metrics_full(dates[i0 : i1_cut + 1], dr, c300[i0 : i1_cut + 1], tdf, str(dates[i0]), str(dates[i1_cut]), excl_924)["mult"]


def decompose_1s_delta(
    base_trades: pd.DataFrame, cand_trades: pd.DataFrame,
    lo: str = FULL_LO, hi: str = FULL_HI, excl_924: bool = True,
) -> dict[str, Any]:
    """Decompose 1S compounding ratio (cand/base) into same-entry exit delta vs filler additive vs clock-cascade shift."""
    def _filt(tdf: pd.DataFrame) -> pd.DataFrame:
        if tdf is None or tdf.empty:
            return pd.DataFrame(columns=["et", "entry_date", "code6", "ret", "src"])
        ed = tdf["entry_date"].astype(str)
        m = (ed >= lo) & (ed <= hi)
        if excl_924:
            m = m & ~((ed >= CUTOFF_924_LO) & (ed <= CUTOFF_924_HI))
        return tdf[m].copy()

    b, c = _filt(base_trades), _filt(cand_trades)
    b_map = {(int(r.et), str(r.code6)): float(r.ret) for r in b.itertuples(index=False)}
    c_map = {(int(r.et), str(r.code6)): (float(r.ret), str(getattr(r, "src", "MAIN"))) for r in c.itertuples(index=False)}

    same_keys = sorted(set(b_map) & set(c_map))
    only_b = sorted(set(b_map) - set(c_map))
    only_c = sorted(set(c_map) - set(b_map))

    b_mult = float(np.prod([1.0 + v for v in b_map.values()])) if b_map else 1.0
    c_mult = float(np.prod([1.0 + v[0] for v in c_map.values()])) if c_map else 1.0
    same_exit_ratio = float(np.prod([(1.0 + c_map[k][0]) / max(1.0 + b_map[k], 1e-6) for k in same_keys])) if same_keys else 1.0
    filler_only = [k for k in only_c if c_map[k][1] == "FILL"]
    main_shifted_in = [k for k in only_c if c_map[k][1] != "FILL"]
    filler_ratio = float(np.prod([1.0 + c_map[k][0] for k in filler_only])) if filler_only else 1.0
    cascade_in = float(np.prod([1.0 + c_map[k][0] for k in main_shifted_in])) if main_shifted_in else 1.0
    cascade_out = float(np.prod([1.0 + b_map[k] for k in only_b])) if only_b else 1.0
    cascade_ratio = cascade_in / max(cascade_out, 1e-9)

    return {
        "base_n": len(b_map), "cand_n": len(c_map), "same_n": len(same_keys),
        "only_base_n": len(only_b), "filler_added_n": len(filler_only), "main_shifted_in_n": len(main_shifted_in),
        "base_prod": round(b_mult, 2), "cand_prod": round(c_mult, 2),
        "total_ratio": round(c_mult / max(b_mult, 1e-9), 4),
        "same_trade_exit_ratio": round(same_exit_ratio, 4),
        "filler_additive_ratio": round(filler_ratio, 4),
        "clock_cascade_shift_ratio": round(cascade_ratio, 4),
        "zero_clock_cascade": bool(len(only_b) == 0 and len(main_shifted_in) == 0),
    }


def mc50_staggered_1s(
    main_pool: pd.DataFrame, px: dict[str, Any], lo: str, hi: str, rt_bps: float = 80.0,
    filler_pool: pd.DataFrame | None = None, yield_mode: str = "none",
    eod_main_sig_tis: set[int] | None = None,
    exit_cfg_by_branch: dict[str, dict[str, Any] | None] | None = None,
    avm20_mat: np.ndarray | None = None, ref_mults: list[float] | None = None,
) -> tuple[dict[str, Any], list[float]]:
    """50 staggered start offsets for 1S to strip start-date schedule luck."""
    dates, c300 = px["dates"], px["c300_c"]
    i0 = int(np.searchsorted(dates, lo, side="left"))
    i1 = int(np.searchsorted(dates, hi, side="right")) - 1
    offs = np.linspace(0, min(99, max(i1 - i0 - 10, 1)), 50, dtype=int) if (i1 - i0) > 150 else np.arange(min(50, max(i1 - i0 - 5, 1)), dtype=int)
    mults: list[float] = []
    for off in offs:
        ts = min(i0 + int(off), i1 - 1)
        dr, tdf, _ = sim_1slot(main_pool, px, ts, i1, rt_bps, filler_pool, yield_mode, eod_main_sig_tis, 0.0, None, exit_cfg_by_branch, avm20_mat, True)
        mults.append(slice_metrics_full(dates[ts : i1 + 1], dr, c300[ts : i1 + 1], tdf, str(dates[ts]), str(dates[i1]), True)["mult"])
    arr = np.asarray(mults, dtype=np.float64)
    beat = float(np.mean(arr > np.asarray(ref_mults, dtype=np.float64)) * 100.0) if (ref_mults is not None and len(ref_mults) == len(arr)) else 0.0
    return {
        "MC50_Med": round(float(np.median(arr)), 2), "MC50_P10": round(float(np.percentile(arr, 10)), 2),
        "MC50_P90": round(float(np.percentile(arr, 90)), 2), "Beat_Ref_Pct": round(beat, 1),
    }, mults


def run_joint50_perturbation(
    eval_fn: Callable[[dict[str, float]], dict[str, float]],
    base_params: dict[str, float], n_draws: int = 50, jitter: float = 0.10, seed: int = 42,
) -> dict[str, Any]:
    """Simultaneous ±10% joint parameter perturbation (50 draws) returning Med/P10/P90 & retention."""
    rng = np.random.default_rng(seed)
    base_res = eval_fn(dict(base_params))
    draws: list[dict[str, float]] = []
    for _ in range(n_draws):
        p = {k: float(v) * float(rng.uniform(1.0 - jitter, 1.0 + jitter)) for k, v in base_params.items()}
        draws.append(eval_fn(p))
    out: dict[str, Any] = {"n_draws": n_draws, "jitter": jitter, "base": base_res}
    for k, bv in base_res.items():
        vals = np.array([d[k] for d in draws], dtype=np.float64)
        out[k] = {
            "base": round(float(bv), 2), "med": round(float(np.median(vals)), 2),
            "p10": round(float(np.percentile(vals, 10)), 2), "p90": round(float(np.percentile(vals, 90)), 2),
            "retention_pct": round(float(np.median(vals) / bv * 100.0), 1) if bv > 0 else 0.0,
            "beat_zero_pct": round(float((vals > 0.0).mean() * 100.0), 1),
        }
    return out


def evaluate_full_report(
    pool_df: pd.DataFrame, px: dict[str, Any], label: str, group: str = "W4",
    filler_pool: pd.DataFrame | None = None, yield_mode: str = "none",
    eod_main_sig_tis: set[int] | None = None, yield_swap_slip_bps: float = 0.0,
    exit_cfg_by_branch: dict[str, dict[str, Any] | None] | None = None,
    avm20_mat: np.ndarray | None = None, end_date: str = FULL_HI,
    excl_924: bool = True, frictions: tuple[float, ...] = FRICTIONS,
    include_rerun_ex3: bool = True,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame], dict[str, Any]]:
    """Unified 4-hard-numbers reporter across EW/2S/1S, 80/120/150/200bps, direct ExTop1/3/5 & rerun Ex3."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, FULL_LO, side="left"))
    Tw = i1_cut + 1
    tcache: dict[Any, Any] = {}

    if filler_pool is not None and not filler_pool.empty:
        main_ets = set(pool_df["ent_ti"].tolist()) if not pool_df.empty else set()
        f_emp = filler_pool[~filler_pool["ent_ti"].isin(main_ets)].copy()
        comb_pool = pd.concat([pool_df, f_emp], ignore_index=True).sort_values(
            ["ent_ti", "score", "tie", "code6"], ascending=[True, False, False, True], kind="mergesort"
        ).reset_index(drop=True)
    else:
        comb_pool = pool_df

    row: dict[str, Any] = {"Spec": label, "Group": group, "Excl924": excl_924, "YieldMode": yield_mode}
    art_trades: dict[str, pd.DataFrame] = {}
    full_1s_stats: dict[str, Any] = {}

    for bps in frictions:
        bt = f"{int(bps)}"
        p_ew, ew_df, ew_tr = sim_ew(comb_pool, px, i1_cut, bps, exit_cfg_by_branch, avm20_mat, tcache, excl_924)
        s2_dr, s2_df, s2_raw = sim_2slot(comb_pool, px, i0_full, i1_cut, bps, exit_cfg_by_branch, avm20_mat, tcache, excl_924)
        if bps == 80.0:
            row["nDays"] = int(len(ew_df))
            art_trades["ew80"] = ew_df
            art_trades["s2_80"] = s2_df

        for wn, lo, hi in WINDOWS_ALL:
            if lo > end_date:
                continue
            hi_c = min(hi, end_date)
            i0_w = int(np.searchsorted(dates, lo, side="left"))
            i1_w = int(np.searchsorted(dates, hi_c, side="right")) - 1
            m_ew = slice_metrics_full(dates[:Tw], p_ew, c300[:Tw], ew_df, lo, hi_c, excl_924)
            m_2s = slice_metrics_full(dates[:Tw], s2_dr, c300[:Tw], s2_df, lo, hi_c, excl_924)
            dr1, t1_df, st1 = sim_1slot(
                pool_df, px, i0_w, i1_w, bps, filler_pool, yield_mode,
                eod_main_sig_tis, yield_swap_slip_bps, None, exit_cfg_by_branch, avm20_mat, excl_924,
                close_at_end=(hi_c == end_date),
            )
            m_1s = slice_metrics_full(dates[i0_w : i1_w + 1], dr1, c300[i0_w : i1_w + 1], t1_df, lo, hi_c, excl_924)
            if bps == 80.0 and wn == "FULL":
                art_trades["s1_80_full"] = t1_df
                full_1s_stats = st1
                row["1S_Yield_Trig"] = st1["n_yield_triggered"]
                row["1S_Yield_Exec"] = st1["n_yield_executed"]
                row["1S_Yield_FalseAlarm"] = st1["n_yield_false_alarm"]
                row["1S_Main_Missed"] = st1["n_main_missed"]
                row["1S_Fill_N"] = st1["n_fill"]
                row["1S_Px_Cov"] = st1["yield_coverage"]
            if bps == 80.0 and wn == "OOS26":
                art_trades["s1_80_oos26"] = t1_df

            for pfx, mm in [(f"{wn}_EW{bt}", m_ew), (f"{wn}_2S{bt}", m_2s), (f"{wn}_1S{bt}", m_1s)]:
                row[f"{pfx}_mult"] = mm["mult"]
                row[f"{pfx}_ex300"] = mm["ex300_pct"]
                row[f"{pfx}_mdd"] = mm["mdd_pct"]
                row[f"{pfx}_wr"] = mm["wr_pct"]
                row[f"{pfx}_mean"] = mm["mean_pct"]
                row[f"{pfx}_n"] = mm["n"]

            if wn in ("DEV25", "OOS26", "FULL") and bps in (80.0, 120.0):
                row[f"{wn}_EW{bt}_dEx1"] = direct_ex_top_k_ew(ew_tr, dates[:Tw], c300[:Tw], lo, hi_c, 1, excl_924)
                row[f"{wn}_EW{bt}_dEx3"] = direct_ex_top_k_ew(ew_tr, dates[:Tw], c300[:Tw], lo, hi_c, 3, excl_924)
                row[f"{wn}_EW{bt}_dEx5"] = direct_ex_top_k_ew(ew_tr, dates[:Tw], c300[:Tw], lo, hi_c, 5, excl_924)
                row[f"{wn}_2S{bt}_dEx3"] = direct_ex_top_k_2s(s2_raw, dates[:Tw], c300[:Tw], lo, hi_c, 3, excl_924)
                row[f"{wn}_2S{bt}_dEx5"] = direct_ex_top_k_2s(s2_raw, dates[:Tw], c300[:Tw], lo, hi_c, 5, excl_924)
                row[f"{wn}_1S{bt}_dEx1"] = m_1s["direct_ex1"]
                row[f"{wn}_1S{bt}_dEx3"] = m_1s["direct_ex3"]
                row[f"{wn}_1S{bt}_dEx5"] = m_1s["direct_ex5"]
                if include_rerun_ex3 and bps == 80.0 and wn == "FULL":
                    row["FULL_1S80_rerunEx3"] = rerun_ex_top_k_1s(
                        pool_df, t1_df, px, i0_w, i1_w, 80.0, 3, filler_pool, yield_mode,
                        eod_main_sig_tis, exit_cfg_by_branch, avm20_mat, excl_924,
                    )
    return row, art_trades, full_1s_stats


def verify_trades_decimal_parity(trades_df: pd.DataFrame, px: dict[str, Any]) -> dict[str, Any]:
    """Cross-verify executed trade entry/exit dates against raw a_daily + a_delisted_daily with Decimal ROUND_HALF_UP."""
    if trades_df is None or trades_df.empty:
        return {"n_checked": 0, "n_entry_violations": 0, "n_exit_violations": 0, "violations": []}
    need_c = set(trades_df["code6"].astype(str).str.zfill(6))
    need_d = set(trades_df["entry_date"].astype(str)) | set(trades_df["exit_date"].astype(str))
    # Also include prior trading days to compute exact Decimal limits from prev_close
    dates = px["dates"]
    d2i = px["d2i"]
    for d in list(need_d):
        if d in d2i and d2i[d] > 0:
            need_d.add(str(dates[d2i[d] - 1]))
    need_tk = {f"{c}.{'SH' if c.startswith(('6', '9')) else 'SZ'}" for c in need_c}
    frames = []
    for pq_p in (A_DAILY_PQ, A_DELIST_PQ):
        if not pq_p.exists():
            continue
        dfp = pd.read_parquet(pq_p, columns=["date", "ticker", "open", "high", "low", "close", "volume", "qfq_factor"])
        dfp = dfp[dfp["ticker"].astype(str).isin(need_tk)].copy()
        dfp["ds"] = pd.to_datetime(dfp["date"]).dt.strftime("%Y-%m-%d")
        dfp = dfp[dfp["ds"].isin(need_d)]
        if not dfp.empty:
            frames.append(dfp)
    raw = pd.concat(frames, ignore_index=True).drop_duplicates(["ds", "ticker"], keep="last") if frames else pd.DataFrame()
    rmap = {(str(r.ds), str(r.ticker)[:6]): r for r in raw.itertuples(index=False)} if not raw.empty else {}

    ent_v, ex_v = [], []
    for r in trades_df.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        m = lookup_code_idx_strict(px, c6)
        is20 = bool(px["board_id"][m] >= 2)
        for side, ds_s in [("ENTRY", str(r.entry_date)), ("EXIT", str(r.exit_date))]:
            ti = lookup_date_idx_strict(px, ds_s)
            rr = rmap.get((ds_s, c6))
            if rr is None or not (np.isfinite(rr.open) and rr.open > 0 and rr.volume > 0):
                (ent_v if side == "ENTRY" else ex_v).append({"side": side, "date": ds_s, "code6": c6, "reason": "SUSP_OR_MISSING_RAW"})
                continue
            prev_ds = str(dates[ti - 1]) if ti > 0 else ""
            rp = rmap.get((prev_ds, c6))
            if rp is not None and np.isfinite(rp.close) and rp.close > 0:
                qf_cur = float(rr.qfq_factor) if (np.isfinite(rr.qfq_factor) and rr.qfq_factor > 0) else 1.0
                qf_prv = float(rp.qfq_factor) if (np.isfinite(rp.qfq_factor) and rp.qfq_factor > 0) else 1.0
                adj_pc = float(rp.close) * (qf_cur / qf_prv)
                zt_px, dt_px = calc_limit_prices_decimal(adj_pc, is20, bool(px["is_st"][ti, m]), ds_s)
                if side == "ENTRY" and float(rr.open) >= zt_px - 1e-6:
                    ent_v.append({"side": side, "date": ds_s, "code6": c6, "open": float(rr.open), "zt_px": zt_px, "reason": "OPEN_AT_LIMIT_UP"})
                if side == "EXIT" and float(rr.open) <= dt_px + 1e-6 and ds_s != FULL_HI:
                    ex_v.append({"side": side, "date": ds_s, "code6": c6, "open": float(rr.open), "dt_px": dt_px, "reason": "OPEN_AT_LIMIT_DOWN"})
    return {"n_checked": len(trades_df), "n_entry_violations": len(ent_v), "n_exit_violations": len(ex_v), "violations": ent_v + ex_v}


def run_selftest() -> None:
    """Self-test parity against Wave 1A / Wave 2A / Wave 2B on L5.3 baseline."""
    t0 = time.time()
    ctx = load_unified_mother_and_px(FULL_HI, verify_trunc24=True, build_avm20=False)
    bun53 = ctx["bun53"]
    b52 = bun53["b52"]
    cands = build_l53_cands_df(bun53["df"], ctx["mkt_map"], bun53["sc53_pol_hyb"], b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"], FULL_HI)
    pool = prep_cands_pool(cands, ctx["px"], FULL_HI, excl_924=True)
    row, trades, _ = evaluate_full_report(pool, ctx["px"], "L53_POL_HYB_SELFTEST", "SELFTEST", include_rerun_ex3=True)
    dec_chk = verify_trades_decimal_parity(trades["s1_80_full"], ctx["px"])

    # Hard assertions against Wave 1A / 2A / 2B exact parity
    checks = [
        ("nDays == 243", row["nDays"] == 243, row["nDays"]),
        ("DEV25_EW80 == 59.29", abs(row["DEV25_EW80_mult"] - 59.29) < 0.02, row["DEV25_EW80_mult"]),
        ("DEV25_2S80 == 27.82", abs(row["DEV25_2S80_mult"] - 27.82) < 0.02, row["DEV25_2S80_mult"]),
        ("DEV25_1S80 == 104.63", abs(row["DEV25_1S80_mult"] - 104.63) < 0.02, row["DEV25_1S80_mult"]),
        ("OOS26_EW80 == 2.61", abs(row["OOS26_EW80_mult"] - 2.61) < 0.02, row["OOS26_EW80_mult"]),
        ("OOS26_2S80 == 2.66", abs(row["OOS26_2S80_mult"] - 2.66) < 0.02, row["OOS26_2S80_mult"]),
        ("OOS26_1S80 == 4.52", abs(row["OOS26_1S80_mult"] - 4.52) < 0.02, row["OOS26_1S80_mult"]),
        ("FULL_EW80 == 154.71", abs(row["FULL_EW80_mult"] - 154.71) < 0.02, row["FULL_EW80_mult"]),
        ("FULL_2S80 == 73.90", abs(row["FULL_2S80_mult"] - 73.90) < 0.02, row["FULL_2S80_mult"]),
        ("FULL_1S80 == 442.31", abs(row["FULL_1S80_mult"] - 442.31) < 0.02, row["FULL_1S80_mult"]),
        ("FULL_EW80_dEx3 == 100.00", abs(row["FULL_EW80_dEx3"] - 100.00) < 0.02, row["FULL_EW80_dEx3"]),
        ("FULL_1S80_dEx3 == 154.74", abs(row["FULL_1S80_dEx3"] - 154.74) < 0.02, row["FULL_1S80_dEx3"]),
        ("FULL_1S80_dEx5 == 88.04", abs(row["FULL_1S80_dEx5"] - 88.04) < 0.02, row["FULL_1S80_dEx5"]),
        ("1S_Px_Cov == 1.0", row["1S_Px_Cov"] == 1.0, row["1S_Px_Cov"]),
        ("Decimal limit parity 0 viol", dec_chk["n_entry_violations"] == 0 and dec_chk["n_exit_violations"] == 0, dec_chk),
    ]
    for nm, ok, val in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {nm:28s} -> {val}", flush=True)
    assert all(ok for _, ok, _ in checks), "SELFTEST PARITY FAILED!"
    print(f"[SELFTEST PASS] FULL_1S80_dEx3={row['FULL_1S80_dEx3']}x vs rerunEx3={row['FULL_1S80_rerunEx3']}x | elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
