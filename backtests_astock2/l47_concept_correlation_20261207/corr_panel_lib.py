#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""corr_panel_lib.py — Strictly PIT, zero-survivorship-bias 60-concept return panel builder."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import gc
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
DATA_DIR = SIM_DIR / "data"
UPG_DIR = SIM_DIR / "backtests_astock2/l47_zsxq_theme_upgrade_20261207"
V3_DIR = SIM_DIR / "backtests_astock/v3_long_term_strategy"
W8_CACHE = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild/_cache"
RES_CACHE = SIM_DIR / "backtests_astock/rd_money_info_mainline_resonance_20261203/_cache"
OUT_DIR = Path(__file__).resolve().parent

for _p in (str(UPG_DIR), str(V3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l41_theme_taxonomy as tax  # noqa: E402
import zsxq_theme_lib as ztl  # noqa: E402
import dominant_concept_bt_lib as dlib  # noqa: E402
import dual_fusion_bt_lib as flib  # noqa: E402


def load_price_and_st_panel(cutoff: str = "2026-12-04") -> dict[str, Any]:
    """Load strictly PIT, zero-survivorship-bias daily returns 2021-01-04..cutoff."""
    npz = np.load(RES_CACHE / "stock_theme_pit_20261202.npz", allow_pickle=True)
    codes = npz["codes"].astype("<U6")
    sub_ids = [str(x) for x in npz["sub_ids"]]
    sub_names = [str(x) for x in npz["sub_names"]]
    cal_npz = npz["cal"].astype("<U10")
    sub_mask_npz = npz["sub_mask"].astype(np.uint64)
    npz.close()
    assert tuple(sub_ids) == tax.SUB_THEME_IDS, "Canonical 60 SUB_THEME_IDS mismatch!"

    mt = np.load(W8_CACHE / "w8_px_meta_20261202.npz", allow_pickle=False)
    is_st_w8 = mt["is_st"].astype(bool)
    mt.close()

    cols = ["date", "ticker", "open", "close", "adj_close", "volume", "amount"]
    flt = (ds.field("date") >= pd.Timestamp("2020-10-15")) & (ds.field("date") <= pd.Timestamp(cutoff))
    p_act = ds.dataset(DATA_DIR / "cn_hk_price_db/a_daily.parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    p_act["dl"] = 0
    parts = [p_act]
    p_del = ds.dataset(DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    if not p_del.empty:
        p_del["dl"] = 1
        parts.append(p_del)
    raw = pd.concat(parts, ignore_index=True)
    del parts, p_act, p_del

    raw["c6"] = raw["ticker"].astype(str).str[:6]
    raw["dt"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw[
        raw["ticker"].str.endswith((".SH", ".SZ"))
        & raw["c6"].str.startswith(("00", "30", "60", "688", "689"))
        & (raw["close"] > 0)
    ].sort_values(["c6", "dt", "dl"], kind="mergesort").drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)

    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    cal_all = sorted(raw["dt"].unique().tolist())
    cal = np.array([d for d in cal_all if d >= "2021-01-04"], dtype="<U10")
    d2i_all = {d: i for i, d in enumerate(cal_all)}
    t_off = d2i_all[str(cal[0])]
    T_all, T, N = len(cal_all), len(cal), len(codes)

    jj_a = raw["c6"].map(c2j).fillna(-1).to_numpy(np.int32)
    keep = jj_a >= 0
    raw = raw.iloc[keep].reset_index(drop=True)
    jj_a = jj_a[keep]
    ti_a = raw["dt"].map(d2i_all).to_numpy(np.int32)

    ac_a = np.full((T_all, N), np.nan, dtype=np.float64)
    amt_a = np.zeros((T_all, N), dtype=np.float64)
    ht_a = np.zeros((T_all, N), dtype=bool)
    ac_u = np.where(raw["adj_close"].notna() & (raw["adj_close"].to_numpy(np.float64) > 0),
                    raw["adj_close"].to_numpy(np.float64), raw["close"].to_numpy(np.float64))
    ac_a[ti_a, jj_a] = ac_u
    amt_a[ti_a, jj_a] = raw["amount"].fillna(0.0).to_numpy(np.float64) / 1e8
    ht_a[ti_a, jj_a] = (raw["volume"].to_numpy(np.float64) > 0) & (raw["open"].to_numpy(np.float64) > 0)
    del raw, ti_a, jj_a, ac_u, keep

    ac_ff = pd.DataFrame(ac_a).ffill().to_numpy(np.float64)
    pac_a = np.full((T_all, N), np.nan, dtype=np.float64)
    pac_a[1:] = ac_ff[:-1]
    amt_ff = pd.DataFrame(np.where(ht_a & (amt_a > 0), amt_a, np.nan)).ffill().fillna(0.0).to_numpy(np.float64)
    prev_amt_a = np.zeros((T_all, N), dtype=np.float64)
    prev_amt_a[1:] = amt_ff[:-1]
    cum_obs = np.cumsum(ht_a.astype(np.int32), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret1_a = np.where(ht_a & (pac_a > 0), ac_a / pac_a - 1.0, np.nan)

    is_st = np.zeros((T, N), dtype=bool)
    n_w8 = min(T, len(cal_npz))
    is_st[:n_w8] = is_st_w8[:n_w8]
    if T > n_w8:
        is_st[n_w8:] = is_st_w8[-1]
        con_n = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
        rows = con_n.execute(
            "SELECT sec_code, pub_datetime_cst, title, sec_name FROM notices "
            "WHERE substr(pub_datetime_cst, 1, 10) > ? AND substr(pub_datetime_cst, 1, 10) <= ? "
            "AND (sec_name LIKE '%ST%' OR title LIKE '%风险警示%' OR title LIKE '%退市整理%' OR title LIKE '%撤销%')",
            (str(cal_npz[-1]), cutoff),
        ).fetchall()
        con_n.close()
        for sc, pdt, ttl, snm in rows:
            j = c2j.get(str(sc or "").zfill(6))
            if j is not None:
                ti_s = bisect.bisect_left(cal.tolist(), str(pdt)[:10])
                if ti_s < T:
                    if ("ST" in str(snm or "") or "风险警示" in str(ttl or "")) and "撤销" not in str(ttl or ""):
                        is_st[ti_s:, j] = True
                    elif "撤销" in str(ttl or ""):
                        is_st[ti_s:, j] = False

    ret1 = ret1_a[t_off:]
    ht = ht_a[t_off:]
    list_ok = cum_obs[t_off:] >= 20
    prev_amt_yi = prev_amt_a[t_off:]
    valid_px = ht & (~is_st) & list_ok & np.isfinite(ret1)
    gc.collect()
    return {
        "cal": cal, "codes": codes, "sub_ids": sub_ids, "sub_names": sub_names,
        "cal_npz": cal_npz, "sub_mask_npz": sub_mask_npz,
        "ret1": ret1, "valid_px": valid_px, "prev_amt_yi": prev_amt_yi,
        "amt_yi": amt_a[t_off:], "is_st": is_st, "ht": ht,
    }


def build_pit_sub_masks(panel: dict[str, Any], cutoff: str = "2026-12-04") -> dict[str, Any]:
    """Build strictly PIT stock->60 SUB_THEME masks: orig + F5A_B6_PURITY60 overlay."""
    cal, codes = panel["cal"], panel["codes"]
    cal_npz, sub_mask_npz = panel["cal_npz"], panel["sub_mask_npz"]
    T, N = len(cal), len(codes)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    d2i = {str(d): i for i, d in enumerate(cal)}
    sub_to_idx = {s: i for i, s in enumerate(panel["sub_ids"])}

    sub_mask_orig = np.zeros((T, N), dtype=np.uint64)
    n_npz = min(T, len(cal_npz))
    sub_mask_orig[:n_npz] = sub_mask_npz[:n_npz]
    if T > n_npz:
        sub_mask_orig[n_npz:] = sub_mask_npz[-1]
        tail_lo = str(cal_npz[-1])
        con_z = sqlite3.connect(f"file:{DATA_DIR / 'zt_micro_tape_5y_pit.db'}?mode=ro", uri=True)
        zt_df = pd.read_sql_query(
            "SELECT trade_date, sec_code, plate_name, reason_desc FROM zt_micro_tape WHERE trade_date > ? AND trade_date <= ?",
            con_z, params=(tail_lo, cutoff),
        )
        con_z.close()
        for r in zt_df.itertuples(index=False):
            ti, j = d2i.get(str(r.trade_date)[:10]), c2j.get(str(r.sec_code).zfill(6))
            if ti is None or j is None:
                continue
            txt = f"{r.plate_name or ''}+{str(r.reason_desc or '').split('；')[0]}"
            for part in re.split(r"[+、,，；;()（）]", txt):
                for tid in tax.KPL_TO_SUB.get(part.strip(), []):
                    sub_mask_orig[ti:, j] |= np.uint64(1 << sub_to_idx[tid])
        kpl_p = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
        if kpl_p.exists():
            with open(kpl_p, encoding="utf-8") as fk:
                for line in fk:
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    dt_s = str(d.get("date", ""))[:10]
                    if dt_s <= tail_lo or dt_s > cutoff:
                        continue
                    ti = d2i.get(dt_s)
                    if ti is None:
                        continue
                    for p in d.get("plates", []):
                        tids = tax.KPL_TO_SUB.get(str(p.get("plate", "")).strip(), [])
                        for st in p.get("stocks", []):
                            j = c2j.get(str(st[0]).zfill(6))
                            if j is None:
                                continue
                            s_set = set(tids)
                            if len(st) > 2 and st[2]:
                                s_set.update(tax.KPL_TO_SUB.get(str(st[2]).strip(), []))
                            for tid in s_set:
                                sub_mask_orig[ti:, j] |= np.uint64(1 << sub_to_idx[tid])

    sub_mask_f5a = sub_mask_orig.copy()
    if cutoff < dlib.ZSXQ_LO:
        return {"sub_mask_orig": sub_mask_orig, "sub_mask_f5a": sub_mask_f5a, "rep_flag": np.zeros((T, N), dtype=bool)}

    clean_ex = dlib.build_has_clean_existing_matrix(cal, codes, sub_mask_orig, cutoff)
    plan = flib.compute_zsxq_plan_with_lead(cal, codes, cutoff, "top1_cross", 0.60, 0.0, clean_ex)
    rep_flag = plan["rep_flag"]
    rep_ids = plan["rep_ids"]

    fam_to_mem_idx = {
        fi: [sub_to_idx[m] for m in ztl.FAM_TO_MEMBERS[fid]]
        for fi, fid in enumerate(ztl.FAM_IDS)
    }
    fam_to_anc_idx = {fi: sub_to_idx[ztl.FAM_TO_ANCHOR[fid]] for fi, fid in enumerate(ztl.FAM_IDS)}

    raw_ev = pd.read_parquet(dlib.RAW_V2_EV_PQ)
    raw_ev = raw_ev[raw_ev["activation_date"].astype(str) <= cutoff].copy()
    raw_ev["ti"] = np.searchsorted(cal, raw_ev["activation_date"].astype(str).to_numpy(), side="left").astype(np.int32)
    raw_ev["j"] = raw_ev["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
    raw_ev = raw_ev[(raw_ev["ti"] < T) & (raw_ev["j"] >= 0)].sort_values(["j", "ti", "theme_idx"], kind="mergesort")

    # Build active raw sub-theme bitmask per (t, j) from ZSXQ
    raw_bits = np.zeros((T, N), dtype=np.uint64)
    for j, g in raw_ev.groupby("j", sort=False):
        cur_mask = 0
        ti_gs = list(g.groupby("ti", sort=False))
        for ig, (ti_s, tg) in enumerate(ti_gs):
            ti_e = int(ti_gs[ig + 1][0]) if ig + 1 < len(ti_gs) else T
            for r in tg.itertuples(index=False):
                cur_mask |= (1 << int(r.theme_idx))
            if ti_e > int(ti_s):
                raw_bits[int(ti_s):ti_e, int(j)] = np.uint64(cur_mask)

    rep_t, rep_j = np.flatnonzero(rep_flag.any(axis=1)), None
    ti_lo = int(np.searchsorted(cal, dlib.ZSXQ_LO, side="left"))
    for fi, m_idxs in fam_to_mem_idx.items():
        m_f = (rep_ids[:, :, 0] == fi) & rep_flag
        if not m_f.any():
            continue
        if len(m_idxs) == 1:
            sub_mask_f5a[m_f] = np.uint64(1 << m_idxs[0])
        else:
            mem_union = 0
            for si in m_idxs:
                mem_union |= (1 << si)
            anc_bit = np.uint64(1 << fam_to_anc_idx[fi])
            hits = raw_bits[m_f] & np.uint64(mem_union)
            sub_mask_f5a[m_f] = np.where(hits != 0, hits, anc_bit)

    return {"sub_mask_orig": sub_mask_orig, "sub_mask_f5a": sub_mask_f5a, "rep_flag": rep_flag, "plan": plan}


def compute_concept_return_panels(
    panel: dict[str, Any], sub_mask: np.ndarray, min_const: int = 3,
) -> dict[str, Any]:
    """Compute EW & AW daily concept returns, market-excess returns, and rolling k-day excess returns."""
    ret1 = panel["ret1"]
    vpx = panel["valid_px"]
    pamt = panel["prev_amt_yi"]
    T, N = ret1.shape
    KS = len(panel["sub_ids"])

    cnt_mkt = vpx.sum(axis=1)
    mkt_ew = np.where(cnt_mkt > 0, np.where(vpx, ret1, 0.0).sum(axis=1) / np.maximum(cnt_mkt, 1), 0.0)
    w_mkt = np.where(vpx & (pamt > 0), pamt, 0.0)
    w_mkt_s = w_mkt.sum(axis=1)
    mkt_aw = np.where(w_mkt_s > 0, (w_mkt * np.where(vpx, ret1, 0.0)).sum(axis=1) / np.maximum(w_mkt_s, 1e-12), mkt_ew)

    r_ew = np.full((T, KS), np.nan, dtype=np.float64)
    r_aw = np.full((T, KS), np.nan, dtype=np.float64)
    n_const = np.zeros((T, KS), dtype=np.int32)
    r_clean = np.where(vpx, ret1, 0.0)
    w_clean = np.where(vpx & (pamt > 0), pamt, 0.0)

    for s in range(KS):
        mem = vpx & ((sub_mask & (np.uint64(1) << np.uint64(s))) != 0)
        c_s = mem.sum(axis=1)
        n_const[:, s] = c_s
        ok = c_s >= min_const
        r_ew[ok, s] = np.where(mem[ok], r_clean[ok], 0.0).sum(axis=1) / c_s[ok]
        ws = np.where(mem, w_clean, 0.0)
        ws_sum = ws.sum(axis=1)
        ok_aw = ok & (ws_sum > 0)
        r_aw[ok_aw, s] = (ws[ok_aw] * r_clean[ok_aw]).sum(axis=1) / ws_sum[ok_aw]
        only_ew = ok & (~ok_aw)
        r_aw[only_ew, s] = r_ew[only_ew, s]

    ex_ew_1d = r_ew - mkt_ew[:, None]
    ex_aw_1d = r_aw - mkt_aw[:, None]

    def _roll_cum_excess(r_mat: np.ndarray, m_vec: np.ndarray, win: int) -> np.ndarray:
        df_r = pd.DataFrame(np.log1p(np.clip(r_mat, -0.99, 5.0)))
        cum_r = np.expm1(df_r.rolling(win, min_periods=win).sum().to_numpy(np.float64))
        s_m = pd.Series(np.log1p(np.clip(m_vec, -0.99, 5.0)))
        cum_m = np.expm1(s_m.rolling(win, min_periods=win).sum().to_numpy(np.float64))
        return cum_r - cum_m[:, None]

    return {
        "cal": panel["cal"],
        "sub_ids": panel["sub_ids"],
        "sub_names": panel["sub_names"],
        "n_const": n_const,
        "mkt_ew_1d": mkt_ew,
        "mkt_aw_1d": mkt_aw,
        "r_ew_1d": r_ew,
        "r_aw_1d": r_aw,
        "ex_ew_1d": ex_ew_1d,
        "ex_aw_1d": ex_aw_1d,
        "ex_ew_3d": _roll_cum_excess(r_ew, mkt_ew, 3),
        "ex_ew_5d": _roll_cum_excess(r_ew, mkt_ew, 5),
        "ex_ew_20d": _roll_cum_excess(r_ew, mkt_ew, 20),
    }
