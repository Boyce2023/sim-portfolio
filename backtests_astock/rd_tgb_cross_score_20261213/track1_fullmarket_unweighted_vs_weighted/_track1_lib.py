#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_track1_lib.py — Shared zero-leakage PIT loader, T+1/Simple2 simulator, and D15 metrics."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RD_DIR = SIM / "backtests_astock/rd_tgb_cross_score_20261213"
OUT_DIR = RD_DIR / "track1_fullmarket_unweighted_vs_weighted"

ROLLING_STOCK_PQ = RD_DIR / "rolling_pit_stock_scores.parquet"
ROLLING_THEME_PQ = RD_DIR / "rolling_pit_theme_scores.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
T2_PQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
FEE_RT = 0.0080

WINDOWS = [
    ("LONG", "2025-12-16", "2026-12-11"),
    ("DENSE", "2026-10-19", "2026-12-11"),
    ("LAST6", "2026-12-04", "2026-12-11"),
]

sys.path.insert(0, str(RD_DIR))
sys.path.insert(0, str(SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"))
from step0_build_rolling_pit_tgb import load_kpl_stock_themes_pit, resolve_stock_themes_pit  # noqa: E402
from _pit_tags import attach_sw_pit_fast, load_sw_pit_intervals  # noqa: E402


def load_csi300() -> tuple[dict[str, float], dict[str, float]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    c300_px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}
    dts = sorted(c300_px.keys())
    c300_ret = {
        dts[i]: (c300_px[dts[i]] / c300_px[dts[i - 1]] - 1.0)
        for i in range(1, len(dts))
        if c300_px[dts[i - 1]] > 0
    }
    return c300_px, c300_ret


def load_sfc_and_sim(min_load_dt: str = "2025-11-15") -> tuple[pd.DataFrame, list[str], dict[str, dict[str, Any]]]:
    cols = [
        "date", "code6", "mkt", "is_st", "open", "high", "low", "close", "pre_close",
        "adj_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "amt_yi", "turn_pct",
        "streak", "lhb_listed", "lhb_inst_net_yi", "lhb_youzi_net_yi",
        "lhb_quant_net_yi", "lhb_lasa_buy_pct",
    ]
    sfc = pq.read_table(SFC_PQ, columns=cols, filters=[("date", ">=", min_load_dt)]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"])].copy()
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["date", "code6"], keep="first").reset_index(drop=True)
    cal = sorted(sfc["date"].unique().tolist())
    d2i_cal = {d: i for i, d in enumerate(cal)}
    sfc["cal_di"] = sfc["date"].map(d2i_cal).astype(np.int32)
    sfc["amt_rk_pct"] = sfc.groupby("date")["amt_yi"].rank(pct=True)

    px_map: dict[str, dict[str, Any]] = {}
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        px_map[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "close": g["close"].to_numpy(float),
            "ac": g["adj_close"].to_numpy(float), "open_ret": g["open_ret"].fillna(0.0).to_numpy(float),
            "ret": g["ret"].fillna(0.0).to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_yizi": g["is_yizi"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "amt": g["amt_yi"].fillna(0.0).to_numpy(float),
            "is_20": str(c6).startswith(("30", "68")),
        }
    return sfc, cal, px_map


def sim_row_exits(
    dc: dict[str, Any], buy_date: str, c300_px: dict[str, float]
) -> dict[str, Any] | None:
    """Compute strictly causal T+1 close and Simple2 exits (80bps, defer yizi DT)."""
    k = dc["d2i"].get(buy_date)
    n = len(dc["dates"])
    if k is None or k < 1 or k + 1 >= n:
        return None
    if dc["amt"][k] <= 0 or dc["open"][k] <= 0 or dc["close"][k] <= 0:
        return None
    ao_k = float(dc["ac"][k] * (dc["open"][k] / dc["close"][k]))
    if not (ao_k > 0.0):
        return None
    d_prev = dc["dates"][k - 1]
    c300_base = c300_px.get(d_prev, 0.0)

    def _build_mtm(ex_i: int, ex_adj: float) -> list[tuple[str, float]]:
        pairs: list[tuple[str, float]] = []
        prev_p = ao_k
        for tk in range(k, ex_i + 1):
            dt_s = dc["dates"][tk]
            if tk < ex_i:
                ac_t = float(dc["ac"][tk]) if dc["ac"][tk] > 0 else prev_p
                pairs.append((dt_s, ac_t / prev_p))
                prev_p = ac_t
            else:
                pairs.append((dt_s, (ex_adj * (1.0 - FEE_RT)) / prev_p))
        return pairs

    # 1) T+1 close (exact match to step0_build_rolling_pit_tgb.py)
    ex1 = k + 1
    while ex1 < n - 1 and bool(dc["is_yizi"][ex1] and dc["is_dt"][ex1]):
        ex1 += 1
    t1_ed = dc["dates"][ex1]
    t1_adj = float(dc["ac"][ex1])
    r_t1 = ((t1_adj / ao_k) * (1.0 - FEE_RT) - 1.0) * 100.0
    ex300_t1 = r_t1 - (c300_px[t1_ed] / c300_base - 1.0) * 100.0 if (c300_base > 0 and t1_ed in c300_px) else np.nan
    t1_mtm = _build_mtm(ex1, t1_adj)

    # 2) Simple2: ZT hold else T+1 close
    if bool(dc["is_zt"][k]):
        m = k + 1
        while m < n - 1 and bool(dc["is_zt"][m]) and not (bool(dc["is_yizi"][m]) and bool(dc["is_dt"][m])):
            m += 1
        if bool(dc["is_yizi"][m]) and bool(dc["is_dt"][m]) and m < n - 1:
            while m < n - 1 and bool(dc["is_yizi"][m]) and bool(dc["is_dt"][m]):
                m += 1
            if not (bool(dc["is_yizi"][m]) and bool(dc["is_dt"][m])):
                s2_adj = float(dc["ac"][m] * (dc["open"][m] / dc["close"][m]))
                s2_eh = 925
            else:
                s2_adj = float(dc["ac"][m])
                s2_eh = 1500
        else:
            s2_adj = float(dc["ac"][m])
            s2_eh = 1500
        s2_ed = dc["dates"][m]
        r_s2 = ((s2_adj / ao_k) * (1.0 - FEE_RT) - 1.0) * 100.0
        ex300_s2 = r_s2 - (c300_px[s2_ed] / c300_base - 1.0) * 100.0 if (c300_base > 0 and s2_ed in c300_px) else np.nan
        s2_mtm = _build_mtm(m, s2_adj)
    else:
        s2_ed, s2_eh, r_s2, ex300_s2, s2_mtm = t1_ed, 1500, r_t1, ex300_t1, t1_mtm

    return {
        "t1_exit_date": t1_ed, "t1_exit_hhmm": 1500, "r_t1%": r_t1, "ex300_t1%": ex300_t1, "t1_mtm": t1_mtm,
        "s2_exit_date": s2_ed, "s2_exit_hhmm": s2_eh, "r_s2%": r_s2, "ex300_s2%": ex300_s2, "s2_mtm": s2_mtm,
    }


def _single_slot_mtm(
    sub_sorted: pd.DataFrame, cal: list[str], cal_d2i: dict[str, int], c300_ret: dict[str, float],
    lo: str, hi: str, ed_col: str, eh_col: str, ret_col: str, mtm_col: str,
) -> dict[str, Any]:
    i0 = int(np.searchsorted(cal, lo, side="left"))
    i1 = int(np.searchsorted(cal, hi, side="right")) - 1
    T = max(0, i1 - i0 + 1)
    c3_arr = np.array([c300_ret.get(cal[i], 0.0) for i in range(i0, i1 + 1)], dtype=float) if T > 0 else np.zeros(0)
    c3x = float(np.prod(1.0 + c3_arr)) if T > 0 else 1.0
    if sub_sorted.empty or T == 0:
        return {"slot_n": 0, "slot_wr%": np.nan, "slot_plr": np.nan, "slot_nav": 1.0,
                "c300_nav": round(c3x, 4), "nav_vs_c300_x": round(1.0 / max(c3x, 1e-9), 4),
                "slot_mdd%": 0.0, "slot_st1_nav": 1.0}

    bds = sub_sorted["buy_date"].to_numpy()
    eds = sub_sorted[ed_col].to_numpy()
    ehs = sub_sorted[eh_col].to_numpy(int)
    rets = sub_sorted[ret_col].to_numpy(float) / 100.0
    mtms = sub_sorted[mtm_col].tolist()

    def _pass(skip_idx: int = -1) -> tuple[np.ndarray, list[int], list[float]]:
        dm = np.ones(T, dtype=np.float64)
        cur_ed, cur_eh = "", 0
        t_idx, t_ret = [], []
        for idx in range(len(bds)):
            if idx == skip_idx:
                continue
            bd = str(bds[idx])
            if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and 925 > cur_eh):
                for ds, mv in mtms[idx]:
                    di_g = cal_d2i.get(ds, -1)
                    if i0 <= di_g <= i1:
                        dm[di_g - i0] *= mv
                t_idx.append(idx)
                t_ret.append(float(rets[idx]))
                cur_ed, cur_eh = str(eds[idx]), int(ehs[idx])
        return dm - 1.0, t_idx, t_ret

    dr, t_idx, t_ret = _pass(-1)
    nav_curve = np.cumprod(1.0 + dr)
    nav = float(nav_curve[-1])
    pk = np.maximum.accumulate(np.concatenate(([1.0], nav_curve)))[1:]
    mdd = float(np.min(nav_curve / pk - 1.0) * 100.0)
    ra = np.array(t_ret, dtype=float)
    w, l = ra[ra > 0], ra[ra <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-12 else (99.9 if len(w) else 0.0)

    st1_nav = nav
    if t_idx and (ra > 0).any():
        best_pos = int(np.argmax(ra))
        dr_s, _, _ = _pass(t_idx[best_pos])
        st1_nav = float(np.prod(1.0 + dr_s))

    return {
        "slot_n": len(t_idx),
        "slot_wr%": round(float((ra > 0).mean() * 100.0), 1) if len(ra) else np.nan,
        "slot_plr": round(plr, 2),
        "slot_nav": round(nav, 4),
        "c300_nav": round(c3x, 4),
        "nav_vs_c300_x": round(nav / max(c3x, 1e-9), 4),
        "slot_mdd%": round(mdd, 2),
        "slot_st1_nav": round(st1_nav, 4),
    }


def eval_d15_metrics(
    sub: pd.DataFrame, cal: list[str], cal_d2i: dict[str, int], c300_ret: dict[str, float],
    lo: str, hi: str, mode: str,
) -> dict[str, Any]:
    """Compute full D15 4-checks + strip-top-5 crowded/best + CSI300>-1.5% for mode in ('t1','s2')."""
    ret_col = f"r_{mode}%"
    ex_col = f"ex300_{mode}%"
    ed_col = f"{mode}_exit_date"
    eh_col = f"{mode}_exit_hhmm"
    mtm_col = f"{mode}_mtm"
    valid = sub[sub[ret_col].notna()].copy()
    if valid.empty:
        return {
            "n": 0, "days": 0, "wr%": np.nan, "pl_ratio": np.nan, "dew%": np.nan, "dew_ex300%": np.nan,
            "slot_n": 0, "slot_wr%": np.nan, "slot_plr": np.nan, "slot_nav": np.nan, "c300_nav": np.nan,
            "nav_vs_c300_x": np.nan, "slot_mdd%": np.nan, "slot_st1_nav": np.nan,
            "st5c_n": 0, "st5c_days": 0, "st5c_wr%": np.nan, "st5c_dew%": np.nan, "st5c_dew_ex300%": np.nan, "st5c_slot_nav": np.nan,
            "st5b_days": 0, "st5b_dew%": np.nan, "st5b_slot_nav": np.nan,
            "ind_n": 0, "ind_days": 0, "ind_wr%": np.nan, "ind_plr": np.nan, "ind_dew%": np.nan, "ind_dew_ex300%": np.nan, "ind_slot_nav": np.nan,
        }

    valid = valid.sort_values(["buy_date", "sig_amt_yi", "code6"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True)
    r = valid[ret_col].to_numpy(float)
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-12 else (99.9 if len(w) else 0.0)
    g_day = valid.groupby("buy_date", sort=False)
    dew_s = g_day[ret_col].mean()
    dex_s = g_day[ex_col].mean()
    slot = _single_slot_mtm(valid, cal, cal_d2i, c300_ret, lo, hi, ed_col, eh_col, ret_col, mtm_col)

    # Strip top-5 crowded days (by daily signal count)
    n_days = int(len(dew_s))
    if n_days > 5:
        cnt_df = pd.DataFrame({"buy_date": dew_s.index, "cnt": g_day.size().values, "dew": dew_s.values})
        top5c = set(cnt_df.sort_values(["cnt", "buy_date"], ascending=[False, True]).head(5)["buy_date"])
        v_c = valid[~valid["buy_date"].isin(top5c)].reset_index(drop=True)
        sc = _single_slot_mtm(v_c, cal, cal_d2i, c300_ret, lo, hi, ed_col, eh_col, ret_col, mtm_col)
        rc = v_c[ret_col].to_numpy(float)
        st5c = {
            "st5c_n": int(len(v_c)), "st5c_days": int(v_c["buy_date"].nunique()),
            "st5c_wr%": round(float((rc > 0).mean() * 100.0), 1),
            "st5c_dew%": round(float(v_c.groupby("buy_date")[ret_col].mean().mean()), 2),
            "st5c_dew_ex300%": round(float(v_c.groupby("buy_date")[ex_col].mean().mean()), 2),
            "st5c_slot_nav": sc["slot_nav"],
        }
        top5b = set(cnt_df.sort_values(["dew", "buy_date"], ascending=[False, True]).head(5)["buy_date"])
        v_b = valid[~valid["buy_date"].isin(top5b)].reset_index(drop=True)
        sb = _single_slot_mtm(v_b, cal, cal_d2i, c300_ret, lo, hi, ed_col, eh_col, ret_col, mtm_col)
        st5b = {
            "st5b_days": int(v_b["buy_date"].nunique()),
            "st5b_dew%": round(float(v_b.groupby("buy_date")[ret_col].mean().mean()), 2),
            "st5b_slot_nav": sb["slot_nav"],
        }
    else:
        st5c = {"st5c_n": 0, "st5c_days": 0, "st5c_wr%": np.nan, "st5c_dew%": np.nan, "st5c_dew_ex300%": np.nan, "st5c_slot_nav": np.nan}
        st5b = {"st5b_days": 0, "st5b_dew%": np.nan, "st5b_slot_nav": np.nan}

    # CSI 300 > -1.5% independent-stock days
    v_i = valid[valid["c300_buy_ret"] > -0.015].reset_index(drop=True)
    if v_i.empty:
        ind = {"ind_n": 0, "ind_days": 0, "ind_wr%": np.nan, "ind_plr": np.nan, "ind_dew%": np.nan, "ind_dew_ex300%": np.nan, "ind_slot_nav": np.nan}
    else:
        ri = v_i[ret_col].to_numpy(float)
        wi, li = ri[ri > 0], ri[ri <= 0]
        plri = float(wi.mean() / abs(li.mean())) if len(wi) and len(li) and abs(li.mean()) > 1e-12 else (99.9 if len(wi) else 0.0)
        si = _single_slot_mtm(v_i, cal, cal_d2i, c300_ret, lo, hi, ed_col, eh_col, ret_col, mtm_col)
        ind = {
            "ind_n": int(len(v_i)), "ind_days": int(v_i["buy_date"].nunique()),
            "ind_wr%": round(float((ri > 0).mean() * 100.0), 1), "ind_plr": round(plri, 2),
            "ind_dew%": round(float(v_i.groupby("buy_date")[ret_col].mean().mean()), 2),
            "ind_dew_ex300%": round(float(v_i.groupby("buy_date")[ex_col].mean().mean()), 2),
            "ind_slot_nav": si["slot_nav"],
        }

    return {
        "n": int(len(valid)), "days": n_days,
        "wr%": round(float((r > 0).mean() * 100.0), 1),
        "pl_ratio": round(plr, 2),
        "dew%": round(float(dew_s.mean()), 2),
        "dew_ex300%": round(float(dex_s.mean()), 2),
        **slot, **st5c, **st5b, **ind,
    }


def _map_theme_for_rows(
    df: pd.DataFrame, th_df: pd.DataFrame, kpl_map: dict, sw_map: dict
) -> pd.DataFrame:
    th_lkp: dict[str, dict[str, dict[str, Any]]] = {}
    for bd, g in th_df.groupby("buy_date", sort=False):
        th_lkp[str(bd)] = {str(r.canon_theme): r._asdict() for r in g.itertuples(index=False)}

    grades, snets, rnets, mains, fades = [], [], [], [], []
    for bd, sd, c6 in zip(df["buy_date"], df["sig_date"], df["code6"]):
        ths = resolve_stock_themes_pit(str(c6), str(sd), kpl_map, sw_map)
        day_th = th_lkp.get(str(bd), {})
        matched = [day_th[x] for x in ths if x in day_th]
        if not matched:
            grades.append("无题材提及")
            snets.append(0)
            rnets.append(0)
            mains.append(0)
            fades.append(0)
            continue
        gs = {str(x["th_strict_grade"]) for x in matched}
        if ("分歧" in gs) or (("主攻" in gs or "轮动观察" in gs) and ("退潮避坑" in gs)):
            tg = "分歧"
        elif "主攻" in gs:
            tg = "主攻"
        elif "退潮避坑" in gs:
            tg = "退潮避坑"
        elif "轮动观察" in gs:
            tg = "轮动观察"
        else:
            tg = "低置信参考"
        snet = (
            max((int(x["th_strict_net"]) for x in matched), default=0)
            if any(int(x["th_strict_net"]) > 0 for x in matched)
            else min((int(x["th_strict_net"]) for x in matched), default=0)
        )
        grades.append(tg)
        snets.append(snet)
        rnets.append(sum(int(x["th_raw_net"]) for x in matched))
        mains.append(int("主攻" in gs))
        fades.append(int("退潮避坑" in gs))

    out = df.copy()
    out["mapped_th_grade"] = grades
    out["mapped_th_strict_net"] = np.array(snets, dtype=np.int32)
    out["mapped_th_raw_net"] = np.array(rnets, dtype=np.int32)
    out["mapped_th_main"] = np.array(mains, dtype=np.int8)
    out["mapped_th_fade"] = np.array(fades, dtype=np.int8)
    return out


def _attach_exits_and_sig(
    df: pd.DataFrame, px_map: dict[str, dict[str, Any]], c300_px: dict[str, float],
    c300_ret: dict[str, float], sfc_sig: pd.DataFrame,
) -> pd.DataFrame:
    d = df.merge(sfc_sig, on=["sig_date", "code6"], how="left")
    ex_rows = [sim_row_exits(px_map[c6], bd, c300_px) if c6 in px_map else None for c6, bd in zip(d["code6"], d["buy_date"])]
    cols_def = {
        "t1_exit_date": "", "t1_exit_hhmm": 1500, "r_t1%_sim": np.nan, "ex300_t1%_sim": np.nan, "t1_mtm": None,
        "s2_exit_date": "", "s2_exit_hhmm": 1500, "r_s2%": np.nan, "ex300_s2%": np.nan, "s2_mtm": None,
    }
    for k, dv in cols_def.items():
        if k.startswith("r_") or k.startswith("ex300_"):
            d[k] = [float(x[k.replace("_sim", "")]) if x else dv for x in ex_rows]
        else:
            d[k] = [x[k] if x else dv for x in ex_rows]
    d["c300_buy_ret"] = d["buy_date"].map(lambda x: c300_ret.get(str(x), 0.0))
    d["sig_amt_yi"] = d["sig_amt_yi"].fillna(0.0)
    return d


def build_master_datasets(min_buy_dt: str = "2025-12-16") -> dict[str, Any]:
    c300_px, c300_ret = load_csi300()
    sfc, cal, px_map = load_sfc_and_sim(min_load_dt="2025-11-15")
    cal_d2i = {d: i for i, d in enumerate(cal)}
    prev_dt = {cal[i]: cal[i - 1] for i in range(1, len(cal))}

    st = pd.read_parquet(ROLLING_STOCK_PQ)
    st = st[st["buy_date"] >= min_buy_dt].copy().reset_index(drop=True)
    th_df = pd.read_parquet(ROLLING_THEME_PQ)
    kpl_map = load_kpl_stock_themes_pit()
    sw_map = load_sw_pit_intervals()

    g = sfc.groupby("code6", sort=False)
    sfc["p_date"] = g["date"].shift(1)
    sfc["p_streak"] = g["streak"].shift(1)
    sfc["p_is_zt"] = g["is_zt"].shift(1)
    sfc["p_is_st"] = g["is_st"].shift(1)
    sfc["p2_streak"] = g["streak"].shift(2)
    sfc["sig_date"] = sfc["date"].map(prev_dt)

    sfc_sig = sfc[[
        "date", "code6", "amt_yi", "turn_pct", "amt_rk_pct",
        "lhb_listed", "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct",
    ]].rename(columns={
        "date": "sig_date", "amt_yi": "sig_amt_yi", "turn_pct": "sig_turn_pct", "amt_rk_pct": "sig_amt_rk_pct",
        "lhb_listed": "sig_lhb_listed", "lhb_inst_net_yi": "sig_lhb_inst_net_yi",
        "lhb_youzi_net_yi": "sig_lhb_youzi_net_yi", "lhb_quant_net_yi": "sig_lhb_quant_net_yi",
        "lhb_lasa_buy_pct": "sig_lhb_lasa_buy_pct",
    })

    # 1) TGB-mentioned master
    tgb = _attach_exits_and_sig(st, px_map, c300_px, c300_ret, sfc_sig)
    chk = tgb[tgb["r_t1%"].notna() & tgb["r_t1%_sim"].notna()]
    max_diff = float((chk["r_t1%"] - chk["r_t1%_sim"]).abs().max())
    assert max_diff < 0.02, f"T+1 mismatch: {max_diff}"
    tgb["r_t1%"] = tgb["r_t1%_sim"]
    tgb["ex300_t1%"] = tgb["ex300_t1%_sim"]

    # 2) Full-market unbiased board cohorts
    m_ok = (
        (sfc["date"] >= min_buy_dt) & (sfc["p_date"] == sfc["sig_date"])
        & (~sfc["is_st"].fillna(True)) & (~sfc["p_is_st"].fillna(True))
        & (sfc["amt_yi"] > 0) & (sfc["open"] > 0) & (sfc["close"] > 0)
    )
    sub = sfc[m_ok].copy()
    is10 = sub["mkt"].isin(["SH10", "SZ10"])
    is20 = sub["mkt"] == "20cm"
    sub["cohort"] = np.select(
        [
            is10 & (sub["p_streak"] == 1),
            is10 & (sub["p_streak"] == 2),
            is10 & (sub["p_streak"] == 3),
            is10 & (sub["p_streak"] >= 4),
            is10 & (sub["p2_streak"] >= 2) & (~sub["p_is_zt"].fillna(True)),
            is20 & (sub["p_streak"] == 1),
            is20 & (sub["p_streak"] >= 2),
        ],
        ["10cm_1to2", "10cm_2to3", "10cm_3to4", "10cm_4to5+", "10cm_shouyin", "20cm_1to2", "20cm_2plus"],
        default="OTHER",
    )
    bc = sub[sub["cohort"] != "OTHER"].copy().reset_index(drop=True)
    bc["buy_date"] = bc["date"]
    bc["zt_lim"] = np.where(bc["mkt"] == "20cm", 0.195, 0.096)
    bc["buyable"] = ~((bc["is_yizi"].fillna(False) & bc["is_zt"].fillna(False)) | (bc["open_ret"].fillna(0.0) >= bc["zt_lim"]))
    bc["op_ret%"] = bc["open_ret"].fillna(0.0) * 100.0
    bc["d0_ret%"] = bc["ret"].fillna(0.0) * 100.0

    # Merge rolling PIT TGB stock scores
    tgb_cols = [c for c in st.columns if c not in ("sig_date", "stock_name", "op_ret%", "buyable", "d0_ret%", "d1_hold%", "r_t1%", "ex300_t1%")]
    bc = bc.merge(st[tgb_cols], on=["buy_date", "code6"], how="left")
    zero_cols = [c for c in tgb_cols if c not in ("buy_date", "code6", "strict_grade")]
    for c in zero_cols:
        bc[c] = bc[c].fillna(0)
    bc["strict_grade"] = bc["strict_grade"].fillna("无个股提及")

    bc = _attach_exits_and_sig(bc, px_map, c300_px, c300_ret, sfc_sig)
    bc["r_t1%"] = bc["r_t1%_sim"]
    bc["ex300_t1%"] = bc["ex300_t1%_sim"]
    bc = _map_theme_for_rows(bc, th_df, kpl_map, sw_map)
    bc_ov = bc[bc["raw_n_kol_total"] > 0]
    assert (bc_ov["mapped_th_strict_net"] == bc_ov["stock_th_strict_net"]).all(), "Theme mapping drift vs step0!"

    return {
        "tgb": tgb, "board": bc, "cal": cal, "cal_d2i": cal_d2i,
        "c300_px": c300_px, "c300_ret": c300_ret, "sfc": sfc,
    }
