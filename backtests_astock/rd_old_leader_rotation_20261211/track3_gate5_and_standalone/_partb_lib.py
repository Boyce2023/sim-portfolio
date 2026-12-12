#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_partb_lib.py — Strict PIT KPL dynamic theme loader, 10cm Simple2 MTM simulator & D15 metrics."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
KPL_JSONL = SIM / "data/kpl_plates_2018_2026_merged.jsonl"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"

from _pit_tags import _last_gap  # noqa: E402


def load_hs300_series(cal: list[str]) -> tuple[np.ndarray, dict[str, float]]:
    """Load HS300 daily returns aligned to trading calendar cal."""
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}
    all_dts = sorted(px.keys())
    prev_m = {all_dts[i]: all_dts[i - 1] for i in range(1, len(all_dts))}
    c300 = np.zeros(len(cal), dtype=np.float64)
    for i, d in enumerate(cal):
        pd_t = prev_m.get(d, "")
        if d in px and pd_t in px and px[pd_t] > 0:
            c300[i] = px[d] / px[pd_t] - 1.0
    return c300, px


def build_kpl_pit_maps(sfc_df: pd.DataFrame, d2i: dict[str, int]) -> dict[str, Any]:
    """Build strictly-PIT daily KPL dynamic plate maps for (date, code6) -> live/prior >=3B tags."""
    sub = sfc_df[(~sfc_df["is_st"].fillna(False)) & sfc_df["mkt"].isin(["SH10", "SZ10"])][
        ["date", "code6", "streak"]
    ]
    stk_map = {(d, c): int(s) for d, c, s in zip(sub["date"], sub["code6"], sub["streak"]) if s >= 1}

    plate_3b_dis: dict[str, list[int]] = {}
    dc_kpl_live3: set[tuple[str, str]] = set()
    dc_kpl_live4: set[tuple[str, str]] = set()
    dc_kpl_plates: dict[tuple[str, str], list[str]] = {}

    with open(KPL_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            dt = str(obj["date"])[:10]
            if dt not in d2i:
                continue
            di = int(d2i[dt])
            for pl in obj.get("plates", []):
                pname = str(pl.get("plate", ""))
                if not pname or pname in ("其他", "ST板块"):
                    continue
                c6s = [str(st[0]).zfill(6) for st in pl.get("stocks", []) if st]
                max_s = 0
                c6_stk: list[tuple[str, int]] = []
                for c6 in c6s:
                    sv = stk_map.get((dt, c6), 0)
                    c6_stk.append((c6, sv))
                    if sv > max_s:
                        max_s = sv
                    dc_kpl_plates.setdefault((dt, c6), []).append(pname)
                if max_s >= 3:
                    plate_3b_dis.setdefault(pname, []).append(di)
                    n_ge3 = sum(1 for _, sv in c6_stk if sv >= 3)
                    n_ge4 = sum(1 for _, sv in c6_stk if sv >= 4)
                    for c6, sv in c6_stk:
                        if (n_ge3 >= 2) or (n_ge3 == 1 and sv < 3):
                            dc_kpl_live3.add((dt, c6))
                        if (n_ge4 >= 2) or (n_ge4 == 1 and sv < 4):
                            dc_kpl_live4.add((dt, c6))

    p3b_arr = {p: np.sort(np.unique(v)) for p, v in plate_3b_dis.items()}
    return {
        "p3b_arr": p3b_arr,
        "dc_kpl_live3": dc_kpl_live3,
        "dc_kpl_live4": dc_kpl_live4,
        "dc_kpl_plates": dc_kpl_plates,
    }


def query_kpl_prior_15_180(dt: str, c6: str, di: int, kpl_maps: dict[str, Any]) -> bool:
    """Check if any KPL plate containing (dt, c6) had a >=3B wave in [di-180, di-15]."""
    for pname in kpl_maps["dc_kpl_plates"].get((dt, c6), ()):
        gap = _last_gap(kpl_maps["p3b_arr"].get(pname), di, 15)
        if 15 <= gap <= 180:
            return True
    return False


def simulate_10cm_simple2_mtm(sfc_df: pd.DataFrame, cand_idx: np.ndarray) -> pd.DataFrame:
    """Exact PIT 10cm Simple2 (open entry, ride ZT, DT deferral, 80bps & 120bps MTM pairs)."""
    codes = sfc_df["code6"].to_numpy()
    dates = sfc_df["date"].to_numpy()
    dis = sfc_df["di"].to_numpy()
    is_zt = sfc_df["is_zt"].fillna(False).to_numpy(bool)
    is_dt = sfc_df["is_dt"].fillna(False).to_numpy(bool)
    is_yz = sfc_df["is_yizi"].fillna(False).to_numpy(bool)
    aopen = sfc_df["adj_open"].to_numpy(np.float64)
    aclose = sfc_df["adj_close"].to_numpy(np.float64)
    n = len(sfc_df)

    recs: list[dict[str, Any]] = []
    for i in cand_idx:
        j = int(i) + 1
        if j >= n or codes[j] != codes[i] or dis[j] != dis[i] + 1:
            continue
        bp = float(aopen[j])
        if not (bp > 0.0):
            continue
        mtm: list[tuple[str, float]] = []
        prev_p = bp
        eh = 1500
        if is_zt[j]:
            mtm.append((str(dates[j]), float(aclose[j] / prev_p)))
            prev_p = float(aclose[j])
            k = j + 1
            while k < n and codes[k] == codes[i] and dis[k] == dis[k - 1] + 1 and is_zt[k] and (not (is_dt[k] and is_yz[k])):
                mtm.append((str(dates[k]), float(aclose[k] / prev_p)))
                prev_p = float(aclose[k])
                k += 1
            if k >= n or codes[k] != codes[i]:
                ed, eh = str(dates[k - 1]), 1500
            elif is_dt[k]:
                mtm.append((str(dates[k]), float(aclose[k] / prev_p)))
                prev_p = float(aclose[k])
                kd = k + 1
                while kd < n and codes[kd] == codes[i] and is_dt[kd] and is_yz[kd]:
                    mtm.append((str(dates[kd]), float(aclose[kd] / prev_p)))
                    prev_p = float(aclose[kd])
                    kd += 1
                if kd >= n or codes[kd] != codes[i]:
                    ed, eh = str(dates[kd - 1]), 1500
                else:
                    mtm.append((str(dates[kd]), float(aopen[kd] / prev_p)))
                    ed, eh = str(dates[kd]), 925
            else:
                mtm.append((str(dates[k]), float(aclose[k] / prev_p)))
                ed, eh = str(dates[k]), 1500
        else:
            mtm.append((str(dates[j]), float(aclose[j] / prev_p)))
            prev_p = float(aclose[j])
            kd = j + 1
            while kd < n and codes[kd] == codes[i] and is_dt[kd] and is_yz[kd]:
                mtm.append((str(dates[kd]), float(aclose[kd] / prev_p)))
                prev_p = float(aclose[kd])
                kd += 1
            if kd >= n or codes[kd] != codes[i]:
                ed, eh = str(dates[kd - 1]), 1500
            else:
                mtm.append((str(dates[kd]), float(aopen[kd] / prev_p)))
                ed, eh = str(dates[kd]), 925

        mtm80 = [[d, m * (1.0 - 0.0080) if idx == len(mtm) - 1 else m] for idx, (d, m) in enumerate(mtm)]
        mtm120 = [[d, m * (1.0 - 0.0120) if idx == len(mtm) - 1 else m] for idx, (d, m) in enumerate(mtm)]
        recs.append({
            "orig_idx": int(i),
            "sig_date": str(dates[i]), "buy_date": str(dates[j]), "exit_date": ed,
            "buy_hhmm": 925, "exit_hhmm": eh, "code6": str(codes[i]),
            "net_ret_80": float(np.prod([x[1] for x in mtm80]) - 1.0),
            "net_ret_120": float(np.prod([x[1] for x in mtm120]) - 1.0),
            "mtm80": mtm80, "mtm120": mtm120,
        })
    return pd.DataFrame(recs)


def preindex_mtm_rows(pool: pd.DataFrame, cal: list[str]) -> pd.DataFrame:
    """Pre-sort pool once and convert MTM date strings to integer cal indices for fast window eval."""
    d2i = {d: i for i, d in enumerate(cal)}
    p = pool.sort_values(["buy_date", "amt_yi", "b_open_ret", "code6"], ascending=[True, False, False, True], kind="mergesort").reset_index(drop=True)
    p["mtm80_i"] = [[(d2i[ds], float(mv)) for ds, mv in row if ds in d2i] for row in p["mtm80"]]
    p["mtm120_i"] = [[(d2i[ds], float(mv)) for ds, mv in row if ds in d2i] for row in p["mtm120"]]
    return p


def run_single_slot_fast(
    sub_sorted: pd.DataFrame, cal: list[str], cal_d2i: dict[str, int], c300: np.ndarray,
    lo: str, hi: str, need_dr: bool = False,
) -> dict[str, Any]:
    """Ultra-fast exact single-slot compounding on pre-sorted, pre-indexed rows over [lo, hi]."""
    i0 = int(np.searchsorted(cal, lo, side="left"))
    i1 = int(np.searchsorted(cal, hi, side="right")) - 1
    T = max(0, i1 - i0 + 1)
    c3_sub = c300[i0 : i1 + 1] if T > 0 else np.zeros(0)
    c3x = float(np.prod(1.0 + c3_sub)) if T > 0 else 1.0
    sub = sub_sorted[(sub_sorted["buy_date"] >= lo) & (sub_sorted["buy_date"] <= hi)]
    if sub.empty or T == 0:
        return {"n": 0, "nav80x": 1.0, "nav120x": 1.0, "c300x": round(c3x, 3), "ex300x": round(1.0 / max(c3x, 1e-9), 3),
                "mdd%": 0.0, "wr%": 0.0, "plr": 0.0, "mean80%": 0.0, "stTop1_80x": 1.0,
                "dr80": np.zeros(T) if need_dr else None, "keys": set()}

    bds = sub["buy_date"].to_numpy()
    eds = sub["exit_date"].to_numpy()
    bhs = sub["buy_hhmm"].to_numpy(int)
    ehs = sub["exit_hhmm"].to_numpy(int)
    c6s = sub["code6"].to_numpy()
    m80s = sub["mtm80_i"].tolist()
    m120s = sub["mtm120_i"].tolist()
    r80s = sub["net_ret_80"].to_numpy(float)

    def _pass(blk_idx: int = -1) -> tuple[np.ndarray, np.ndarray, list[int], list[float]]:
        dm80 = np.ones(T, dtype=np.float64)
        dm120 = np.ones(T, dtype=np.float64)
        cur_ed, cur_eh = "", 0
        t_idx, t_ret = [], []
        for idx in range(len(bds)):
            if idx == blk_idx:
                continue
            bd, bh = bds[idx], bhs[idx]
            if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and bh > cur_eh):
                for di_g, mv in m80s[idx]:
                    if i0 <= di_g <= i1:
                        dm80[di_g - i0] *= mv
                for di_g, mv in m120s[idx]:
                    if i0 <= di_g <= i1:
                        dm120[di_g - i0] *= mv
                nr = r80s[idx] if eds[idx] <= hi else float(np.prod([mv for di_g, mv in m80s[idx] if i0 <= di_g <= i1]) - 1.0)
                t_idx.append(idx)
                t_ret.append(nr)
                cur_ed, cur_eh = eds[idx], ehs[idx]
        return dm80 - 1.0, dm120 - 1.0, t_idx, t_ret

    dr80, dr120, t_idx, t_ret = _pass(-1)
    nav80 = np.cumprod(1.0 + dr80)
    n80 = float(nav80[-1])
    n120 = float(np.prod(1.0 + dr120))
    pk = np.maximum.accumulate(np.concatenate(([1.0], nav80)))[1:]
    mdd = float(np.min(nav80 / pk - 1.0) * 100.0)
    ra = np.array(t_ret, dtype=float)
    w, l = ra[ra > 0], ra[ra <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-12 else (99.9 if len(w) else 0.0)

    st1 = n80
    if len(t_idx) and (ra > 0).any():
        best_pos = int(np.argmax(ra))
        dr80_s, _, _, _ = _pass(t_idx[best_pos])
        st1 = float(np.prod(1.0 + dr80_s))

    return {
        "n": len(t_idx), "nav80x": round(n80, 3), "nav120x": round(n120, 3),
        "c300x": round(c3x, 3), "ex300x": round(n80 / max(c3x, 1e-9), 3),
        "mdd%": round(mdd, 2), "wr%": round(float((ra > 0).mean() * 100.0), 1) if len(ra) else 0.0,
        "plr": round(plr, 2), "mean80%": round(float(ra.mean() * 100.0), 2) if len(ra) else 0.0,
        "stTop1_80x": round(st1, 3), "dr80": dr80 if need_dr else None,
        "keys": {(str(bds[k]), str(c6s[k])) for k in t_idx},
    }
