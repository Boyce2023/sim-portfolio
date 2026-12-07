#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_step8b_audit_lib.py — Strict-PIT helpers for Step 8b 20cm A/C/E final stress-test audit."""
from __future__ import annotations

import bisect
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

AUDIT_DIR = Path(__file__).resolve().parent
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

from _three_way_theme_lib import (  # noqa: E402
    EV_PQ, KPL_JL, SW_PQ, SUB_TO_FAM, OVERSEAS_CORE_FAMS, _split_kpl_plate,
)


class ParamThreeWayEngine:
    """Parameterized strict-PIT (<= T-1) ZSXQ/KPL/SW2 engine for perturbation & truncation checks."""

    def __init__(self, ev_pq: Path = EV_PQ, kpl_jl: Path = KPL_JL, sw_pq: Path = SW_PQ):
        ev = pd.read_parquet(ev_pq)
        ev["code6"] = ev["code6"].astype(str).str.zfill(6)
        ev["dt"] = ev["activation_date"].astype(str).str[:10]
        ev["fam"] = ev["sub_id"].map(SUB_TO_FAM).fillna(ev["sub_id"])
        ev = ev.sort_values(["code6", "sub_id", "dt"])
        ev["prev_cnt"] = ev.groupby(["code6", "sub_id"])["cum_cnt"].shift(1).fillna(0).astype(int)
        ev["delta"] = (ev["cum_cnt"].astype(int) - ev["prev_cnt"]).clip(lower=0)
        fam_daily = ev.groupby(["code6", "fam", "dt"], as_index=False)["delta"].sum()
        fam_daily = fam_daily.sort_values(["code6", "fam", "dt"])
        fam_daily["fam_cum"] = fam_daily.groupby(["code6", "fam"])["delta"].cumsum()

        self.zsxq_by_c6: dict[str, dict[str, tuple[list[str], list[int]]]] = defaultdict(dict)
        for (c6, fam), g in fam_daily.groupby(["code6", "fam"], sort=False):
            self.zsxq_by_c6[c6][fam] = (g["dt"].tolist(), g["fam_cum"].astype(int).tolist())

        sw = pd.read_parquet(sw_pq)
        sw = sw[sw["sw2"].notna()].copy()
        sw["code6"] = sw["code"].astype(str).str.zfill(6)
        sw["s_dt"] = sw["start_date"].astype(str).str[:10]
        sw["e_dt"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
        self.sw_by_c6: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
        for r in sw.itertuples():
            self.sw_by_c6[r.code6].append((r.s_dt, r.e_dt, str(r.sw1), str(r.sw2)))

        self.kpl_dates: list[str] = []
        self.kpl_day_zt_stocks: dict[str, set[str]] = {}
        self.kpl_day_plate_cnt: dict[str, dict[str, int]] = {}
        self.kpl_day_stock_plates: dict[str, dict[str, list[str]]] = {}
        with open(kpl_jl, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                d = json.loads(ln)
                dt = str(d.get("date", ""))[:10]
                if dt < "2024-06-01":
                    continue
                p_cnt: dict[str, int] = defaultdict(int)
                stk_p: dict[str, list[str]] = defaultdict(list)
                zt_set: set[str] = set()
                for item in d.get("plates", []):
                    toks = _split_kpl_plate(item.get("plate", ""))
                    stks = [str(s[0]).strip()[:6].zfill(6) for s in item.get("stocks", []) if s]
                    zt_set.update(stks)
                    if not toks:
                        continue
                    for c6 in stks:
                        for tk in toks:
                            if tk not in stk_p[c6]:
                                stk_p[c6].append(tk)
                    for tk in toks:
                        p_cnt[tk] += len(stks)
                self.kpl_dates.append(dt)
                self.kpl_day_zt_stocks[dt] = zt_set
                self.kpl_day_plate_cnt[dt] = dict(p_cnt)
                self.kpl_day_stock_plates[dt] = dict(stk_p)
        self.kpl_dates.sort()
        self._day_cache: dict[str, dict] = {}

    def _zsxq_fam_cnts(self, c6: str, asof_dt: str) -> dict[str, int]:
        fmap = self.zsxq_by_c6.get(c6)
        if not fmap:
            return {}
        out: dict[str, int] = {}
        for fam, (dts, cnts) in fmap.items():
            idx = bisect.bisect_right(dts, asof_dt) - 1
            if idx >= 0 and cnts[idx] > 0:
                out[fam] = cnts[idx]
        return out

    def _sw_asof(self, c6: str, asof_dt: str) -> tuple[str, str]:
        for s_dt, e_dt, sw1, sw2 in self.sw_by_c6.get(c6, ()):
            if s_dt <= asof_dt <= e_dt:
                return sw1, sw2
        return "", ""

    def _get_day_ctx(self, dt: str) -> dict:
        if dt in self._day_cache:
            return self._day_cache[dt]
        pos = bisect.bisect_left(self.kpl_dates, dt) - 1
        if pos < 0:
            ctx = {"prev_dt": "", "prev20_dt": "", "z_heat": {}, "kpl_cnt": {}, "kpl_top3": set(), "sw2_cnt": {}, "sw2_top3": set(), "kpl60_stk": {}}
            self._day_cache[dt] = ctx
            return ctx
        prev_dt = self.kpl_dates[pos]
        prev20_dt = self.kpl_dates[max(0, pos - 20)]
        zt_stks = self.kpl_day_zt_stocks.get(prev_dt, set())
        z_heat: dict[str, float] = defaultdict(float)
        sw2_cnt: dict[str, int] = defaultdict(int)
        for c6 in zt_stks:
            fc = self._zsxq_fam_cnts(c6, prev_dt)
            tot = sum(fc.values())
            if tot > 0:
                for f, v in fc.items():
                    z_heat[f] += v / tot
            _, sw2 = self._sw_asof(c6, prev_dt)
            if sw2:
                sw2_cnt[sw2] += 1
        z_sorted = sorted(z_heat.items(), key=lambda x: -x[1])
        sw2_top3 = {k for k, _ in sorted(sw2_cnt.items(), key=lambda x: -x[1])[:3] if sw2_cnt[k] >= 2}
        kpl_cnt = self.kpl_day_plate_cnt.get(prev_dt, {})
        kpl_top3 = {k for k, _ in sorted(kpl_cnt.items(), key=lambda x: -x[1])[:3] if kpl_cnt[k] >= 2}
        kpl60_stk: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for j in range(max(0, pos - 59), pos + 1):
            for c6, pls in self.kpl_day_stock_plates.get(self.kpl_dates[j], {}).items():
                for p in pls:
                    kpl60_stk[c6][p] += 1
        ctx = {
            "prev_dt": prev_dt, "prev20_dt": prev20_dt,
            "z_heat": dict(z_heat), "z_sorted": z_sorted,
            "kpl_cnt": kpl_cnt, "kpl_top3": kpl_top3,
            "sw2_cnt": dict(sw2_cnt), "sw2_top3": sw2_top3,
            "kpl60_stk": kpl60_stk,
        }
        self._day_cache[dt] = ctx
        return ctx

    def precompute_rows(self, df: pd.DataFrame, dt_col: str, c6_col: str) -> list[dict[str, Any]]:
        dts = df[dt_col].astype(str).str[:10].tolist()
        c6s = df[c6_col].astype(str).str.zfill(6).tolist()
        cached = []
        for dt, c6 in zip(dts, c6s):
            ctx = self._get_day_ctx(dt)
            pdt, p20 = ctx["prev_dt"], ctx["prev20_dt"]
            fc = self._zsxq_fam_cnts(c6, pdt) if pdt else {}
            tot = sum(fc.values())
            y_pls = self.kpl_day_stock_plates.get(pdt, {}).get(c6, []) if pdt else []
            kpl_yest_top3 = any(p in ctx["kpl_top3"] for p in y_pls)
            kpl_yest_maxcnt = max((ctx["kpl_cnt"].get(p, 0) for p in y_pls), default=0)
            hist_p = ctx["kpl60_stk"].get(c6, {})
            htot = sum(hist_p.values())
            kpl_w_hot = sum((v / htot) * ctx["kpl_cnt"].get(p, 0) for p, v in hist_p.items()) if htot > 0 else 0.0
            kpl_60d_top1_hot = (max(hist_p.items(), key=lambda x: x[1])[0] in ctx["kpl_top3"]) if htot > 0 else False
            _, sw2 = self._sw_asof(c6, pdt) if pdt else ("", "")
            sw2_hot_cnt = ctx["sw2_cnt"].get(sw2, 0) if sw2 else 0
            sw2_top3 = sw2 in ctx["sw2_top3"]
            item: dict[str, Any] = {
                "ctx": ctx, "tot": tot, "nfam": len(fc),
                "kpl_yest_top3": kpl_yest_top3, "kpl_yest_maxcnt": kpl_yest_maxcnt,
                "kpl_w_hot": kpl_w_hot, "kpl_60d_top1_hot": kpl_60d_top1_hot,
                "sw2_hot_cnt": sw2_hot_cnt, "sw2_top3": sw2_top3,
            }
            if tot > 0:
                ranked = sorted(fc.items(), key=lambda x: -x[1])
                w_map = {f: v / tot for f, v in ranked}
                top1_f = ranked[0][0]
                fc20 = self._zsxq_fam_cnts(c6, p20) if p20 else {}
                d20 = {f: fc[f] - fc20.get(f, 0) for f in fc if fc[f] - fc20.get(f, 0) > 0}
                burst_f = max(d20.items(), key=lambda x: x[1])[0] if d20 else ""
                active_f = max(w_map.keys(), key=lambda f: w_map[f] * ctx["z_heat"].get(f, 0.0))
                item.update({
                    "ranked": ranked, "w_map": w_map, "top1_f": top1_f,
                    "w1": w_map[top1_f],
                    "w2": w_map[ranked[1][0]] if len(ranked) >= 2 else 0.0,
                    "w3": w_map[ranked[2][0]] if len(ranked) >= 3 else 0.0,
                    "hhi": sum(w * w for w in w_map.values()),
                    "w_ov": sum(w_map.get(f, 0.0) for f in OVERSEAS_CORE_FAMS),
                    "z_w_hot": sum(w * ctx["z_heat"].get(f, 0.0) for f, w in w_map.items()),
                    "burst_f": burst_f,
                    "active_diff": (ctx["z_heat"].get(active_f, 0.0) > 0) and (active_f != top1_f),
                })
            cached.append(item)
        return cached

    def attach_from_cache(
        self, df: pd.DataFrame, cached: list[dict[str, Any]],
        top_k: int = 3, min_zt_heat: float = 1.0, w1_thr: float = 0.55,
    ) -> pd.DataFrame:
        out = df.copy()
        top_sets: dict[str, set[str]] = {}
        rows = []
        for it in cached:
            ctx = it["ctx"]
            pdt = ctx["prev_dt"]
            if pdt not in top_sets:
                top_sets[pdt] = {k for k, v in ctx.get("z_sorted", [])[:top_k] if v >= min_zt_heat} if pdt else set()
            z_top = top_sets[pdt]
            tot = it["tot"]
            if tot > 0:
                top1_f, w1 = it["top1_f"], it["w1"]
                top1_hot = top1_f in z_top
                side_hot = any(f in z_top for f, _ in it["ranked"][1:])
                burst_hot = it["burst_f"] in z_top
                if top1_hot:
                    role = "A_MainResonance"
                elif side_hot or burst_hot:
                    role = "C_SideConceptHype"
                elif w1 >= w1_thr:
                    role = "B_PureCoreNonHot"
                else:
                    role = "D_Scattered"
                rows.append((
                    top1_f, tot, it["nfam"], w1, it["w2"], it["w3"], it["hhi"], it["w_ov"], it["z_w_hot"],
                    top1_hot, side_hot, burst_hot, it["active_diff"], role,
                    it["kpl_yest_top3"], it["kpl_yest_maxcnt"], it["kpl_w_hot"], it["kpl_60d_top1_hot"],
                    it["sw2_hot_cnt"], it["sw2_top3"],
                ))
            else:
                rows.append((
                    "", 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    False, False, False, False, "E_ZeroZSXQ",
                    it["kpl_yest_top3"], it["kpl_yest_maxcnt"], it["kpl_w_hot"], it["kpl_60d_top1_hot"],
                    it["sw2_hot_cnt"], it["sw2_top3"],
                ))
        cols = [
            "z_top1_fam", "z_tot_cnt", "z_nfam", "z_w1", "z_w2", "z_w3", "z_hhi", "z_w_ov", "z_w_hot",
            "z_top1_hot", "z_side_hot", "z_burst_hot", "z_active_diff", "z_role",
            "kpl_yest_top3", "kpl_yest_maxcnt", "kpl_w_hot", "kpl_60d_top1_hot",
            "sw2_hot_cnt", "sw2_top3",
        ]
        return pd.concat([out, pd.DataFrame(rows, columns=cols, index=out.index)], axis=1)

    def attach(
        self, df: pd.DataFrame, dt_col: str, c6_col: str,
        top_k: int = 3, min_zt_heat: float = 1.0, w1_thr: float = 0.55,
    ) -> pd.DataFrame:
        return self.attach_from_cache(df, self.precompute_rows(df, dt_col, c6_col), top_k=top_k, min_zt_heat=min_zt_heat, w1_thr=w1_thr)


def calc_cohort_metrics(r30: np.ndarray, r80: np.ndarray | None = None) -> dict[str, Any]:
    r30 = np.asarray(r30, dtype=float)
    r80_exact = (r30 - 0.005) if r80 is None else np.asarray(r80, dtype=float)
    r80_sub50 = r30 - 0.005
    n = int(len(r30))
    if n == 0:
        return {"n": 0, "wr_pct": 0.0, "avg30_pct": 0.0, "avg80_pct": 0.0, "nav30": 1.0, "nav80": 1.0, "nav80_sub50": 1.0,
                "mdd30_pct": 0.0, "mdd80_pct": 0.0, "ex2_n": 0, "ex2_wr_pct": 0.0, "ex2_avg30_pct": 0.0, "ex2_avg80_pct": 0.0, "ex2_nav30": 1.0, "ex2_nav80": 1.0}
    def _mdd(r):
        eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
        pk = np.maximum.accumulate(eq)
        return round(float(-np.min(eq / pk - 1.0) * 100.0), 2)
    idx_ex2 = np.argsort(r30)[:-2] if n > 2 else np.array([], dtype=int)
    r30_e = r30[idx_ex2] if len(idx_ex2) else np.array([], dtype=float)
    r80_e = r80_exact[idx_ex2] if len(idx_ex2) else np.array([], dtype=float)
    return {
        "n": n, "wr_pct": round(float(np.mean(r30 > 0) * 100.0), 2),
        "avg30_pct": round(float(np.mean(r30) * 100.0), 2),
        "avg80_pct": round(float(np.mean(r80_exact) * 100.0), 2),
        "nav30": round(float(np.prod(1.0 + r30)), 4),
        "nav80": round(float(np.prod(1.0 + r80_exact)), 4),
        "nav80_sub50": round(float(np.prod(1.0 + r80_sub50)), 4),
        "mdd30_pct": _mdd(r30), "mdd80_pct": _mdd(r80_exact),
        "ex2_n": int(len(r30_e)),
        "ex2_wr_pct": round(float(np.mean(r30_e > 0) * 100.0), 2) if len(r30_e) else 0.0,
        "ex2_avg30_pct": round(float(np.mean(r30_e) * 100.0), 2) if len(r30_e) else 0.0,
        "ex2_avg80_pct": round(float(np.mean(r80_e) * 100.0), 2) if len(r80_e) else 0.0,
        "ex2_nav30": round(float(np.prod(1.0 + r30_e)), 4) if len(r30_e) else 1.0,
        "ex2_nav80": round(float(np.prod(1.0 + r80_e)), 4) if len(r80_e) else 1.0,
    }

def eval_leg_slot_epochs(
    df: pd.DataFrame, score_col: str, keep_mask: np.ndarray, leg: str,
    pack: dict[str, Any], epochs: list[tuple[str, str, str]], sl_u: Any,
    dt_col: str = "dt", ed_col: str = "ed_use", c6_col: str = "c6",
    ret30_col: str = "ret_use", tie_col: str = "tie_bps", ao_col: str = "adj_open",
) -> dict[str, Any]:
    sub = df.loc[keep_mask & (df[score_col] >= 70.0) & df[ret30_col].notna()].copy()
    cands = pd.DataFrame({
        "dt": sub[dt_col].astype(str).str[:10],
        "exit_dt": sub[ed_col].astype(str).str[:10],
        "hhmm": 925,
        "c6": sub[c6_col].astype(str).str.zfill(6),
        "name": sub["name"].astype(str),
        "ret_gross": (1.0 + sub[ret30_col].astype(float)) / (1.0 - 0.003) - 1.0,
        "score": sub[score_col].astype(float),
        "tie_bps": sub[tie_col].astype(float),
        "buy_ao": sub[ao_col].astype(float),
        "leg": leg,
    }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    cands = cands.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)

    out: dict[str, Any] = {}
    for ep, lo, hi in epochs:
        cal = [d for d in pack["all_dts"] if lo <= d <= hi]
        cs = cands[(cands["dt"] >= lo) & (cands["dt"] <= hi)].copy()
        r30 = sl_u.simulate_unified_slots(cs, cal, pack["adjc"], pack["csi300"], pack["csi1000"], n_slots=1, fee_bps=30.0, mode="fifo")
        r80 = sl_u.simulate_unified_slots(cs, cal, pack["adjc"], pack["csi300"], pack["csi1000"], n_slots=1, fee_bps=80.0, mode="fifo")
        pk30, pk80 = r30["picked_df"], r80["picked_df"]
        arr30 = pk30["net_ret"].to_numpy(float) if not pk30.empty else np.array([], float)
        arr80 = pk80["net_ret"].to_numpy(float) if not pk80.empty else np.array([], float)
        ex2 = calc_cohort_metrics(arr30, arr80)
        out[ep] = {
            "n": int(r30["n"]), "wr30_pct": float(r30["wr_pct"]), "wr80_pct": float(r80["wr_pct"]),
            "avg30_pct": float(r30["mean_pct"]), "avg80_pct": float(r80["mean_pct"]),
            "nav30": float(r30["nav"]), "nav80": float(r80["nav"]),
            "mdd30_pct": float(r30["mdd_pct"]), "mdd80_pct": float(r80["mdd_pct"]),
            "csi300_ex30_pp": float(r30["csi300_excess_pp"]), "csi300_ex80_pp": float(r80["csi300_excess_pp"]),
            "ex2_n": ex2["ex2_n"], "ex2_wr_pct": ex2["ex2_wr_pct"],
            "ex2_avg30_pct": ex2["ex2_avg30_pct"], "ex2_avg80_pct": ex2["ex2_avg80_pct"],
            "ex2_nav30": ex2["ex2_nav30"], "ex2_nav80": ex2["ex2_nav80"],
            "_picked80": pk80, "_picked30": pk30,
        }
    return out


def run_physical_truncation_test(test_cases: list[tuple[str, pd.DataFrame]]) -> list[dict[str, Any]]:
    """Physically truncate EV_PQ, KPL_JL, SW_PQ to < dt on 5 dates and assert <= 1e-6 drift."""
    import shutil
    tmp_dir = AUDIT_DIR / "_cache" / "_trunc_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    full_eng = ParamThreeWayEngine()
    ev_full = pd.read_parquet(EV_PQ)
    ev_full["_dt"] = ev_full["activation_date"].astype(str).str[:10]
    sw_full = pd.read_parquet(SW_PQ)
    sw_full["_s"] = sw_full["start_date"].astype(str).str[:10]
    kpl_lines = [ln for ln in open(KPL_JL, encoding="utf-8") if ln.strip()]

    results = []
    try:
        for dt, df_sub in test_cases:
            ev_t = ev_full[ev_full["_dt"] < dt].drop(columns=["_dt"])
            ev_p = tmp_dir / f"ev_{dt}.parquet"
            ev_t.to_parquet(ev_p, index=False)

            sw_t = sw_full[sw_full["_s"] < dt].drop(columns=["_s"]).copy()
            e_str = sw_t["end_date"].fillna("").astype(str).str[:10]
            sw_t.loc[e_str >= dt, "end_date"] = None
            sw_p = tmp_dir / f"sw_{dt}.parquet"
            sw_t.to_parquet(sw_p, index=False)

            kpl_p = tmp_dir / f"kpl_{dt}.jsonl"
            with open(kpl_p, "w", encoding="utf-8") as fw:
                for ln in kpl_lines:
                    if str(json.loads(ln).get("date", ""))[:10] < dt:
                        fw.write(ln)

            tr_eng = ParamThreeWayEngine(ev_pq=ev_p, kpl_jl=kpl_p, sw_pq=sw_p)
            a_full = full_eng.attach(df_sub[["dt", "c6"]].reset_index(drop=True), "dt", "c6")
            a_trunc = tr_eng.attach(df_sub[["dt", "c6"]].reset_index(drop=True), "dt", "c6")

            num_cols = [c for c in a_full.columns if c not in ("dt", "c6", "z_top1_fam", "z_role")]
            max_num_diff = max(
                float(np.max(np.abs(a_full[c].astype(float).to_numpy() - a_trunc[c].astype(float).to_numpy())))
                for c in num_cols
            )
            str_match = bool((a_full["z_role"] == a_trunc["z_role"]).all() and (a_full["z_top1_fam"] == a_trunc["z_top1_fam"]).all())
            assert max_num_diff <= 1e-6 and str_match, f"Truncation drift on {dt}: diff={max_num_diff}, str={str_match}"
            results.append({
                "dt": dt, "n_stocks": len(df_sub), "ev_rows_lt_dt": len(ev_t),
                "max_num_diff": round(max_num_diff, 9), "exact_str_match": str_match, "pass": True,
            })
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return results


def summarize_s42_sim(sim_res: dict[str, Any]) -> dict[str, Any]:
    dr = sim_res["dr"]
    tdf = sim_res["tdf"]
    nav = float(np.prod(1.0 + dr))
    cv = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0) if len(cv) else 0.0
    if tdf.empty:
        return {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "nav": round(nav, 4), "mdd_pct": round(mdd, 2), "strats": {}}
    arr = tdf["net_ret"].to_numpy(float)
    return {
        "n": int(len(arr)), "wr_pct": round(float(np.mean(arr > 0) * 100.0), 2),
        "mean_pct": round(float(np.mean(arr) * 100.0), 2),
        "nav": round(nav, 4), "mdd_pct": round(mdd, 2),
        "strats": tdf["strategy"].value_counts().to_dict(),
    }
