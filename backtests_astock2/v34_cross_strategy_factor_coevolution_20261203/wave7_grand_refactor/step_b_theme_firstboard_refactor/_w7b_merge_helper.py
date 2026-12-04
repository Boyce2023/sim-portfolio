#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7b_merge_helper.py — Exact V3.4 (P1) Synergy Merge Harness & Multi-Architecture Arbitration Engine."""
from __future__ import annotations

import gc, gzip, json, pickle, sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from _w7b_common import COEV_DIR, STOCK_PQ, rss_mb

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W5_DIR = COEV_DIR / "wave5_single_relaxed_merged_strict"
W5_CACHE = W5_DIR / "_cache"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W4A_DIR = COEV_DIR / "wave4a_core4_mainline_reflexivity"

for _p in (str(W5_DIR), str(W4A_DIR), str(W2B_DIR), str(W3_DIR), str(W3B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w3b_engine as eng  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
import w5_sim_engine as sim_e  # noqa: E402
import w5_r8_r9_synthesis_and_lock as r89  # noqa: E402
import w5_r10_vault_unbox_and_audit as r10_w5  # noqa: E402
import wave2b_engine as w2be  # noqa: E402


def extend_hub_for_tickers(hub: dict[str, Any], req_tickers: list[str], cutoff: str = "2026-12-02") -> dict[str, Any]:
    missing = sorted({str(t) for t in req_tickers if str(t) not in hub["t2m"]})
    if not missing:
        return hub
    dates = hub["dates"]
    T, M0 = int(hub["T"]), int(hub["M"])
    K = len(missing)
    d2i = hub["d2i"]
    miss_c6 = {tk[:6]: i for i, tk in enumerate(missing)}
    c6_set = set(miss_c6)

    ht = np.zeros((T, K), dtype=bool)
    ao = np.full((T, K), np.nan, dtype=np.float32)
    ah = np.full((T, K), np.nan, dtype=np.float32)
    al = np.full((T, K), np.nan, dtype=np.float32)
    ac_ff = np.full((T, K), np.nan, dtype=np.float32)
    amt = np.zeros((T, K), dtype=np.float32)
    turn = np.zeros((T, K), dtype=np.float32)
    is_st = np.zeros((T, K), dtype=bool)
    is_zt = np.zeros((T, K), dtype=bool)
    is_dt = np.zeros((T, K), dtype=bool)
    hi_r = np.full((T, K), np.nan, dtype=np.float32)
    lo_r = np.full((T, K), np.nan, dtype=np.float32)
    pc_r = np.full((T, K), np.nan, dtype=np.float32)

    cols = ["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "amt_yi", "turn_pct", "is_st", "is_zt", "is_dt"]
    for bi, batch in enumerate(pq.ParquetFile(STOCK_PQ).iter_batches(batch_size=180_000, columns=cols)):
        b = batch.to_pandas()
        del batch
        b = b[(b["date"].astype(str) <= cutoff) & b["code6"].isin(c6_set)]
        if b.empty:
            continue
        ti = b["date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b["code6"].map(miss_c6).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (jj >= 0)
        if not ok.any():
            continue
        ti, jj, b = ti[ok], jj[ok], b.loc[ok]
        qfq = np.where(b["qfq_factor"].to_numpy(np.float32) > 0, b["qfq_factor"].to_numpy(np.float32), 1.0)
        op, hi, lo, cl, pc = b["open"].to_numpy(np.float32), b["high"].to_numpy(np.float32), b["low"].to_numpy(np.float32), b["close"].to_numpy(np.float32), b["pre_close"].to_numpy(np.float32)
        ac = b["adj_close"].to_numpy(np.float32)
        ok_p = np.isfinite(op) & (op > 0) & np.isfinite(cl) & (cl > 0) & np.isfinite(ac) & (ac > 0)
        ht[ti[ok_p], jj[ok_p]] = True
        ao[ti, jj], ah[ti, jj], al[ti, jj], ac_ff[ti, jj] = op / qfq, hi / qfq, lo / qfq, ac
        hi_r[ti, jj], lo_r[ti, jj], pc_r[ti, jj] = hi, lo, pc
        amt[ti, jj] = np.nan_to_num(b["amt_yi"].to_numpy(np.float32), 0.0) * 1e8
        turn[ti, jj] = np.nan_to_num(b["turn_pct"].to_numpy(np.float32), 0.0)
        is_st[ti, jj] = b["is_st"].fillna(False).to_numpy(bool)
        is_zt[ti, jj] = b["is_zt"].fillna(False).to_numpy(bool)
        is_dt[ti, jj] = b["is_dt"].fillna(False).to_numpy(bool)
        if bi % 10 == 9:
            pa.default_memory_pool().release_unused()
    pa.default_memory_pool().release_unused()

    for m in range(K):
        last = np.nan
        for t in range(T):
            v = ac_ff[t, m]
            if np.isfinite(v) and v > 0:
                last = v
            elif np.isfinite(last):
                ac_ff[t, m] = last
    pac = np.vstack([np.full((1, K), np.nan, dtype=np.float32), ac_ff[:-1]])
    bid = np.array([3 if t[:3] in ("688", "689") else (2 if t[:3] in ("300", "301") else 1) for t in missing], dtype=np.int8)
    is20_m = (bid[None, :] == 3) | ((bid[None, :] == 2) & (dates[:, None] >= "2020-08-24"))
    lim_e = np.where(is_st, np.where((~is20_m) & (dates[:, None] < "2026-07-06"), 0.05, np.where(is20_m, 0.20, 0.10)), np.where(is20_m, 0.20, 0.10)).astype(np.float32)
    is_ldt = is_dt & (hi_r <= np.round(pc_r * (1.0 - lim_e) + 1e-9, 2) + 0.005)
    op_ret = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)
    one_dt = ht & (np.abs(hi_r - lo_r) <= np.maximum(hi_r * 1e-4, 1e-4)) & (op_ret <= -lim_e + 0.0025)
    one_zt = ht & (np.abs(hi_r - lo_r) <= np.maximum(hi_r * 1e-4, 1e-4)) & (op_ret >= lim_e - 0.0025)
    sell_o = ht & (~one_dt) & (op_ret > -lim_e + 0.0025) & np.isfinite(ao) & (ao > 0)
    buy_o = ht & (~is_st) & (~one_zt) & (op_ret < lim_e - 0.0025) & np.isfinite(ao) & (ao > 0)

    ext = dict(hub)
    ext["M"] = M0 + K
    ext["t2m"] = {**hub["t2m"], **{tk: M0 + i for i, tk in enumerate(missing)}}
    ext["c2m"] = {**hub["c2m"], **{tk[:6]: M0 + i for i, tk in enumerate(missing)}}
    ext["tickers"] = np.concatenate([hub["tickers"], np.array(missing, dtype=hub["tickers"].dtype)])
    ext["codes"] = np.concatenate([hub["codes"], np.array([t[:6] for t in missing], dtype=hub["codes"].dtype)])
    ext["board_id"] = np.concatenate([hub["board_id"], bid])
    ext["last_idx"] = np.concatenate([hub["last_idx"], np.array([int(np.flatnonzero(ht[:, m])[-1]) if ht[:, m].any() else -1 for m in range(K)], dtype=np.int32)])
    for k, a in [("is_20_mat", is20_m), ("ht", ht), ("ao", ao), ("ah", ah), ("al", al), ("ac_ff", ac_ff), ("pac", pac), ("amt", amt), ("turn", turn), ("sw2", np.full((T, K), -1, dtype=np.int16)), ("is_st", is_st), ("buyable_v3", buy_o), ("sellable_open_v3", sell_o), ("zt_px_adj", pac * (1.0 + lim_e)), ("is_zt", is_zt), ("is_dt", is_dt), ("is_locked_dt", is_ldt), ("buyable_open_e", buy_o), ("sellable_open_e", sell_o), ("sellable_close_strict", ht & (~is_dt) & np.isfinite(ac_ff)), ("sellable_close_nonldt", ht & (~is_ldt) & np.isfinite(ac_ff))]:
        ext[k] = np.hstack([hub[k], a])
    print(f"  [hub ext] +{K} W7B tickers -> M={ext['M']} RSS={rss_mb()} MB", flush=True)
    return ext


def load_p1_base(cutoff: str = "2026-12-02", req_w7b_tickers: list[str] | None = None, include_vault: bool = False) -> dict[str, Any]:
    hub, siphon = eng.load_w3b_hub_and_siphon(cutoff)
    if req_w7b_tickers:
        hub = extend_hub_for_tickers(hub, req_w7b_tickers, cutoff=cutoff)
    w2b_cache = W2B_DIR / "_cache"
    if cutoff <= "2024-12-31":
        dfs = {f: pd.read_parquet(w2b_cache / f"trunc_{f.lower()}_20241231.parquet") for f in ("S1", "S2", "S3", "S4")}
    elif include_vault:
        dfs = {f: pd.concat([pd.read_parquet(w2b_cache / f"pool_{f.lower()}_isval.parquet"), pd.read_parquet(w2b_cache / f"pool_{f.lower()}_vault.parquet")], ignore_index=True) for f in ("S1", "S2", "S3", "S4")}
    else:
        dfs = {f: pd.read_parquet(w2b_cache / f"pool_{f.lower()}_isval.parquet") for f in ("S1", "S2", "S3", "S4")}
    dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)
    tags = eng.load_mapped_tags(hub, dfs)
    specs = r89.get_wave5_term_specs()
    mu_map = json.loads((W5_CACHE / "r8_r9_locked_candidates.json").read_text())["mu_map"]
    r10_w5.prepare_scores_on_dfs(dfs, specs, mu_map)
    return {"hub": hub, "siphon": siphon, "slim_ctx": None, "dfs": dfs, "tags": tags, "specs": specs, "mu_map": mu_map}


def build_p1_v3_queues(p1: dict[str, Any], th_map: dict[str, float] | None = None, s2_wm: float = 1.0) -> dict[str, dict[int, list[dict[str, Any]]]]:
    th = th_map or {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    qq = {}
    for f in ("S1", "S2", "S3", "S4"):
        df = p1["dfs"][f]
        tdf = df[["date", "ticker", "name", "sw2", "buyable_next", "gap_pct"] + [c for c in ("pol_sc", "r1", "amt20_yi", "j", "tie_orig", "orig_pass_gate") if c in df.columns]].copy()
        if abs(s2_wm - 1.0) < 1e-6:
            tdf["sc_eval"] = sim_e.gcol(df, "sc_2b" if f in ("S2", "S4") else "sc_orig", np.nan)
        else:
            sc_v, _ = r89.score_from_w5_spec(df, None, p1["specs"], f, w_mult=s2_wm)
            tdf["sc_eval"] = sc_v
        qq[f] = sim_e.build_fam_queue_w5(tdf, f, p1["hub"], "sc_eval", th[f])
    return qq


def build_w7b_swing_queue(
    df_pool: pd.DataFrame, outcomes: pd.DataFrame, hub: dict[str, Any],
    sc_col: str, tie_col: str, min_thr: float = 55.0,
    buy_mode: str = "MODE_B", pol_col: str = "pol_macro_amp",
) -> dict[int, list[dict[str, Any]]]:
    d2i, t2m, T = hub["d2i"], hub["t2m"], int(hub["T"])
    sc_a = pd.to_numeric(df_pool[sc_col], errors="coerce").to_numpy(float)
    tie_a = pd.to_numeric(df_pool[tie_col], errors="coerce").fillna(0.0).to_numpy(float)
    pol_a = pd.to_numeric(df_pool[pol_col], errors="coerce").fillna(0.0).to_numpy(float)
    ed_col = "t1_date" if buy_mode == "MODE_A" else "t2_date"
    gap_col = "t1_op_ret" if buy_mode == "MODE_A" else "t2_op_ret"
    ok = outcomes["ok"].to_numpy(bool) & (sc_a >= float(min_thr))

    rows = []
    for idx in np.flatnonzero(ok):
        sd = str(df_pool["sig_date"].iloc[idx])
        ed = str(df_pool[ed_col].iloc[idx])
        sig_t, ent_t = d2i.get(sd, -1), d2i.get(ed, -1)
        tk = str(df_pool["ticker"].iloc[idx])
        m = t2m.get(tk, -1)
        if sig_t < 0 or ent_t < 0 or ent_t >= T - 1 or m < 0:
            continue
        p_ao = float(hub["ao"][ent_t, m])
        if not (bool(hub["ht"][ent_t, m]) and bool(hub["buyable_open_e"][ent_t, m]) and np.isfinite(p_ao) and p_ao > 0):
            continue
        rows.append({
            "ent_t": ent_t, "sig_t": sig_t, "m": m, "code": str(df_pool["code6"].iloc[idx]).zfill(6),
            "ticker": tk, "score": float(sc_a[idx]), "tie": float(tie_a[idx]), "pol_amp": float(pol_a[idx]),
            "buy_mode": "OPEN", "p_in": p_ao, "name": str(df_pool["name"].iloc[idx]),
            "sw2": str(df_pool["best_sub_id"].iloc[idx]),
            "gap_pct": round(float(df_pool[gap_col].iloc[idx]) * 100.0, 2) if pd.notna(df_pool[gap_col].iloc[idx]) else 0.0,
            "d1_amt_yi": float(df_pool["amt_yi"].iloc[idx]), "is_20": bool(int(df_pool["is_20cm"].iloc[idx]) == 1),
        })
    if not rows:
        return {}
    sub = pd.DataFrame(rows).sort_values(["ent_t", "score", "tie", "code"], ascending=[True, False, False, True], kind="mergesort")
    q: dict[int, list[dict[str, Any]]] = {}
    for et, grp in sub.groupby("ent_t", sort=False):
        q[int(et)] = [{**r._asdict(), "rank": rk} for rk, r in enumerate(grp.itertuples(index=False), 1)]
    return q


def _eval_w7b_pos_exit(pos: dict[str, Any], t: int, hub: dict[str, Any], w7b_ecfg: dict[str, Any]) -> tuple[bool, str]:
    m = pos["m"]
    age = t - pos["ent_t"] + 1
    mode = w7b_ecfg.get("mode", "FIXED")
    hb = int(w7b_ecfg.get("h", 4))
    h_amp = int(w7b_ecfg.get("h_amp", 8))
    pol_thr = float(w7b_ecfg.get("pol_thr", 1.3))
    ext_zt = bool(w7b_ecfg.get("ext_zt", True))
    is_pol = float(pos.get("pol_amp", 0.0)) >= pol_thr
    hb_eff = h_amp if (mode == "POL_AMP_HOLD" and is_pol) else hb
    is_zt = bool(hub["is_zt"][t, m])
    cur_ac = float(pos["last_ac"])
    cr = cur_ac / pos["px_in"] - 1.0

    if mode in ("FIXED", "POL_AMP_HOLD"):
        if age >= hb_eff and ((not ext_zt) or (not is_zt) or age >= hb_eff + 5):
            return True, f"{'POL_AMP' if (mode == 'POL_AMP_HOLD' and is_pol) else 'FIXED'}_H{hb_eff}"
        return False, ""
    if mode == "STAG_OR_TRAIL":
        if age >= int(w7b_ecfg.get("stagnant_age", 2)) and (not is_zt) and cr <= float(w7b_ecfg.get("stagnant_cut", -0.02)):
            return True, f"STAG_CUT_D{age}"
        if age >= hb and (not is_zt):
            w5 = hub["ac_ff"][max(0, t - 4) : t + 1, m]
            ma5 = float(np.nanmean(w5)) if np.isfinite(w5).sum() >= 3 else cur_ac
            if is_pol and age < h_amp and cur_ac >= ma5 * 0.995 and cr > 0.02:
                return False, ""
            if (cur_ac < ma5 * 0.995) or (not is_pol):
                return True, f"TRAIL_H{age}"
        if age >= h_amp and ((not ext_zt) or (not is_zt) or age >= h_amp + 5):
            return True, f"MAX_H{h_amp}"
        return False, ""
    trig = age >= hb and ((not ext_zt) or (not is_zt) or age >= hb + 5)
    return trig, f"FIXED_H{hb}" if trig else ""


def run_w7b_merged_sim(
    p1: dict[str, Any], v3_sigs: dict[str, dict[int, list[dict[str, Any]]]],
    w7b_queue: dict[int, list[dict[str, Any]]] | None = None,
    active_fams: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
    start_date: str = "2021-01-04", end_date: str = "2025-06-30", rt_bps: float = 30.0,
    v3_thrs: dict[str, float] | None = None, h1: int = 15,
    w7b_ecfg: dict[str, Any] | None = None, arb_mode: str = "IDLE_FILL",
    arb_params: dict[str, Any] | None = None, swing_min_flat_days: int = 0,
) -> dict[str, Any]:
    hub, siphon, v3_tags, slim_ctx = p1["hub"], p1["siphon"], p1["tags"], p1["slim_ctx"]
    th = v3_thrs or {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "W7B": 75.0}
    hcfg = {"mode": "FIXED", "holds": {"S1": h1, "S2": 10, "S3": 10, "S4": 20, "W7B": int((w7b_ecfg or {}).get("h", 4))}}
    ap, we = arb_params or {}, w7b_ecfg or {"mode": "FIXED", "h": 4, "ext_zt": True}
    dates = hub["dates"]
    i0, i1 = int(np.searchsorted(dates, start_date, side="left")), int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    cb, cs = w3e.calc_fee_rates(rt_bps, fee_mode="fusion")
    bull_arr = eng.build_ew_regime(siphon, hub)
    prio_rk = {st: -k for k, st in enumerate(("S1", "S3", "S2", "S4", "W7B"))}
    cash, pos, last_exit_t, last_s1_sig, flat_days = 1.0, None, -999, -999, 0
    held_vec, pret = np.zeros(T_w, dtype=np.float64), np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []

    def _try_v3(t: int, fam: str) -> tuple | None:
        if fam not in active_fams: return None
        ts = t - 1
        if ts < i0 or (fam == "S1" and ts - last_s1_sig < 8): return None
        raw = v3_sigs.get(fam, {}).get(ts, [])
        thr = th[fam]
        cands = [c for c in raw if float(c["score"]) >= thr and (fam == "S4" or not v3_tags.get((ts, c["m"]), False))]
        if not cands: return None
        if fam == "S2":
            cands = [c for c in cands if bool(hub["ht"][t, c["m"]] and hub["buyable_v3"][t, c["m"]] and np.isfinite(hub["ao"][t, c["m"]]) and hub["ao"][t, c["m"]] > 0)]
        for rk_i, c in enumerate(cands[:3], 1):
            if c["buyable_next"]:
                return c, float(hub["ao"][t, c["m"]]), float(c["gap_pct"]), rk_i, ts, thr
        return None

    def _pick(cmap: dict[str, tuple[str, Any]]) -> tuple[str, str, Any] | None:
        if not cmap: return None
        if "S1" in cmap: return "S1", cmap["S1"][0], cmap["S1"][1]
        if "S4" in cmap and arb_mode != "DYN_OVER_S4": return "S4", cmap["S4"][0], cmap["S4"][1]
        if arb_mode == "IDLE_FILL" or "W7B" not in cmap:
            prim = {k: v for k, v in cmap.items() if k != "W7B"}
            pool = prim if prim else cmap
            wf = max(pool.keys(), key=lambda f: prio_rk.get(f, -99))
            return wf, pool[wf][0], pool[wf][1]
        cw = cmap["W7B"][1]
        scw = float(cw["score"])
        if arb_mode in ("WEAK_S2_SWAP", "DYN_COMP_S23"):
            if "S3" in cmap:
                sc3 = float(cmap["S3"][1][0]["score"])
                if arb_mode == "DYN_COMP_S23" and sc3 < float(ap.get("s3_cap", 120.0)) and scw >= float(ap.get("w7b_s3_ov", 84.0)):
                    return "W7B", "SWING", cw
                return "S3", cmap["S3"][0], cmap["S3"][1]
            if "S2" in cmap:
                sc2 = float(cmap["S2"][1][0]["score"])
                if sc2 < float(ap.get("s2_cap", 94.0)) and scw >= float(ap.get("w7b_s2_ov", 78.0)):
                    return "W7B", "SWING", cw
                return "S2", cmap["S2"][0], cmap["S2"][1]
            return "W7B", "SWING", cw
        if arb_mode == "JOINT_S3_W7B":
            is_pol_hi = float(cw.get("pol_amp", 0.0)) >= float(we.get("pol_thr", 1.3)) or scw >= float(ap.get("w7b_s3_ov", 82.0))
            if "S3" in cmap:
                sc3 = float(cmap["S3"][1][0]["score"])
                if is_pol_hi and (scw - th["W7B"]) > (sc3 - th["S3"]) * float(ap.get("s3_scale", 1.0)) + float(ap.get("w7b_bias", 0.0)):
                    return "W7B", "SWING", cw
                return "S3", cmap["S3"][0], cmap["S3"][1]
            if "S2" in cmap:
                sc2 = float(cmap["S2"][1][0]["score"])
                if sc2 < float(ap.get("s2_cap", 94.5)) and scw >= float(ap.get("w7b_s2_ov", 78.0)):
                    return "W7B", "SWING", cw
                return "S2", cmap["S2"][0], cmap["S2"][1]
            return "W7B", "SWING", cw
        wf = max(cmap.keys(), key=lambda f: prio_rk.get(f, -99))
        return wf, cmap[wf][0], cmap[wf][1]

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if wt == 0: prev_eq = 1.0
        ex_today = False
        if pos is not None and pos["pending"]:
            m = pos["m"]
            sok = hub["sellable_open_v3"][t, m] if pos["kind"] == "V3" else hub["sellable_open_e"][t, m]
            if hub["ht"][t, m] and sok and np.isfinite(hub["ao"][t, m]) and hub["ao"][t, m] > 0:
                ex_px = float(hub["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - cs)
                net_r = float(proc / pos["cb"] - 1.0)
                ml, mc = w3e._compute_mae(hub, pos["ent_t"], t, m, pos["px_in"], inc_ex=False)
                trades.append({
                    "strat": pos["strat"], "ticker": str(hub["tickers"][m]), "code": str(hub["codes"][m]),
                    "name": pos["name"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]),
                    "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t]),
                    "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(t),
                    "hold_days": int(t - pos["ent_t"]), "score": float(pos["sc"]), "pol_amp": float(pos.get("pol_amp", 0.0)),
                    "entry_adj_px": float(pos["px_in"]), "exit_adj_px": float(ex_px),
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2), "mae_low_pct": ml, "exit_reason": pos["reason"],
                })
                cash, pos, last_exit_t, ex_today, flat_days = proc, None, t, True, 0
        if pos is None and not ex_today: flat_days += 1
        if t < i1 and pos is None and (t - last_exit_t >= 1):
            mc: dict[str, tuple[str, Any]] = {}
            for f in ("S1", "S2", "S3", "S4"):
                v = _try_v3(t, f)
                if v is not None: mc[f] = ("V3", v)
            if "W7B" in active_fams and w7b_queue is not None and flat_days >= swing_min_flat_days:
                for c in w7b_queue.get(t, []):
                    if c["sig_t"] >= i0 and float(c["score"]) >= th["W7B"]:
                        mc["W7B"] = ("SWING", c); break
            if mc:
                wf, typ, obj = _pick(mc)
                if typ == "V3":
                    c, px_e, gap_v, rk_i, ts, thr_e = obj
                    m, sc_v, pa_v, nm, sw2n = int(c["m"]), float(c["score"]), 0.0, c["name"], c["sw2"]
                    if wf == "S1": last_s1_sig = ts
                else:
                    c = obj; m, px_e, gap_v, rk_i, ts = int(c["m"]), float(c["p_in"]), float(c["gap_pct"]), int(c["rank"]), int(c["sig_t"])
                    thr_e, sc_v, pa_v, nm, sw2n = th["W7B"], float(c["score"]), float(c.get("pol_amp", 0.0)), c["name"], c["sw2"]
                is20 = bool(int(hub["board_id"][m]) in (2, 3))
                bull = bool(bull_arr[ts]) if 0 <= ts < len(bull_arr) else True
                hb, hm, hx = eng.resolve_structural_hold(wf if typ == "V3" else "S2", sc_v, thr_e, is20, bull, hcfg) if typ == "V3" else (int(we.get("h", 4)), 0, 0)
                pos = {"kind": typ, "strat": wf, "m": m, "sig_t": ts, "ent_t": t, "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + cb)) / px_e, "last_ac": px_e, "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "is_swap_exit": False, "sc": sc_v, "pol_amp": pa_v, "rank": rk_i, "gap": gap_v, "name": nm, "sw2": sw2n, "H_base": hb, "H_mid": hm, "H_max": hx}
                cash, flat_days = 0.0, 0
        if pos is not None:
            m = pos["m"]; held_vec[wt] = 1.0
            ht_t = bool(hub["ht"][t, m])
            cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
            cur_ah = float(hub["ah"][t, m]) if (ht_t and np.isfinite(hub["ah"][t, m]) and hub["ah"][t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
            if not pos["pending"]:
                trig, rsn = _eval_w7b_pos_exit(pos, t, hub, we) if pos["strat"] == "W7B" else sim_e.eval_w5_t2_exit(pos, t, hub, siphon, slim_ctx, {"mode": "FIXED"})
                if trig: pos["pending"], pos["reason"] = True, rsn
        else:
            end_eq = cash
        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0
    if pos is not None:
        m = pos["m"]; ex_px = float(pos["last_ac"]); proc = pos["sh"] * ex_px * (1.0 - cs); net_r = float(proc / pos["cb"] - 1.0)
        ml, _ = w3e._compute_mae(hub, pos["ent_t"], i1, m, pos["px_in"], inc_ex=False)
        trades.append({"strat": pos["strat"], "ticker": str(hub["tickers"][m]), "code": str(hub["codes"][m]), "name": pos["name"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[i1]), "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(i1), "hold_days": int(i1 - pos["ent_t"]), "score": float(pos["sc"]), "pol_amp": float(pos.get("pol_amp", 0.0)), "entry_adj_px": float(pos["px_in"]), "exit_adj_px": float(ex_px), "ret": net_r, "ret_pct": round(net_r * 100.0, 2), "mae_low_pct": ml, "exit_reason": "HOLDING_OPEN_EOD"})
    return {"dates": dates_w, "daily_ret": pret, "held_frac": held_vec, "trades": pd.DataFrame(trades), "c300": hub["c300_c"][i0 : i1 + 1]}
