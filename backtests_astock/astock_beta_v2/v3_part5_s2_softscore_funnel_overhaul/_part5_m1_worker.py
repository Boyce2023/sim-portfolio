#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_part5_m1_worker.py
Isolated memory-lean worker for V3 Part 5 Module 1:
Reads day_table.parquet & gate_masks.npz prepared by _part5_prep_worker.py,
produces top50_s2_soft_diagnosis.csv with Peak RSS < 1.2 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _part5_common as p5  # noqa: E402
import _part2_common as cm  # noqa: E402


def _load_sim_base_lite(base_cdir: Path, extra_cdir: Path) -> dict:
    """Load ONLY the lightweight mmap views needed for M1 MFE & gate audit."""
    mmaps = []
    dates_all = np.load(base_cdir / "dates.npy").astype("<U10")
    dates = np.load(extra_cdir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, str(dates[0]), side="left"))
    i_end = int(np.searchsorted(dates_all, str(dates[-1]), side="right"))
    sl = slice(i0, i_end)
    T = len(dates)

    def _mm(fn: str, ex: bool = False):
        m = np.load((extra_cdir if ex else base_cdir) / fn, mmap_mode="r")
        mmaps.append(m)
        return m if ex else m[sl]

    ht = _mm("has_trade.npy")
    ac_raw = _mm("adj_close.npy")
    N = ac_raw.shape[1]
    ac_ff = np.full((T, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 800):
        c1 = min(N, c0 + 800)
        hc = np.array(ht[:, c0:c1])
        acc = np.array(ac_raw[:, c0:c1])
        ac_ff[:, c0:c1] = pd.DataFrame(np.where(hc & (acc > 0), acc, np.nan).astype(np.float32)).ffill().to_numpy(np.float32)

    mdf = pd.read_parquet(extra_cdir / "macro.parquet")
    c3c = mdf["dmp_csi300_close"].to_numpy(np.float64)
    c1kc = mdf["dmp_csi1000_close"].to_numpy(np.float64)
    c3_r5 = np.zeros(T); c3_r5[5:] = c3c[5:] / c3c[:-5] - 1.0
    c1k_r5 = np.zeros(T); c1k_r5[5:] = c1kc[5:] / c1kc[:-5] - 1.0
    from s2_v2_cache import hyst
    g1c = hyst((mdf["dmp_chinext_close"] > mdf["chinext_ma60"]) | (mdf["dmp_csi300_close"] > mdf["csi300_ma60"]) | (mdf["dmp_csi1000_close"] > mdf["csi1000_ma60"]), 3)
    rebound_ok = (c3c > mdf["csi300_ma10"].to_numpy()) | (c1kc > mdf["csi1000_ma10"].to_numpy()) | (c3_r5 > 0.0) | (c1k_r5 > 0.0)

    return {
        "_mmaps": mmaps, "dates": dates, "T": T, "N": N, "i0": i0, "i_end": i_end,
        "tickers": np.load(base_cdir / "tickers.npy"),
        "ht": ht, "ac": ac_ff, "ah": _mm("adj_high.npy"), "ao": _mm("adj_open.npy"),
        "buy_d": _mm("buyable_day.npy"), "amt_y": _mm("amount_yuan.npy"), "a20": _mm("amt20_yi.npy"),
        "ma20": _mm("ma20.npy"), "pos180": _mm("pos180.npy", ex=True),
        "fh_cnt": _mm("fh_cnt.npy"), "pm_prev4q": _mm("pm_prev4q_max.npy"),
        "g1c": g1c, "rebound_ok": rebound_ok,
    }


def _f7_score_tie(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    rkw = df["rk_wave"].to_numpy(np.float32)
    rk20 = df["rk_20cm"].to_numpy(np.float32)
    p180 = df["pos180"].to_numpy(np.float32)
    fh = df["fh_cnt"].to_numpy(np.float32)
    pm = df["pm_prev4q"].to_numpy(np.float32)
    w_pts = np.where(rkw >= 0.90, 10, np.where(rkw >= 0.75, 5, np.where(rk20 >= 0.90, 5, 0)))
    crd = np.where((pm >= 3) | (fh >= 220), -10, np.where((pm >= 2) | (fh >= 120), -5, 0))
    clx = np.where((p180 >= 0.70) & (df["amtr20"].to_numpy(np.float32) >= 2.2) & (df["upsh1"].to_numpy(np.float32) >= 0.35) & (df["r1"].to_numpy(np.float32) < 0), -12, 0)
    sc = 60 + w_pts + df["R2_brk_vol"].to_numpy(np.int32) + df["R3_ignite"].to_numpy(np.int32) + df["R5_fund"].to_numpy(np.int32) + crd + clx
    rk = df["k2_rk_t5_r20"].to_numpy(np.int16)
    stk = df["sw2_streak"].to_numpy(np.float32)
    sc = sc + np.where(rk <= 8, 10, np.where(rk <= 20, 4, np.where(rk > 40, -8, 0))) - np.where(stk >= 3, 6, 0)
    tie = (np.nan_to_num(rkw, nan=0.0) + 0.2 * np.nan_to_num(df["sw2_el"].to_numpy(np.float32), nan=0.5)).astype(np.float32)
    return sc.astype(np.int16), tie


def _collect_top50_rows(env: dict, day_dfs: dict[int, pd.DataFrame], ts_list: list[int], sample_type: str, pool_name: str) -> list[dict]:
    T = env["T"]
    obs = []
    for ts in ts_list:
        ent_t = ts + 1
        if ent_t >= T or ts not in day_dfs or day_dfs[ts].empty:
            continue
        df = day_dfs[ts]
        js_all = df["j"].to_numpy(dtype=np.int32)
        buy_ok = np.asarray(env["buy_d"][ent_t, js_all], bool) & np.isfinite(env["ao"][ent_t, js_all]) & (np.asarray(env["ao"][ent_t, js_all]) > 0)
        if pool_name == "V21_FUNNEL_TOP50":
            m_use = buy_ok & df["in_fnl_v21"].to_numpy(bool)
            sc_v, tv_v = df["score_v21"].to_numpy(np.int16), df["tie_v21"].to_numpy(np.float32)
        elif pool_name == "BROAD_V21_SCORE_TOP50":
            m_use = buy_ok
            sc_v, tv_v = df["score_v21"].to_numpy(np.int16), df["tie_v21"].to_numpy(np.float32)
        elif pool_name == "BROAD_F7_SOFTSCORE_TOP50":
            m_use = buy_ok
            sc_v, tv_v = _f7_score_tie(df)
        else:
            raise ValueError(pool_name)

        idx = np.flatnonzero(m_use)
        if len(idx) == 0:
            continue
        ord_i = np.lexsort((-tv_v[idx], -sc_v[idx]))[:50]
        sel = idx[ord_i]
        js = js_all[sel]
        mfe_d = cm.compute_forward_mfe_vx(ent_t, ts, js, env["ht"], env["ao"], env["ah"], env["ac"], env["amt_y"], env["a20"], T, horizons=(20, 30, 40, 60))
        sig_ds = str(env["dates"][ts])
        for rk_i, k_i in enumerate(range(len(js)), 1):
            m20, m30, m40, m60 = float(mfe_d["mfe20"][k_i]), float(mfe_d["mfe30"][k_i]), float(mfe_d["mfe40"][k_i]), float(mfe_d["mfe60"][k_i])
            vx60 = float(mfe_d["vx60"][k_i])
            obs.append({
                "signal_date": sig_ds, "rank": rk_i, "score": int(sc_v[sel[k_i]]),
                "mfe20": m20, "mfe30": m30, "mfe40": m40, "mfe60": m60,
                "td60": int(m60 >= 40.0 and vx60 >= 2.0),
            })
    obs_df = pd.DataFrame(obs)
    if obs_df.empty:
        return []

    rows_out = []
    tiers = [
        ("Rank1", lambda d: d["rank"] == 1),
        ("Top5", lambda d: d["rank"] <= 5),
        ("6_15", lambda d: (d["rank"] >= 6) & (d["rank"] <= 15)),
        ("16_30", lambda d: (d["rank"] >= 16) & (d["rank"] <= 30)),
        ("31_50", lambda d: (d["rank"] >= 31) & (d["rank"] <= 50)),
        ("TOP50_ALL", lambda d: d["rank"] >= 1),
    ]
    for p_lbl, d0, d1 in [("2021_2024", cm.TUNE_START, cm.TUNE_END), ("2025_2026", cm.BLIND_START, cm.CUTOFF_DATE), ("2021_2026", cm.TUNE_START, cm.CUTOFF_DATE)]:
        sub = obs_df[(obs_df["signal_date"] >= d0) & (obs_df["signal_date"] <= d1)]
        if sub.empty:
            continue
        r60_l, r30_l = [], []
        for _, grp in sub.groupby("signal_date", sort=False):
            v6 = cm.safe_spearman(-grp["rank"].to_numpy(float), grp["mfe60"].to_numpy(float))
            v3 = cm.safe_spearman(-grp["rank"].to_numpy(float), grp["mfe30"].to_numpy(float))
            if np.isfinite(v6): r60_l.append(v6)
            if np.isfinite(v3): r30_l.append(v3)
        rho60_m = round(float(np.mean(r60_l)), 4) if r60_l else None
        rho30_m = round(float(np.mean(r30_l)), 4) if r30_l else None

        for t_lbl, fn in tiers:
            ss = sub[fn(sub)]
            if ss.empty:
                continue
            rows_out.append({
                "record_kind": "TOP50_TIER", "sample_type": sample_type, "pool_name": pool_name,
                "period": p_lbl, "tier": t_lbl, "n_nodes": int(ss["signal_date"].nunique()), "n_obs": int(len(ss)),
                "rho60_rank": rho60_m if t_lbl == "TOP50_ALL" else None,
                "rho30_rank": rho30_m if t_lbl == "TOP50_ALL" else None,
                "med_mfe30": round(float(ss["mfe30"].median()), 2), "mean_mfe30": round(float(ss["mfe30"].mean()), 2),
                "mfe30_ge30_pct": round(float((ss["mfe30"] >= 30.0).mean() * 100.0), 2),
                "mfe30_ge40_pct": round(float((ss["mfe30"] >= 40.0).mean() * 100.0), 2),
                "med_mfe40": round(float(ss["mfe40"].median()), 2),
                "mfe40_ge20_pct": round(float((ss["mfe40"] >= 20.0).mean() * 100.0), 2),
                "med_mfe60": round(float(ss["mfe60"].median()), 2), "mean_mfe60": round(float(ss["mfe60"].mean()), 2),
                "mfe60_ge40_pct": round(float((ss["mfe60"] >= 40.0).mean() * 100.0), 2),
                "td60_2x_pct": round(float(ss["td60"].mean() * 100.0), 2),
                "flop20_lt5_pct": round(float((ss["mfe20"] < 5.0).mean() * 100.0), 2),
                "mfe60_ge40_cnt": int((ss["mfe60"] >= 40.0).sum()), "td60_2x_cnt": int(ss["td60"].sum()),
                "share_of_total_td60_2x_pct": None, "inst20_td60_2x_cnt": None, "unique_ticker_td60_2x_cnt": None,
            })
    return rows_out


def _audit_3gates(env: dict, gm: dict[str, np.ndarray], ts_list: list[int], sample_type: str) -> list[dict]:
    T = env["T"]
    buckets = [
        "TOTAL_ELIG", "GATE1_KILL_STOCK_HARD", "GATE1_SUB_LE_MA20",
        "GATE1_SUB_POS180_LOW", "GATE1_SUB_POS180_HIGH",
        "GATE2_KILL_CAP_ROT", "GATE3_KILL_K1_K2_FUNNEL", "KEPT_V21_FUNNEL",
    ]
    per_defs = [("2021_2024", cm.TUNE_START, cm.TUNE_END), ("2025_2026", cm.BLIND_START, cm.CUTOFF_DATE), ("2021_2026", cm.TUNE_START, cm.CUTOFF_DATE)]
    agg = {
        (p_lbl, bk): {"nodes": set(), "n_obs": 0, "m60_40": 0, "td2x": 0, "inst20_td": 0, "tks_td": set(), "mfe60_l": [], "mfe30_ok": 0}
        for p_lbl, _, _ in per_defs for bk in buckets
    }
    for ts in ts_list:
        ent_t = ts + 1
        if ent_t >= T:
            continue
        ds = str(env["dates"][ts])
        js = np.flatnonzero(gm["elig"][ts] & env["buy_d"][ent_t] & np.isfinite(env["ao"][ent_t]) & (env["ao"][ent_t] > 0))
        if len(js) == 0:
            continue
        mfe_d = cm.compute_forward_mfe_vx(ent_t, ts, js, env["ht"], env["ao"], env["ah"], env["ac"], env["amt_y"], env["a20"], T, horizons=(30, 60))
        m30, m60, vx60 = mfe_d["mfe30"], mfe_d["mfe60"], mfe_d["vx60"]
        m60_ok = m60 >= 40.0
        td_ok = m60_ok & (vx60 >= 2.0)
        m30_ok = m30 >= 30.0
        inst20_ok = (np.asarray(env["fh_cnt"][ts, js], float) >= 20.0) | (np.asarray(env["pm_prev4q"][ts, js], float) >= 1.0)
        s_hard = gm["stock_hard"][ts, js]
        sec_ok = gm["sec_cap_rot"][ts, js]
        fnl_ok = gm["fnl_v21"][ts, js]
        ab20 = np.asarray(env["ac"][ts, js] > env["ma20"][ts, js], bool)
        p180 = np.asarray(env["pos180"][ts, js], float)
        b_masks = {
            "TOTAL_ELIG": np.ones(len(js), dtype=bool),
            "GATE1_KILL_STOCK_HARD": ~s_hard,
            "GATE1_SUB_LE_MA20": (~s_hard) & (~ab20),
            "GATE1_SUB_POS180_LOW": (~s_hard) & ab20 & (p180 < 0.45),
            "GATE1_SUB_POS180_HIGH": (~s_hard) & ab20 & (p180 > 0.90),
            "GATE2_KILL_CAP_ROT": s_hard & (~sec_ok),
            "GATE3_KILL_K1_K2_FUNNEL": s_hard & sec_ok & (~fnl_ok),
            "KEPT_V21_FUNNEL": fnl_ok,
        }
        for p_lbl, d0, d1 in per_defs:
            if not (d0 <= ds <= d1): continue
            for bk, bm in b_masks.items():
                if not bm.any(): continue
                d_ag = agg[(p_lbl, bk)]
                d_ag["nodes"].add(ds); d_ag["n_obs"] += int(bm.sum())
                d_ag["m60_40"] += int((bm & m60_ok).sum()); d_ag["td2x"] += int((bm & td_ok).sum())
                d_ag["inst20_td"] += int((bm & td_ok & inst20_ok).sum())
                d_ag["mfe30_ok"] += int((bm & m30_ok).sum())
                for j_td in js[bm & td_ok]:
                    d_ag["tks_td"].add(str(env["tickers"][int(j_td)]))
                if sample_type == "CKPT_20D":
                    d_ag["mfe60_l"].append(m60[bm])

    rows_out = []
    for p_lbl, _, _ in per_defs:
        tot_td = max(1, agg[(p_lbl, "TOTAL_ELIG")]["td2x"])
        for bk in buckets:
            d_ag = agg[(p_lbl, bk)]
            if d_ag["n_obs"] == 0: continue
            m60_arr = np.concatenate(d_ag["mfe60_l"]) if d_ag["mfe60_l"] else np.array([], dtype=float)
            rows_out.append({
                "record_kind": "GATE_FALSE_KILL", "sample_type": sample_type, "pool_name": "V21_3GATE_AUDIT",
                "period": p_lbl, "tier": bk, "n_nodes": int(len(d_ag["nodes"])), "n_obs": int(d_ag["n_obs"]),
                "rho60_rank": None, "rho30_rank": None, "med_mfe30": None, "mean_mfe30": None,
                "mfe30_ge30_pct": round(d_ag["mfe30_ok"] / d_ag["n_obs"] * 100.0, 2), "mfe30_ge40_pct": None,
                "med_mfe40": None, "mfe40_ge20_pct": None,
                "med_mfe60": round(float(np.nanmedian(m60_arr)), 2) if len(m60_arr) else None,
                "mean_mfe60": round(float(np.nanmean(m60_arr)), 2) if len(m60_arr) else None,
                "mfe60_ge40_pct": round(d_ag["m60_40"] / d_ag["n_obs"] * 100.0, 2),
                "td60_2x_pct": round(d_ag["td2x"] / d_ag["n_obs"] * 100.0, 2), "flop20_lt5_pct": None,
                "mfe60_ge40_cnt": int(d_ag["m60_40"]), "td60_2x_cnt": int(d_ag["td2x"]),
                "share_of_total_td60_2x_pct": round(d_ag["td2x"] / tot_td * 100.0, 2),
                "inst20_td60_2x_cnt": int(d_ag["inst20_td"]), "unique_ticker_td60_2x_cnt": int(len(d_ag["tks_td"])),
            })
    return rows_out


def run_m1(work_dir: Path) -> None:
    t0 = time.time()
    env = _load_sim_base_lite(p5.CACHE_NF_FULL, p5.S2_EXTRA_FULL)
    T = env["T"]
    d2i = {str(d): i for i, d in enumerate(env["dates"])}

    tr_ref = pd.read_csv(cm.S2_V21_DIR / "trades_2021_2026.csv")
    td_ts = [d2i[str(d)] for d in tr_ref["signal_date"]]
    last_t, ck_ts = -999, []
    for ts in range(T - 1):
        if bool(env["g1c"][ts] & env["rebound_ok"][ts]) and (ts - last_t >= 20):
            ck_ts.append(ts); last_t = ts
    all_ts = [int(t) for t in np.flatnonzero(env["g1c"] & env["rebound_ok"]) if int(t) + 1 < T]

    gm = dict(np.load(work_dir / "gate_masks.npz"))
    gate_rows = _audit_3gates(env, gm, ck_ts, "CKPT_20D") + _audit_3gates(env, gm, all_ts, "ALL_ACTIVE_DAYS")
    del gm; gc.collect()

    need_ts = set(ck_ts) | set(td_ts)
    tbl = pd.read_parquet(work_dir / "day_table.parquet", filters=[("ts", "in", sorted(need_ts))])
    day_dfs = {int(ts_k): grp.reset_index(drop=True) for ts_k, grp in tbl.groupby("ts", sort=False)}
    del tbl; gc.collect()

    top50_rows: list[dict] = []
    for s_lbl, ts_l in [("CKPT_20D", ck_ts), ("TRADE_DAYS", td_ts)]:
        for p_nm in ("V21_FUNNEL_TOP50", "BROAD_V21_SCORE_TOP50", "BROAD_F7_SOFTSCORE_TOP50"):
            top50_rows.extend(_collect_top50_rows(env, day_dfs, ts_l, s_lbl, p_nm))

    for m in env["_mmaps"]:
        cm.close_mm(m)
    gc.collect()

    df_out = pd.DataFrame(top50_rows + gate_rows)
    df_out.to_csv(work_dir / "top50_s2_soft_diagnosis.csv", index=False, encoding="utf-8-sig")
    meta = {"rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1), "n_rows": int(len(df_out))}
    (work_dir / "m1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    assert meta["rss_mb"] < 1800.0, f"M1 RSS exceeded 1.8 GB: {meta['rss_mb']}"
    print(f"[M1 Worker] Done in {meta['elapsed_sec']}s RSS={meta['rss_mb']} MB rows={meta['n_rows']}")


if __name__ == "__main__":
    run_m1(Path(sys.argv[1]))
