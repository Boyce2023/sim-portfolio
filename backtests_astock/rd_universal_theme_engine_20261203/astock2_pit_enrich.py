#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
astock2_pit_enrich.py — Attach F1 (SW2 3-layer heat + regime), F2 (KPL 20d PIT pulse
S3_Theme_SecIn20 + 120d-drawdown/5d-rebound), F3 (US_CHAINS_S4 1d/5d/20d/exSPY),
F4 (Policy bottom & W1B macro T-1), and F5 (Reg tox notices <= 09:25) onto trades_all_features.parquet.
"""
from __future__ import annotations

import bisect
import json
import time
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from astock2_pit_factors import (
    HEAT_PIT, KPL_MERGED, PB_PIT, REG_PIT, TOX_PIT, W1B_PIT,
    build_sw_lookup, compute_us_chains_s4, get_sw_pit, map_sw_to_us_chain_s4, ptc,
)
from pit_data_loader import load_daily_zt_ledger
from theme_config import CACHE_DIR, SIM

A_DAILY = SIM / "data/cn_hk_price_db/a_daily.parquet"
A_DELIST = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"


def build_kpl_20d_pulse_lookup(needed_pairs: set[tuple[str, str]], trd_dates: list[str], sw_mp, sw2_inst_map) -> dict[tuple[str, str], dict[str, float]]:
    """Compute S3_Theme_SecIn20 KPL-only 20d theme pulse strictly <= prev_td."""
    t0 = time.time()
    prev_dts_need = {dt for dt, _ in needed_pairs}
    # Load KPL merged 2020-01..2026-11
    kpl_raw = {}
    kpl_codes = set()
    with open(KPL_MERGED, "r", encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            d = str(o.get("date", ""))[:10]
            if "2020-06-01" <= d <= "2026-11-30":
                pls = []
                for p in o.get("plates", []):
                    pn = str(p.get("plate", "")).strip()
                    if ptc.is_noise_plate(pn):
                        continue
                    cs = [str(s[0]).zfill(6) for s in p.get("stocks", []) if s]
                    if cs:
                        pls.append((pn, cs))
                        kpl_codes.update(cs)
                if pls:
                    kpl_raw[d] = pls

    kpl_codes.update(c for _, c in needed_pairs)
    cols = ["date", "ticker", "adj_close", "amount"]
    p1 = pd.read_parquet(A_DAILY, columns=cols, filters=[("date", ">=", pd.Timestamp("2020-06-01"))])
    p2 = pd.read_parquet(A_DELIST, columns=cols, filters=[("date", ">=", pd.Timestamp("2020-06-01"))])
    px = pd.concat([p1, p2], ignore_index=True)
    px["c6"] = px["ticker"].astype(str).str[:6]
    px = px[px["c6"].isin(kpl_codes)].copy()
    px["dt"] = px["date"].dt.strftime("%Y-%m-%d")
    px = px.sort_values(["c6", "dt"]).drop_duplicates(["c6", "dt"]).reset_index(drop=True)

    all_dts = sorted(set(trd_dates) | set(px["dt"].unique()))
    all_dts = [d for d in all_dts if "2020-06-01" <= d <= "2026-11-30"]
    d2i = {d: i for i, d in enumerate(all_dts)}
    codes = sorted(kpl_codes)
    c2j = {c: j for j, c in enumerate(codes)}
    T, N = len(all_dts), len(codes)

    ac = np.full((T, N), np.nan, dtype=np.float32)
    amt = np.zeros((T, N), dtype=np.float32)
    ti_arr = px["dt"].map(d2i).to_numpy(np.int32)
    ji_arr = px["c6"].map(c2j).to_numpy(np.int32)
    ac[ti_arr, ji_arr] = px["adj_close"].to_numpy(np.float32)
    amt[ti_arr, ji_arr] = np.nan_to_num(px["amount"].to_numpy(np.float32), nan=0.0)
    del px, p1, p2

    # Rolling amt20 (yi), r5, r20, dd120
    ac_df = pd.DataFrame(ac).ffill(limit=5)
    ac_f = ac_df.to_numpy(np.float32)
    r5 = np.full((T, N), np.nan, dtype=np.float32)
    r20 = np.full((T, N), np.nan, dtype=np.float32)
    r5[5:] = ac_f[5:] / np.maximum(ac_f[:-5], 1e-6) - 1.0
    r20[20:] = ac_f[20:] / np.maximum(ac_f[:-20], 1e-6) - 1.0
    amt20 = pd.DataFrame(amt).rolling(20, min_periods=5).mean().to_numpy(np.float32) / 1e8
    max120 = pd.DataFrame(ac_f).rolling(120, min_periods=20).max().to_numpy(np.float32)
    dd120 = ac_f / np.maximum(max120, 1e-6) - 1.0

    kpl_dq = defaultdict(deque)
    stk_20d = defaultdict(set)
    need_by_dt = defaultdict(set)
    for dt, c6 in needed_pairs:
        need_by_dt[dt].add(c6)

    out = {}
    for ti, ds in enumerate(all_dts):
        for pn, cs in kpl_raw.get(ds, []):
            jset = {c2j[c] for c in cs if c in c2j}
            if jset:
                kpl_dq[pn].append((ti, jset))
        if ti % 20 == 0:
            for pn, dq in list(kpl_dq.items()):
                while dq and dq[0][0] <= ti - 250:
                    dq.popleft()
                if not dq:
                    del kpl_dq[pn]

        if ds not in prev_dts_need:
            continue
        req_js = {c2j[c] for c in need_by_dt[ds] if c in c2j}
        if not req_js:
            continue

        a20_t = amt20[ti]
        r5_t, r20_t, dd_t = r5[ti], r20[ti], dd120[ti]
        liq_mask = np.isfinite(ac[ti]) & (a20_t >= 2.0)

        # Evaluate themes containing any requested stock in 20d
        j_best = {}
        for pn, dq in kpl_dq.items():
            while dq and dq[0][0] <= ti - 250:
                dq.popleft()
            mem, mem20 = set(), set()
            for tk, s in dq:
                mem.update(s)
                if tk > ti - 20:
                    mem20.update(s)
            hit_js = req_js & mem20
            if not hit_js:
                continue
            m_arr = np.fromiter(mem, dtype=np.int32)
            m_liq = m_arr[liq_mask[m_arr]]
            n_liq = len(m_liq)
            if n_liq < 5 or n_liq > 250:
                continue
            a_l = a20_t[m_liq]
            top5 = m_liq[np.argsort(-a_l)[: min(5, n_liq)]]
            t5_r20 = float(np.nanmean(r20_t[top5])) if np.isfinite(r20_t[top5]).any() else np.nan
            ew_r5 = float(np.nanmean(r5_t[m_liq])) if np.isfinite(r5_t[m_liq]).any() else np.nan
            ew_dd120 = float(np.nanmean(dd_t[m_liq])) if np.isfinite(dd_t[m_liq]).any() else np.nan
            # Weighted inst_lead3
            ivs, wvs = [], []
            for jm in m_liq:
                _, sw2 = get_sw_pit(sw_mp, codes[jm], ds)
                iv = sw2_inst_map.get((ds, sw2), np.nan)
                if np.isfinite(iv) and a20_t[jm] > 0:
                    ivs.append(iv); wvs.append(a20_t[jm])
            inst_aw = float(np.average(ivs, weights=wvs)) if ivs else np.nan
            for jm in hit_js:
                cand = (t5_r20 if np.isfinite(t5_r20) else -9.0, inst_aw if np.isfinite(inst_aw) else -9.0, pn, t5_r20, ew_r5, ew_dd120, inst_aw, n_liq)
                if jm not in j_best or cand > j_best[jm]:
                    j_best[jm] = cand

        for jm, (_, _, pn, t5r, r5v, ddv, insv, nliq) in j_best.items():
            out[(ds, codes[jm])] = {
                "a2_kpl_in20_theme": pn, "a2_kpl_in20_r20": t5r, "a2_kpl_in20_r5": r5v,
                "a2_kpl_in20_dd120": ddv, "a2_kpl_in20_inst_aw": insv, "a2_kpl_in20_nliq": nliq,
            }
    print(f"[F2 KPL 20d] Computed in {time.time() - t0:.1f}s ({len(out)} matched)", flush=True)
    return out


def enrich_all() -> pd.DataFrame:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "trades_all_features.parquet")
    _, _, trd_dates = load_daily_zt_ledger()
    d2i = {d: i for i, d in enumerate(trd_dates)}
    sw_mp = build_sw_lookup()

    # Prev trading day for each trade
    prev_tds = []
    for bd in df["buy_date"]:
        bi = d2i.get(bd)
        prev_tds.append(trd_dates[bi - 1] if (bi is not None and bi > 0) else "")
    df["prev_td"] = prev_tds

    # F1: SW2 3-layer heat (_t1 cols) + Regime (shifted by prev_td)
    ht = pd.read_parquet(HEAT_PIT)
    ht = ht[ht["theme_layer"] == "SW2"].copy()
    ht["dt"] = ht["trade_date"].astype(str).str[:10]
    sw2_inst_map = {(r.dt, str(r.theme_name)): float(r.inst_lead_minus_retail_lag_3layer) for r in ht.itertuples(index=False) if pd.notna(r.inst_lead_minus_retail_lag_3layer)}
    ht_cols = {
        "inst_lead_minus_retail_lag_3layer_t1": "a2_sw2_inst_lead3_t1",
        "inst_lead_minus_retail_lag_t1": "a2_sw2_inst_lead_t1",
        "heat_z_60d_t1": "a2_sw2_heat_z60_t1",
        "surge_ratio_5d_vs_60d_t1": "a2_sw2_surge_5v60_t1",
        "early_inst_golden_flag_t1": "a2_sw2_golden_t1",
        "flash_x_ir_resonance_t1": "a2_sw2_flash_ir_res_t1",
        "sw2_ew_ret_5d_t1": "a2_sw2_ew_r5_t1",
        "sw2_ew_ret_20d_t1": "a2_sw2_ew_r20_t1",
    }
    ht_map = {}
    for r in ht.itertuples(index=False):
        ht_map[(r.dt, str(r.theme_name))] = {v: getattr(r, k) for k, v in ht_cols.items()}

    reg = pd.read_parquet(REG_PIT)
    reg["dt"] = reg["trade_date"].astype(str).str[:10]
    reg_map = {r.dt: (float(r.heat_hhi_5d), float(r.top3_jaccard_5d), float(r.n_surging_themes_z15)) for r in reg.itertuples(index=False)}

    # F4: Policy Bottom & W1B strictly on prev_td (T-1)
    pb = pd.read_parquet(PB_PIT, columns=["date", "s2_four_gate_on", "days_since_hard_rescue", "me_t_is_rescue_5d"])
    pb["dt"] = pb["date"].astype(str).str[:10]
    pb_map = {r.dt: (int(r.s2_four_gate_on), float(r.days_since_hard_rescue), float(r.me_t_is_rescue_5d)) for r in pb.itertuples(index=False)}
    w1b = pd.read_parquet(W1B_PIT, columns=["date", "w1b_bench_dd60_prev1d", "w1b_pct_ma20_prev1d", "llm_is_rescue_5d"])
    w1b["dt"] = w1b["date"].astype(str).str[:10]
    w1b_map = {r.dt: (float(r.w1b_bench_dd60_prev1d), float(r.w1b_pct_ma20_prev1d), float(r.llm_is_rescue_5d)) for r in w1b.itertuples(index=False)}

    # F5: Reg tox notices strictly <= buy_date 09:25:00
    tox = pd.read_parquet(TOX_PIT, columns=["sec_code", "pub_datetime_cst"])
    tox["c6"] = tox["sec_code"].astype(str).str[:6].str.zfill(6)
    tox_dts = defaultdict(list)
    for r in tox.sort_values("pub_datetime_cst").itertuples(index=False):
        tox_dts[r.c6].append(str(r.pub_datetime_cst)[:19])

    # F3: US Chains S4
    us_s4_map = compute_us_chains_s4(df["buy_date"].tolist())

    # F2: KPL 20d Pulse (for primary leg)
    needed_pairs = {(r.prev_td, str(r.code6).split("|")[0].zfill(6)) for r in df.itertuples(index=False) if r.prev_td}
    kpl20_map = build_kpl_20d_pulse_lookup(needed_pairs, trd_dates, sw_mp, sw2_inst_map)

    extra_rows = []
    for r in df.itertuples(index=False):
        c0 = str(r.code6).split("|")[0].zfill(6)
        bd, ptd = r.buy_date, r.prev_td
        sw1, sw2 = get_sw_pit(sw_mp, c0, bd)
        hvals = ht_map.get((bd, sw2), {})
        rg = reg_map.get(ptd, (np.nan, np.nan, np.nan))
        pbv = pb_map.get(ptd, (0, np.nan, np.nan))
        wbv = w1b_map.get(ptd, (np.nan, np.nan, np.nan))

        cid = map_sw_to_us_chain_s4(sw1, sw2)
        if cid < 0 and r.primary_fine:
            cid = ptc.map_theme_to_us_chain(r.primary_fine)
        uvals = us_s4_map.get((bd, cid), {}) if cid >= 0 else {}
        kvals = kpl20_map.get((ptd, c0), {})

        # Tox notices counts in 10d / 30d / 60d up to bd 09:25:00
        dt_b = pd.Timestamp(bd)
        hi_s = f"{bd} 09:25:00"
        lo10 = (dt_b - pd.Timedelta(days=10)).strftime("%Y-%m-%d 00:00:00")
        lo30 = (dt_b - pd.Timedelta(days=30)).strftime("%Y-%m-%d 00:00:00")
        lo60 = (dt_b - pd.Timedelta(days=60)).strftime("%Y-%m-%d 00:00:00")
        td_list = tox_dts.get(c0, [])
        i_hi = bisect.bisect_right(td_list, hi_s)
        t10 = i_hi - bisect.bisect_left(td_list, lo10)
        t30 = i_hi - bisect.bisect_left(td_list, lo30)
        t60 = i_hi - bisect.bisect_left(td_list, lo60)

        row_d = {
            "a2_sw1": sw1, "a2_sw2": sw2,
            **{v: hvals.get(v, np.nan) for v in ht_cols.values()},
            "a2_reg_hhi_5d_t1": rg[0], "a2_reg_jaccard_5d_t1": rg[1], "a2_reg_surging_t1": rg[2],
            "a2_kpl_in20_theme": kvals.get("a2_kpl_in20_theme", ""),
            "a2_kpl_in20_r20": kvals.get("a2_kpl_in20_r20", np.nan),
            "a2_kpl_in20_r5": kvals.get("a2_kpl_in20_r5", np.nan),
            "a2_kpl_in20_dd120": kvals.get("a2_kpl_in20_dd120", np.nan),
            "a2_kpl_in20_inst_aw": kvals.get("a2_kpl_in20_inst_aw", np.nan),
            "a2_kpl_in20_nliq": kvals.get("a2_kpl_in20_nliq", 0),
            "a2_us_s4_cid": cid,
            "a2_us_s4_1d": uvals.get("1d", np.nan), "a2_us_s4_5d": uvals.get("5d", np.nan),
            "a2_us_s4_20d": uvals.get("20d", np.nan), "a2_us_s4_ex5": uvals.get("ex5", np.nan), "a2_us_s4_ex20": uvals.get("ex20", np.nan),
            "a2_pb_four_gate_t1": pbv[0], "a2_pb_days_rescue_t1": pbv[1], "a2_pb_me_rescue5d_t1": pbv[2],
            "a2_w1b_dd60_t1": wbv[0], "a2_w1b_pct_ma20_t1": wbv[1], "a2_w1b_rescue5d_t1": wbv[2],
            "a2_tox_10d": t10, "a2_tox_30d": t30, "a2_tox_60d": t60,
        }
        extra_rows.append(row_d)

    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(extra_rows)], axis=1)
    out.to_parquet(CACHE_DIR / "trades_full_unified.parquet", index=False)
    print(f"[astock2 PIT DONE in {time.time() - t0:.1f}s] Saved {len(out)} rows -> trades_full_unified.parquet", flush=True)
    return out


if __name__ == "__main__":
    enrich_all()
