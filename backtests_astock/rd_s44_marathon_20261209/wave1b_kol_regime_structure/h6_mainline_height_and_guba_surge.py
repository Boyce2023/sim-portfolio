#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""h6_mainline_height_and_guba_surge.py — H6a (sector max ret20/streak mainline gate) & H6b (Guba surge anti-overheat)."""
from __future__ import annotations
import bisect, json, os, pickle, sqlite3, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = OUT_DIR.parent.parent.parent
ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
for p in (OUT_DIR,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _w1b_lib as lib  # noqa: E402
import h4_step1_extract as h4e  # noqa: E402


def attach_h6a_sector_height(df_u: pd.DataFrame, cal: list[str]) -> pd.DataFrame:
    """Attach strictly T-1 (sig_date) SW2 & KPL max ret_20d and max streak (incl_self & peer_only)."""
    req_sd = set(df_u["sig_date"].astype(str).unique())
    sfc = pq.read_table(
        lib.SFC_PQ,
        columns=["date", "code6", "is_st", "listed_days", "ret_20d", "streak"],
        filters=[("date", "in", sorted(req_sd))],
    ).to_pandas()
    sfc = sfc[(~sfc["is_st"]) & (sfc["listed_days"] >= 10)].copy()
    sw_map = h4e.build_sw2_pit_map(cal)
    sfc["sw2"] = h4e.attach_sw2_array(sfc["date"].to_numpy(), sfc["code6"].to_numpy(), sw_map)
    _, r60_kpl = h4e.build_kpl_maps(cal)

    # Precompute SW2 top2 (val, code6) per (date, sw2) for incl_self & peer_only
    sfc_20 = sfc[sfc["listed_days"] >= 20].copy()
    sw_r20_top2, sw_stk_top2 = {}, {}
    for (dt, sw), g in sfc_20[sfc_20["sw2"] != ""].groupby(["date", "sw2"], sort=False):
        r20s = sorted(zip(g["ret_20d"].fillna(-9.0).to_numpy(float), g["code6"].to_numpy()), reverse=True)[:2]
        sw_r20_top2[(dt, sw)] = r20s
    for (dt, sw), g in sfc[sfc["sw2"] != ""].groupby(["date", "sw2"], sort=False):
        stks = sorted(zip(g["streak"].fillna(0).to_numpy(int), g["code6"].to_numpy()), reverse=True)[:2]
        sw_stk_top2[(dt, sw)] = stks

    # Same for KPL 60D
    kpl_r20_top2, kpl_stk_top2 = {}, {}
    by_dt_s20 = {dt: g for dt, g in sfc_20.groupby("date", sort=False)}
    by_dt_s10 = {dt: g for dt, g in sfc.groupby("date", sort=False)}
    for dt in req_sd:
        g20 = by_dt_s20.get(dt)
        if g20 is not None:
            p_lists = defaultdict(list)
            for c6, r20 in zip(g20["code6"].to_numpy(), g20["ret_20d"].fillna(-9.0).to_numpy(float)):
                for pn in r60_kpl.get((dt, c6), ()):
                    p_lists[pn].append((r20, c6))
            for pn, lst in p_lists.items():
                kpl_r20_top2[(dt, pn)] = sorted(lst, reverse=True)[:2]
        g10 = by_dt_s10.get(dt)
        if g10 is not None:
            p_lists = defaultdict(list)
            for c6, stk in zip(g10["code6"].to_numpy(), g10["streak"].fillna(0).to_numpy(int)):
                for pn in r60_kpl.get((dt, c6), ()):
                    p_lists[pn].append((stk, c6))
            for pn, lst in p_lists.items():
                kpl_stk_top2[(dt, pn)] = sorted(lst, reverse=True)[:2]

    def _top_val(top2_list, c6, peer_only=False):
        if not top2_list:
            return np.nan
        if not peer_only:
            return top2_list[0][0]
        for val, code in top2_list:
            if code != c6:
                return val
        return np.nan

    sw_arr = h4e.attach_sw2_array(df_u["sig_date"].to_numpy(), df_u["code6"].to_numpy(), sw_map)
    out = df_u.copy()
    out["sw2"] = sw_arr
    sw_r20_inc, sw_r20_peer, sw_stk_inc, sw_stk_peer = [], [], [], []
    kp_r20_inc, kp_r20_peer, kp_stk_inc, kp_stk_peer = [], [], [], []
    for sd, c6, sw in zip(out["sig_date"], out["code6"], sw_arr):
        sw_r20_inc.append(_top_val(sw_r20_top2.get((sd, sw)), c6, False))
        sw_r20_peer.append(_top_val(sw_r20_top2.get((sd, sw)), c6, True))
        sw_stk_inc.append(_top_val(sw_stk_top2.get((sd, sw)), c6, False))
        sw_stk_peer.append(_top_val(sw_stk_top2.get((sd, sw)), c6, True))
        pns = r60_kpl.get((sd, c6), ())
        kr_i = [v for pn in pns if np.isfinite(v := _top_val(kpl_r20_top2.get((sd, pn)), c6, False))]
        kr_p = [v for pn in pns if np.isfinite(v := _top_val(kpl_r20_top2.get((sd, pn)), c6, True))]
        ks_i = [v for pn in pns if np.isfinite(v := _top_val(kpl_stk_top2.get((sd, pn)), c6, False))]
        ks_p = [v for pn in pns if np.isfinite(v := _top_val(kpl_stk_top2.get((sd, pn)), c6, True))]
        kp_r20_inc.append(max(kr_i) if kr_i else np.nan)
        kp_r20_peer.append(max(kr_p) if kr_p else np.nan)
        kp_stk_inc.append(max(ks_i) if ks_i else np.nan)
        kp_stk_peer.append(max(ks_p) if ks_p else np.nan)
    out["sw2_max_r20"] = sw_r20_inc; out["sw2_peer_r20"] = sw_r20_peer
    out["sw2_max_stk"] = sw_stk_inc; out["sw2_peer_stk"] = sw_stk_peer
    out["kpl_max_r20"] = kp_r20_inc; out["kpl_peer_r20"] = kp_r20_peer
    out["kpl_max_stk"] = kp_stk_inc; out["kpl_peer_stk"] = kp_stk_peer
    out["sec_max_r20"] = np.fmax(out["sw2_max_r20"], out["kpl_max_r20"])
    out["sec_max_stk"] = np.fmax(out["sw2_max_stk"], out["kpl_max_stk"])
    return out


def attach_h6b_community(df_u: pd.DataFrame, cal: list[str]) -> pd.DataFrame:
    """Attach strictly PIT <= sig_date 15:00 community post counts & 20d surge ratio from BOTH DBs."""
    c6s = sorted(df_u["code6"].astype(str).str.zfill(6).unique().tolist())
    ph = ",".join("?" for _ in c6s)
    td_pos = {d: i for i, d in enumerate(cal)}

    def _to_eff_date(pdate: pd.Series, phm: pd.Series) -> list[str]:
        res = []
        for d_s, hm in zip(pdate, phm):
            idx = bisect.bisect_left(cal, d_s)
            if idx < len(cal) and cal[idx] == d_s:
                res.append(cal[idx] if hm <= "15:00" else (cal[idx + 1] if idx + 1 < len(cal) else "9999-99-99"))
            elif idx < len(cal):
                res.append(cal[idx])
            else:
                res.append("9999-99-99")
        return res

    # Source 1: astock_community_5y_pit.db (all sources)
    c1 = sqlite3.connect(f"file:{lib.SIM / 'data/astock_community_5y_pit.db'}?mode=ro", uri=True)
    df1 = pd.read_sql_query(
        f"SELECT symbol AS code6, substr(pub_datetime_cst,1,10) AS pdate, substr(pub_datetime_cst,12,5) AS phm "
        f"FROM community_posts WHERE symbol IN ({ph})", c1, params=c6s,
    )
    c1.close()
    df1["code6"] = df1["code6"].astype(str).str[-6:].str.zfill(6)
    df1["eff_d"] = _to_eff_date(df1["pdate"], df1["phm"])
    m1_cnt = df1.groupby(["code6", "eff_d"]).size().to_dict()

    # Source 2: xueqiu_guba_5y_pit.db (guba_posts + xueqiu_posts)
    c2 = sqlite3.connect(f"file:{lib.SIM / 'data/xueqiu_guba_5y_pit.db'}?mode=ro", uri=True)
    g2 = pd.read_sql_query(
        f"SELECT sec_code AS code6, substr(pub_time,1,10) AS pdate, substr(pub_time,12,5) AS phm "
        f"FROM guba_posts WHERE sec_code IN ({ph})", c2, params=c6s,
    )
    x2 = pd.read_sql_query(
        f"SELECT symbol AS code6, substr(created_time_str,1,10) AS pdate, substr(created_time_str,12,5) AS phm "
        f"FROM xueqiu_posts WHERE symbol IN ({ph})", c2, params=c6s,
    )
    c2.close()
    g2["code6"] = g2["code6"].astype(str).str[-6:].str.zfill(6)
    g2["eff_d"] = _to_eff_date(g2["pdate"], g2["phm"])
    m2_g = g2.groupby(["code6", "eff_d"]).size().to_dict()
    x2["code6"] = x2["code6"].astype(str).str[-6:].str.zfill(6)
    x2["eff_d"] = _to_eff_date(x2["pdate"], x2["phm"])
    m2_x = x2.groupby(["code6", "eff_d"]).size().to_dict()

    out = df_u.copy()
    for tag, mp in [("ac", m1_cnt), ("xg_guba", m2_g), ("xg_xq", m2_x)]:
        p1, avg20, act20, sr_raw, sr_cov = [], [], [], [], []
        for sd, c6 in zip(out["sig_date"], out["code6"]):
            pi = td_pos.get(sd, -1)
            if pi < 0:
                for L in (p1, avg20, act20, sr_raw, sr_cov): L.append(np.nan)
                continue
            v1 = mp.get((c6, sd), 0)
            w20 = [mp.get((c6, cal[k]), 0) for k in range(max(0, pi - 20), pi)]
            m20 = float(np.mean(w20)) if w20 else 0.0
            ad20 = sum(1 for x in w20 if x > 0)
            p1.append(v1); avg20.append(m20); act20.append(ad20)
            sr_raw.append(v1 / max(m20, 0.5))
            sr_cov.append(v1 / max(m20, 0.5) if (ad20 >= 3 and m20 > 0) else np.nan)
        out[f"{tag}_p1"] = p1; out[f"{tag}_avg20"] = avg20; out[f"{tag}_act20"] = act20
        out[f"{tag}_surge_raw"] = sr_raw; out[f"{tag}_surge_cov"] = sr_cov
    return out


def eval_signal_matrix(df: pd.DataFrame, sig_defs: list[tuple[str, pd.Series, pd.Series]], out_csv: Path) -> pd.DataFrame:
    """Evaluate signal split across all 10 strategies x 5Y / 2021-24 / 2025 / 2026 + paired same-day test."""
    strats = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_5ban",
              "s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11", "s_duli_20cm", "s_fangong"]
    rows = []
    for st in strats:
        g = df[df["strategy"] == st]
        if len(g) < 3:
            continue
        is_t0 = st in ("s_5ban", "s_duli_20cm")
        for s_nm, cond_s, valid_s in sig_defs:
            gv = g[valid_s.loc[g.index]].copy()
            cv = cond_s.loc[gv.index].astype(bool)
            for ep_nm, lo, hi in [("ALL", "2021-01-01", "2026-12-08"), ("2021-2024", "2021-01-01", "2024-12-31"),
                                  ("2025", "2025-01-01", "2025-12-31"), ("2026", "2026-01-01", "2026-12-08")]:
                if is_t0 and ep_nm in ("2021-2024", "2025"):
                    continue
                m_ep = (gv["buy_date"] >= lo) & (gv["buy_date"] <= hi)
                ge = gv[m_ep]; ce = cv[m_ep]
                if len(ge) < 3:
                    continue
                g1, g0 = ge[ce], ge[~ce]
                a1 = float(g1["ret_80"].mean() * 100) if len(g1) else np.nan
                a0 = float(g0["ret_80"].mean() * 100) if len(g0) else np.nan
                w1 = float((g1["ret_80"] > 0).mean() * 100) if len(g1) else np.nan
                w0 = float((g0["ret_80"] > 0).mean() * 100) if len(g0) else np.nan
                bl1 = float((g1["ret_80"] <= -0.07).mean() * 100) if len(g1) else np.nan
                bl0 = float((g0["ret_80"] <= -0.07).mean() * 100) if len(g0) else np.nan
                pn, pw, pdiffs = 0, 0, []
                if len(g1) >= 2 and len(g0) >= 2:
                    for _, gd in ge.assign(_c=ce.values).groupby("buy_date", sort=False):
                        mc = gd["_c"].values
                        if mc.any() and (~mc).any():
                            d = float(gd.loc[mc, "ret_80"].mean() - gd.loc[~mc, "ret_80"].mean()) * 100.0
                            pdiffs.append(d); pn += 1; pw += int(d > 0)
                rows.append({
                    "strategy": st, "sig": s_nm, "epoch": ep_nm, "n1": len(g1), "n0": len(g0),
                    "avg1": round(a1, 2) if np.isfinite(a1) else np.nan, "avg0": round(a0, 2) if np.isfinite(a0) else np.nan,
                    "spread_pp": round(a1 - a0, 2) if (np.isfinite(a1) and np.isfinite(a0)) else np.nan,
                    "wr1": round(w1, 1) if np.isfinite(w1) else np.nan, "wr0": round(w0, 1) if np.isfinite(w0) else np.nan,
                    "bl1_pct": round(bl1, 1) if np.isfinite(bl1) else np.nan, "bl0_pct": round(bl0, 1) if np.isfinite(bl0) else np.nan,
                    "pair_n": pn, "pair_wr": round(pw / pn * 100, 1) if pn else np.nan,
                    "pair_diff": round(float(np.mean(pdiffs)), 2) if pn else np.nan,
                })
    res = pd.DataFrame(rows)
    res.to_csv(out_csv, index=False)
    return res


def main() -> None:
    t0 = time.time()
    cal, _, _ = lib.load_cal_and_c300()
    att = pd.read_parquet(ATT_DIR / "unified_all11_attention_pit_full.parquet")
    df_u = att[att["is_pass"]].copy().reset_index(drop=True)
    df_u = attach_h6a_sector_height(df_u, cal)
    df_u = attach_h6b_community(df_u, cal)
    df_u.to_parquet(OUT_DIR / "_cache_h6_features.parquet", index=False)

    all_ok = pd.Series(True, index=df_u.index)
    h6a_defs = [
        ("sw2_r20_ge60", df_u["sw2_max_r20"].fillna(-9) >= 0.60, df_u["sw2_max_r20"].notna()),
        ("sw2_r20_ge100", df_u["sw2_max_r20"].fillna(-9) >= 1.00, df_u["sw2_max_r20"].notna()),
        ("sw2_stk_ge4", df_u["sw2_max_stk"].fillna(0) >= 4, df_u["sw2_max_stk"].notna()),
        ("sw2_stk_ge5", df_u["sw2_max_stk"].fillna(0) >= 5, df_u["sw2_max_stk"].notna()),
        ("sw2_peer_stk_ge4", df_u["sw2_peer_stk"].fillna(0) >= 4, df_u["sw2_peer_stk"].notna()),
        ("kpl_r20_ge60", df_u["kpl_max_r20"].fillna(-9) >= 0.60, df_u["kpl_max_r20"].notna()),
        ("kpl_r20_ge100", df_u["kpl_max_r20"].fillna(-9) >= 1.00, df_u["kpl_max_r20"].notna()),
        ("kpl_stk_ge4", df_u["kpl_max_stk"].fillna(0) >= 4, df_u["kpl_max_stk"].notna()),
        ("kpl_stk_ge5", df_u["kpl_max_stk"].fillna(0) >= 5, df_u["kpl_max_stk"].notna()),
        ("sec_r20_ge60", df_u["sec_max_r20"].fillna(-9) >= 0.60, df_u["sec_max_r20"].notna()),
        ("sec_r20_ge100", df_u["sec_max_r20"].fillna(-9) >= 1.00, df_u["sec_max_r20"].notna()),
        ("sec_stk_ge4", df_u["sec_max_stk"].fillna(0) >= 4, df_u["sec_max_stk"].notna()),
        ("sec_stk_ge5", df_u["sec_max_stk"].fillna(0) >= 5, df_u["sec_max_stk"].notna()),
    ]
    r_6a = eval_signal_matrix(df_u, h6a_defs, OUT_DIR / "h6a_mainline_height_stats.csv")

    h6b_defs = [
        ("ac_surge_raw_ge3", df_u["ac_surge_raw"].fillna(0) >= 3.0, all_ok),
        ("ac_surge_raw_ge5", df_u["ac_surge_raw"].fillna(0) >= 5.0, all_ok),
        ("ac_surge_raw_ge8", df_u["ac_surge_raw"].fillna(0) >= 8.0, all_ok),
        ("ac_any_p1", df_u["ac_p1"].fillna(0) >= 1, all_ok),
        ("xgg_surge_raw_ge3", df_u["xg_guba_surge_raw"].fillna(0) >= 3.0, all_ok),
        ("xgg_surge_raw_ge5", df_u["xg_guba_surge_raw"].fillna(0) >= 5.0, all_ok),
        ("xgg_surge_raw_ge8", df_u["xg_guba_surge_raw"].fillna(0) >= 8.0, all_ok),
        ("xgg_surge_cov_ge3", df_u["xg_guba_surge_cov"].fillna(0) >= 3.0, df_u["xg_guba_surge_cov"].notna()),
        ("xgg_surge_cov_ge5", df_u["xg_guba_surge_cov"].fillna(0) >= 5.0, df_u["xg_guba_surge_cov"].notna()),
        ("xgg_surge_cov_ge8", df_u["xg_guba_surge_cov"].fillna(0) >= 8.0, df_u["xg_guba_surge_cov"].notna()),
        ("xgx_surge_raw_ge3", df_u["xg_xq_surge_raw"].fillna(0) >= 3.0, all_ok),
        ("xgx_surge_raw_ge5", df_u["xg_xq_surge_raw"].fillna(0) >= 5.0, all_ok),
    ]
    r_6b = eval_signal_matrix(df_u, h6b_defs, OUT_DIR / "h6b_guba_surge_stats.csv")
    print(f"H6a ({len(r_6a)} rows) & H6b ({len(r_6b)} rows) completed in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
