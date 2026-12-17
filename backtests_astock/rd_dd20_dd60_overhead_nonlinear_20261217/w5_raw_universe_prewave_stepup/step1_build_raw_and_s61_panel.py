#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_raw_and_s61_panel.py — Build 5Y raw limit-up panel (5 groups) & enrich S6.1 with step-up features."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
from _w5_features import (  # noqa: E402
    AD_PQ, ADD_PQ, S61_PQ, SFC_PQ, W5_DIR,
    compute_abn_for_stock, extract_ws_features, load_index_and_hs300, zt_px_half_up,
)


def load_all_stocks_2020_2026() -> tuple[dict[str, dict[str, Any]], list[str]]:
    t0 = time.time()
    sfc_cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "amt_yi", "is_zt", "is_yizi", "is_dt", "streak",
    ]
    sfc = pq.read_table(
        SFC_PQ, columns=sfc_cols, filters=[("mkt", "in", ["SH10", "SZ10", "20cm"])]
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last")

    # Find codes that ever hit non-ST ZT (for raw panel) or appear in S6.1
    s61 = pd.read_parquet(S61_PQ, columns=["code6", "legs_codes"])
    s61_codes: set[str] = set()
    for r in s61.itertuples(index=False):
        if r.legs_codes:
            s61_codes.update(str(x).zfill(6) for x in str(r.legs_codes).split("|"))
        else:
            s61_codes.add(str(r.code6).zfill(6))

    zt_mask = (~sfc["is_st"].fillna(True)) & (sfc["is_zt"].fillna(False)) & (sfc["streak"].fillna(0) >= 1)
    target_codes = sorted(set(sfc.loc[zt_mask, "code6"].unique()) | s61_codes)
    sfc = sfc[sfc["code6"].isin(target_codes)].copy()
    cal_sfc = sorted(sfc["date"].unique().tolist())

    tickers = [f"{c}.SH" if c.startswith(("6", "9")) else f"{c}.SZ" for c in target_codes]
    ad_cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor", "amount"]
    min_dt = pd.Timestamp("2020-06-01")
    max_dt = pd.Timestamp("2021-01-05")
    ad1 = pq.read_table(AD_PQ, columns=ad_cols, filters=[("ticker", "in", tickers), ("date", ">=", min_dt), ("date", "<=", max_dt)]).to_pandas()
    ad2 = pq.read_table(ADD_PQ, columns=ad_cols, filters=[("ticker", "in", tickers), ("date", ">=", min_dt), ("date", "<=", max_dt)]).to_pandas()
    ad = pd.concat([ad1, ad2], ignore_index=True)
    if not ad.empty:
        ad["date"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
        ad["code6"] = ad["ticker"].astype(str).str[:6].str.zfill(6)
        ad = ad.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last")

    sfc_by = {c: g.reset_index(drop=True) for c, g in sfc.groupby("code6", sort=False)}
    ad_by = {c: g.reset_index(drop=True) for c, g in ad.groupby("code6", sort=False)} if not ad.empty else {}
    print(f"Loaded raw SFC ({len(sfc)} rows, {len(target_codes)} codes) in {time.time()-t0:.1f}s")
    return _stitch_series(target_codes, sfc_by, ad_by), cal_sfc


def _stitch_series(
    target_codes: list[str], sfc_by: dict[str, pd.DataFrame], ad_by: dict[str, pd.DataFrame]
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for c6 in target_codes:
        g_s = sfc_by.get(c6)
        if g_s is None or g_s.empty:
            continue
        first_dt = str(g_s["date"].iloc[0])
        g_a = ad_by.get(c6)
        scale = 1.0
        pre = pd.DataFrame()
        if g_a is not None and not g_a.empty:
            ov = g_a[g_a["date"] == first_dt]
            if not ov.empty:
                ac_a, ac_s0 = float(ov["adj_close"].iloc[0]), float(g_s["adj_close"].iloc[0])
                if ac_a > 0 and ac_s0 > 0:
                    scale = ac_s0 / ac_a
            pre = g_a[g_a["date"] < first_dt].sort_values("date").reset_index(drop=True)

        if not pre.empty:
            ac_p = pre["adj_close"].to_numpy(float) * scale
            qf_p = pre["qfq_factor"].to_numpy(float)
            qf_p = np.where((qf_p > 0) & np.isfinite(qf_p), qf_p / scale, np.nan)
            ao_p = np.where(qf_p > 0, pre["open"].to_numpy(float) / qf_p, ac_p)
            ah_p = np.where(qf_p > 0, pre["high"].to_numpy(float) / qf_p, ac_p)
            al_p = np.where(qf_p > 0, pre["low"].to_numpy(float) / qf_p, ac_p)
            amt_p = pre["amount"].fillna(0.0).to_numpy(float) / 1e8
            ret_p = np.zeros(len(pre), dtype=np.float64)
            for k in range(1, len(pre)):
                if ac_p[k - 1] > 0 and ac_p[k] > 0:
                    ret_p[k] = ac_p[k] / ac_p[k - 1] - 1.0
            zt_thr = 0.195 if c6.startswith(("30", "68")) else 0.095
            iz_p = ret_p >= zt_thr
            stk_p = np.zeros(len(pre), dtype=np.int32)
            cur = 0
            for k in range(len(pre)):
                cur = cur + 1 if iz_p[k] else 0
                stk_p[k] = cur
            dts_p = pre["date"].tolist()
            n_p = len(pre)
            ld_p = np.full(n_p, 100.0, dtype=np.float64)
            yz_p = np.zeros(n_p, dtype=bool)
            dt_p = np.zeros(n_p, dtype=bool)
            st_p = np.zeros(n_p, dtype=bool)
            op_p = pre["open"].to_numpy(float)
            hi_p = pre["high"].to_numpy(float)
            pc_p = np.concatenate([[np.nan], pre["close"].to_numpy(float)[:-1]])
            mkt_p = np.array(["20cm" if c6.startswith(("30", "68")) else ("SH10" if c6.startswith("6") else "SZ10")] * n_p)
            nm_p = np.array([""] * n_p)
        else:
            dts_p = []
            ac_p = ao_p = ah_p = al_p = amt_p = ld_p = op_p = hi_p = pc_p = np.array([], dtype=np.float64)
            iz_p = yz_p = dt_p = st_p = np.array([], dtype=bool)
            stk_p = np.array([], dtype=np.int32)
            mkt_p = nm_p = np.array([], dtype=object)

        qf_s = g_s["qfq_factor"].to_numpy(float)
        cl_s = g_s["close"].to_numpy(float)
        ac_s = g_s["adj_close"].to_numpy(float)
        ac_s = np.where((ac_s > 0) & np.isfinite(ac_s), ac_s, np.where(qf_s > 0, cl_s / qf_s, np.nan))
        ao_s = np.where(qf_s > 0, g_s["open"].to_numpy(float) / qf_s, ac_s)
        ah_s = np.where(qf_s > 0, g_s["high"].to_numpy(float) / qf_s, ac_s)
        al_s = np.where(qf_s > 0, g_s["low"].to_numpy(float) / qf_s, ac_s)
        iz_s = g_s["is_zt"].fillna(False).to_numpy(bool)
        stk_s = g_s["streak"].fillna(0).to_numpy(np.int32)
        if len(stk_p) > 0 and len(stk_s) > 0 and iz_s[0] and stk_p[-1] > 0:
            bk = int(stk_p[-1])
            for j in range(len(stk_s)):
                if iz_s[j]:
                    stk_s[j] = bk + j + 1
                else:
                    break

        dts = dts_p + g_s["date"].tolist()
        out[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "ac": np.concatenate([ac_p, ac_s]), "ao": np.concatenate([ao_p, ao_s]),
            "ah": np.concatenate([ah_p, ah_s]), "al": np.concatenate([al_p, al_s]),
            "amt_yi": np.concatenate([amt_p, g_s["amt_yi"].fillna(0.0).to_numpy(float)]),
            "is_zt": np.concatenate([iz_p, iz_s]),
            "is_yizi": np.concatenate([yz_p, g_s["is_yizi"].fillna(False).to_numpy(bool)]),
            "is_dt": np.concatenate([dt_p, g_s["is_dt"].fillna(False).to_numpy(bool)]),
            "is_st": np.concatenate([st_p, g_s["is_st"].fillna(False).to_numpy(bool)]),
            "streak": np.concatenate([stk_p, stk_s]),
            "ld": np.concatenate([ld_p, g_s["listed_days"].fillna(100.0).to_numpy(float)]),
            "open": np.concatenate([op_p, g_s["open"].to_numpy(float)]),
            "high": np.concatenate([hi_p, g_s["high"].to_numpy(float)]),
            "pre_close": np.concatenate([pc_p, g_s["pre_close"].to_numpy(float)]),
            "mkt": np.concatenate([mkt_p, g_s["mkt"].astype(str).to_numpy()]),
            "name": np.concatenate([nm_p, g_s["name"].fillna("").astype(str).to_numpy()]),
            "n_pre": len(dts_p),
        }
    return out


def build_raw_and_s61(stk_map: dict[str, dict[str, Any]], cal_sfc: list[str]) -> None:
    t0 = time.time()
    cal_idx, idx_d2i, imaps, hs300 = load_index_and_hs300()
    next_cal = {cal_sfc[i]: cal_sfc[i + 1] for i in range(len(cal_sfc) - 1)}
    max_sig_dt = "2026-12-14"  # ensures T+1 (12-15) & T+2 (12-16) exist

    rows: list[dict[str, Any]] = []
    funnel: dict[tuple[str, str], int] = {}

    def _inc(grp: str, key: str) -> None:
        funnel[(grp, key)] = funnel.get((grp, key), 0) + 1

    for c6, stk in stk_map.items():
        dts = stk["dates"]
        n = len(dts)
        n_pre = stk["n_pre"]
        ac, ao, ah, al = stk["ac"], stk["ao"], stk["ah"], stk["al"]
        amt, iz, yz, dt_f, st_f = stk["amt_yi"], stk["is_zt"], stk["is_yizi"], stk["is_dt"], stk["is_st"]
        sk, ld, mkt, nm = stk["streak"], stk["ld"], stk["mkt"], stk["name"]
        op, hi, pc = stk["open"], stk["high"], stk["pre_close"]

        # Quick check if this stock has any qualifying signal in 2021..max_sig_dt
        cand_indices = []
        for i in range(n_pre, n):
            sd = dts[i]
            if sd > max_sig_dt or st_f[i] or not iz[i] or ld[i] <= 5.0:
                continue
            mk = str(mkt[i])
            s_val = int(sk[i])
            if mk in ("SH10", "SZ10") and s_val in (1, 2, 3, 4):
                cand_indices.append((i, f"raw_{s_val}to{s_val+1}"))
            elif mk == "20cm" and s_val == 1:
                cand_indices.append((i, "raw_20cm_1b"))

        if not cand_indices:
            continue

        p2 = c6[:2] if c6[:2] in imaps else ("60" if c6.startswith("6") else "00")
        sp10_arr, sp30_arr = compute_abn_for_stock(dts, ac, ld, idx_d2i, imaps[p2])

        for i_sig, grp in cand_indices:
            sd = dts[i_sig]
            _inc(grp, "total_sig")
            t1_exp = next_cal.get(sd)
            if not t1_exp or i_sig + 1 >= n or dts[i_sig + 1] != t1_exp or st_f[i_sig + 1]:
                _inc(grp, "halted_or_st_t1")
                continue
            t1 = i_sig + 1
            if yz[t1]:
                _inc(grp, "yizi_t1")
                continue
            zt_t1 = zt_px_half_up(float(pc[t1]), str(mkt[t1]))
            if np.isfinite(zt_t1) and op[t1] >= zt_t1 - 1e-4:
                _inc(grp, "tshape_open_t1")
                continue
            if not (ao[t1] > 0 and ac[t1] > 0):
                _inc(grp, "bad_px_t1")
                continue

            s_val = int(sk[i_sig])
            ws = i_sig - s_val
            if ws < 0:
                _inc(grp, "no_ws_history")
                continue
            _inc(grp, "buyable")

            # Exit T+1 close & Exit duanban/T+2 close
            if not iz[t1]:
                ex = min(n - 1, t1 + 1)
                while ex + 1 < n and dt_f[ex] and (ex - t1) < 10:
                    ex += 1
            else:
                k = min(n - 1, t1 + 1)
                while k < n - 1 and (iz[k] or dt_f[k]) and (k - t1) < 15:
                    k += 1
                ex = k

            g_t1c = float(ac[t1] / ao[t1] - 1.0)
            g_db = float(ac[ex] / ao[t1] - 1.0)
            t1_touch_zt = bool(np.isfinite(zt_t1) and hi[t1] >= zt_t1 - 1e-4)
            hs_s, hs_1, hs_e = hs300.get(sd), hs300.get(dts[t1]), hs300.get(dts[ex])
            hr_t1c = float(hs_1 / hs_s - 1.0) if (hs_s and hs_1) else 0.0
            hr_db = float(hs_e / hs_s - 1.0) if (hs_s and hs_e) else 0.0

            feats = extract_ws_features(ac, ao, ah, al, amt, iz, ws)
            sp10_v, sp30_v = float(sp10_arr[i_sig]), float(sp30_arr[i_sig])
            rows.append({
                "strategy_id": grp, "code6": c6, "name": str(nm[i_sig]), "mkt": str(mkt[i_sig]),
                "sig_date": sd, "buy_date": dts[t1], "exit_date": dts[ex], "ws_date": dts[ws],
                "hold_days": int(ex - t1 + 1), "sig_streak": s_val, "listed_days": float(ld[i_sig]),
                "t1_is_zt": bool(iz[t1]), "t1_touch_zt": t1_touch_zt,
                "t1_zhaban": bool(t1_touch_zt and not iz[t1]), "t1_is_dt": bool(dt_f[t1]),
                "gross_t1c": g_t1c,
                "t1c_080": (1.0 + g_t1c) * 0.992 - 1.0, "t1c_120": (1.0 + g_t1c) * 0.988 - 1.0,
                "ex300_t1c_120": ((1.0 + g_t1c) * 0.988 - 1.0) - hr_t1c,
                "gross_db": g_db,
                "db_080": (1.0 + g_db) * 0.992 - 1.0, "db_120": (1.0 + g_db) * 0.988 - 1.0,
                "ex300_db_120": ((1.0 + g_db) * 0.988 - 1.0) - hr_db,
                "sp10_sig": sp10_v, "sp30_sig": sp30_v, "min_abn_space_sig": min(sp10_v, sp30_v),
                **feats,
            })

    raw_df = pd.DataFrame(rows)
    raw_df.to_parquet(W5_DIR / "raw_universe_5groups.parquet", index=False)
    f_rows = [{"strategy_id": k[0], "stage": k[1], "count": v} for k, v in sorted(funnel.items())]
    pd.DataFrame(f_rows).to_csv(W5_DIR / "raw_funnel_audit.csv", index=False)
    print(f"Saved raw_universe_5groups.parquet ({len(raw_df)} rows) in {time.time()-t0:.1f}s")
    _enrich_s61(stk_map)


def _enrich_s61(stk_map: dict[str, dict[str, Any]]) -> None:
    _, _, _, hs300 = load_index_and_hs300()
    s61 = pd.read_parquet(S61_PQ)
    extra_rows: list[dict[str, Any]] = []
    for r in s61.itertuples(index=False):
        ws_dt = str(r.ws_date)[:10]
        sd_dt = str(r.sig_date)[:10]
        ex_dt = str(r.exit_date)[:10]
        hs_s, hs_e = hs300.get(sd_dt), hs300.get(ex_dt)
        hr = float(hs_e / hs_s - 1.0) if (hs_s and hs_e) else 0.0
        c6 = str(r.legs_codes).split("|")[0].zfill(6) if r.legs_codes else str(r.code6).zfill(6)
        stk = stk_map.get(c6)
        if stk is None or ws_dt not in stk["d2i"]:
            extra_rows.append({
                "prior_10d_zt_cnt": 0, "prior_10d_has_zt": False, "days_since_last_zt_10d": 999,
                "post_zt_cum_ret": np.nan, "post_first_zt_cum_ret": np.nan, "post_zt_min_dd": np.nan,
                "ex300_120": float(r.net_ret_120) - hr,
            })
            continue
        ws = stk["d2i"][ws_dt]
        f = extract_ws_features(stk["ac"], stk["ao"], stk["ah"], stk["al"], stk["amt_yi"], stk["is_zt"], ws)
        extra_rows.append({
            "prior_10d_zt_cnt": f["prior_10d_zt_cnt"],
            "prior_10d_has_zt": f["prior_10d_has_zt"],
            "days_since_last_zt_10d": f["days_since_last_zt_10d"],
            "post_zt_cum_ret": f["post_zt_cum_ret"],
            "post_first_zt_cum_ret": f["post_first_zt_cum_ret"],
            "post_zt_min_dd": f["post_zt_min_dd"],
            "ex300_120": float(r.net_ret_120) - hr,
        })
    edf = pd.DataFrame(extra_rows)
    out = pd.concat([s61.reset_index(drop=True), edf], axis=1)
    out.to_parquet(W5_DIR / "s61_enriched_with_stepup.parquet", index=False)
    print(f"Saved s61_enriched_with_stepup.parquet ({len(out)} rows)")


if __name__ == "__main__":
    W5_DIR.mkdir(parents=True, exist_ok=True)
    s_map, cal = load_all_stocks_2020_2026()
    build_raw_and_s61(s_map, cal)
