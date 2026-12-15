#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_gate1_fullmarket.py — Gate 1 Unbiased Full-Market Scan: Seal/Zhaban Rates + Simple2 (80bps) D15."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
ABN_PQ = OUT_DIR / "sfc_abn_spaces_2021_2026.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
FEE_RT = 0.0080


def _load_csi300() -> tuple[dict[str, float], dict[str, str], dict[str, float]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}
    dts = sorted(px.keys())
    d2prev = {dts[i]: dts[i - 1] for i in range(1, len(dts))}
    ret = {dts[i]: (px[dts[i]] / px[dts[i - 1]] - 1.0) for i in range(1, len(dts)) if px[dts[i - 1]] > 0}
    return px, d2prev, ret


def _zt_dt_px_arr(pre_close: np.ndarray, is_20: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Decimal ROUND_HALF_UP for non-ST 10cm/20cm arrays (vectorized exact check via integer cents)."""
    # Exact round(x, 4) * 1.10 / 1.20 with ROUND_HALF_UP: use Decimal on unique or direct loop on board rows
    zt = np.empty(len(pre_close), dtype=np.float64)
    dt = np.empty(len(pre_close), dtype=np.float64)
    for idx in range(len(pre_close)):
        pc_v = float(pre_close[idx])
        if not np.isfinite(pc_v) or pc_v <= 0.0:
            zt[idx], dt[idx] = np.nan, np.nan
            continue
        pc = Decimal(str(round(pc_v, 4)))
        if is_20[idx]:
            zt[idx] = float((pc * Decimal("1.20")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            dt[idx] = float((pc * Decimal("0.80")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        else:
            zt[idx] = float((pc * Decimal("1.10")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            dt[idx] = float((pc * Decimal("0.90")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return zt, dt


def build_transitions() -> pd.DataFrame:
    t0 = time.time()
    _, d2prev, c3_ret = _load_csi300()
    cols = [
        "date", "code6", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
        "pre_close", "adj_close", "ret", "open_ret", "amt_yi", "is_zt", "is_yizi", "is_dt", "streak",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"]) & sfc["code6"].str[:2].isin(["60", "00", "30", "68"])].copy()
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    abn = pd.read_parquet(ABN_PQ, columns=["date", "code6", "sp10", "sp30"])
    abn = abn.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    assert len(sfc) == len(abn), f"Row mismatch sfc={len(sfc)} vs abn={len(abn)}"
    assert (sfc["date"].to_numpy() == abn["date"].to_numpy()).all()
    assert (sfc["code6"].to_numpy() == abn["code6"].to_numpy()).all()
    sfc["sp10"] = abn["sp10"].to_numpy(np.float64)
    sfc["sp30"] = abn["sp30"].to_numpy(np.float64)
    del abn
    gc.collect()
    print(f"[Gate1] Aligned SFC+ABN rows={len(sfc):,} in {time.time()-t0:.1f}s", flush=True)

    recs: list[dict[str, Any]] = []
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        n = len(dts)
        if n < 5:
            continue
        mkt_arr = g["mkt"].to_numpy()
        is_20_arr = mkt_arr == "20cm"
        is_st = g["is_st"].fillna(False).to_numpy(bool)
        ldays = g["listed_days"].fillna(0).to_numpy(int)
        op = g["open"].to_numpy(float)
        hi = g["high"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        pc = g["pre_close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        ret = g["ret"].fillna(0.0).to_numpy(float)
        op_r = g["open_ret"].fillna(0.0).to_numpy(float)
        amt = g["amt_yi"].fillna(0.0).to_numpy(float)
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        is_yz = g["is_yizi"].fillna(False).to_numpy(bool)
        is_dt = g["is_dt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)
        sp10 = g["sp10"].to_numpy(float)
        sp30 = g["sp30"].to_numpy(float)

        # Quick prefilter: only compute exact zt/dt px on candidate indices
        cand_zt = is_zt[:-1] & (stk[:-1] >= 1)
        cand_sy = np.zeros(n - 1, dtype=bool)
        cand_sy[1:] = (~is_zt[1:-1]) & ((ret[1:-1] < 0.0) | (cl[1:-1] < op[1:-1])) & is_zt[:-2] & (stk[:-2] >= 2)
        any_cand = cand_zt | cand_sy
        if not any_cand.any():
            continue

        zt_px_arr, dt_px_arr = _zt_dt_px_arr(pc, is_20_arr)
        for i in range(2, n - 1):
            is_20 = bool(is_20_arr[i])
            op_lim = 0.195 if is_20 else 0.095
            bd = dts[i]
            if bd < "2021-02-01" or bd > "2026-12-14":
                continue
            if is_st[i - 1] or is_st[i] or ldays[i - 1] <= 20:
                continue
            if op[i] <= 0.0 or cl[i] <= 0.0 or pc[i] <= 0.0 or amt[i] <= 0.0:
                continue
            if (is_yz[i] and is_zt[i]) or op_r[i] >= op_lim:
                continue

            grps: list[str] = []
            if is_zt[i - 1] and stk[i - 1] >= 1:
                k = int(stk[i - 1])
                if is_20:
                    grps.append("20cm_1进2" if k == 1 else "20cm_2板+")
                else:
                    if k == 1:
                        grps.append("10cm_1进2")
                        d0 = i - k - 1
                        if d0 > 0 and is_zt[d0 - 1]:
                            grps.append("10cm_1进2_反包")
                    elif k == 2:
                        grps.append("10cm_2进3")
                    elif k == 3:
                        grps.append("10cm_3进4")
                    elif k == 4:
                        grps.append("10cm_4进5")
                        grps.append("10cm_4板+合计")
                    else:
                        grps.append("10cm_5板+")
                        grps.append("10cm_4板+合计")
            elif (not is_20) and (not is_zt[i - 1]) and ((ret[i - 1] < 0.0) or (cl[i - 1] < op[i - 1])) and is_zt[i - 2] and (stk[i - 2] >= 2):
                grps.append("10cm_断板首阴_2b+")
                if stk[i - 2] >= 4:
                    grps.append("10cm_断板首阴_4b+")

            if not grps:
                continue

            sp10_t1 = float(sp10[i - 1])
            sp30_t1 = float(sp30[i - 1])
            ao = float(ac[i] * (op[i] / cl[i]))
            if ao <= 0.0 or not np.isfinite(ao):
                continue

            # Buy-day intraday touch & seal status
            lim_f = 0.20 if is_20 else 0.10
            zpx_i = zt_px_arr[i]
            seal_i = bool(is_zt[i])
            hit_zt_i = bool(seal_i or (np.isfinite(zpx_i) and hi[i] >= zpx_i - 0.011 and (hi[i] / pc[i] - 1.0) >= (lim_f - 0.006)))
            zb_i = bool(hit_zt_i and (not seal_i))

            # Simple2 exit with strict Rule 6 limit-down deferral
            ex_i = i + 1
            if seal_i:
                while ex_i < n - 1 and is_zt[ex_i]:
                    ex_i += 1
            deferred = False
            if ex_i < n - 1 and (is_dt[ex_i] or (is_yz[ex_i] and is_dt[ex_i]) or ac[ex_i] <= 0.0 or op[ex_i] <= 0.0 or cl[ex_i] <= 0.0):
                deferred = True
                ex_i += 1
                while ex_i < n - 1 and ((is_yz[ex_i] and is_dt[ex_i]) or (np.isfinite(dt_px_arr[ex_i]) and op[ex_i] <= dt_px_arr[ex_i] + 1e-4) or ac[ex_i] <= 0.0 or op[ex_i] <= 0.0 or cl[ex_i] <= 0.0):
                    ex_i += 1
            if deferred and op[ex_i] > 0.0 and cl[ex_i] > 0.0:
                ax = float(ac[ex_i] * (op[ex_i] / cl[ex_i]))
            else:
                ax = float(ac[ex_i])
            nr = (ax / ao) * (1.0 - FEE_RT) - 1.0
            if not np.isfinite(nr):
                continue

            t1_dt = dts[i - 1]
            t1_c3 = float(c3_ret.get(t1_dt, 0.0))
            d0_c3 = float(c3_ret.get(d2prev.get(t1_dt, ""), 0.0))
            for grp_nm in grps:
                recs.append({
                    "buy_date": bd,
                    "sig_date": t1_dt,
                    "exit_date": dts[ex_i],
                    "code6": c6,
                    "grp": grp_nm,
                    "is_20": is_20,
                    "sp10_t1": sp10_t1,
                    "sp30_t1": sp30_t1,
                    "t1_amt_yi": float(amt[i - 1]),
                    "open_ret": float(op_r[i]),
                    "seal_i": seal_i,
                    "hit_zt_i": hit_zt_i,
                    "zb_i": zb_i,
                    "net_ret": float(nr),
                    "t1_c3_ret": t1_c3,
                    "d0_c3_ret": d0_c3,
                })

    del sfc
    gc.collect()
    fm = pd.DataFrame(recs)
    print(f"[Gate1] Built {len(fm):,} transition rows in {time.time()-t0:.1f}s", flush=True)
    return fm


def _d15_metrics(sub: pd.DataFrame, c300_px: dict[str, float], d2prev: dict[str, str], label: str) -> dict[str, Any]:
    if sub.empty:
        return {"label": label, "n_raw": 0, "days": 0, "n_slot": 0}
    r_raw = sub["net_ret"].to_numpy(float) * 100.0
    g_day = sub.groupby("buy_date")["net_ret"].mean() * 100.0
    top1 = sub.sort_values(["buy_date", "t1_amt_yi", "code6"], ascending=[True, False, True], kind="mergesort").drop_duplicates("buy_date", keep="first")
    taken, cur_ed = [], ""
    for r in top1.itertuples(index=False):
        if not cur_ed or r.buy_date > cur_ed:
            taken.append(r)
            cur_ed = str(r.exit_date)[:10]
    tdf = pd.DataFrame(taken)
    rs = tdf["net_ret"].to_numpy(float) * 100.0
    nav = float(np.prod(1.0 + rs / 100.0))
    lo_d, hi_d = str(tdf["buy_date"].min()), str(tdf["exit_date"].max())
    dts = sorted(d for d in c300_px if lo_d <= d <= hi_d)
    p0 = d2prev.get(dts[0], dts[0]) if dts else ""
    c3 = (c300_px[dts[-1]] / c300_px[p0]) if (len(dts) >= 2 and p0 in c300_px and c300_px[p0] > 0) else 1.0
    w, l = r_raw[r_raw > 0], r_raw[r_raw <= 0]
    plr_raw = float(w.mean() / abs(l.mean())) if len(w) and len(l) else (99.0 if len(w) else 0.0)
    eq = np.cumprod(1.0 + rs / 100.0)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(np.min(eq / pk - 1.0) * 100.0) if len(eq) else 0.0

    # Strip HS300 <= -1.5% (both T-1 sig_date & D0) and top-5 busiest days
    sub_ind_t1 = sub[sub["t1_c3_ret"] > -0.015]
    ind_t1_dew = float(sub_ind_t1.groupby("buy_date")["net_ret"].mean().mean() * 100.0) if not sub_ind_t1.empty else np.nan
    sub_ind_d0 = sub[sub["d0_c3_ret"] > -0.015]
    ind_d0_dew = float(sub_ind_d0.groupby("buy_date")["net_ret"].mean().mean() * 100.0) if not sub_ind_d0.empty else np.nan
    top5_dts = set(sub["buy_date"].value_counts().head(5).index)
    sub_x5 = sub[~sub["buy_date"].isin(top5_dts)]
    x5_dew = float(sub_x5.groupby("buy_date")["net_ret"].mean().mean() * 100.0) if not sub_x5.empty else np.nan

    return {
        "label": label, "n_raw": int(len(sub)), "days": int(len(g_day)),
        "raw_wr%": round(float((r_raw > 0).mean() * 100.0), 1),
        "dew_avg%": round(float(g_day.mean()), 2),
        "dew_wr%": round(float((g_day > 0).mean() * 100.0), 1),
        "raw_plr": round(plr_raw, 2),
        "bl7%": round(float((r_raw <= -7.0).mean() * 100.0), 1),
        "indep_t1_dew%": round(ind_t1_dew, 2) if np.isfinite(ind_t1_dew) else np.nan,
        "indep_d0_dew%": round(ind_d0_dew, 2) if np.isfinite(ind_d0_dew) else np.nan,
        "ex_top5_dew%": round(x5_dew, 2) if np.isfinite(x5_dew) else np.nan,
        "n_slot": int(len(tdf)), "slot_wr%": round(float((rs > 0).mean() * 100.0), 1),
        "nav80x": round(nav, 2), "mdd80%": round(mdd, 2),
        "c300x": round(c3, 3), "ex300x": round(nav / max(c3, 1e-6), 2),
    }


def main() -> None:
    fm_all = build_transitions()
    c300_px, d2prev, _ = _load_csi300()

    # Funnel count before/after A3/A4
    funnel = fm_all.groupby("grp").agg(
        total=("sp10_t1", "count"),
        a3_veto=("sp10_t1", lambda s: int((s <= 0.0).sum())),
        a4_veto=("sp30_t1", lambda s: int((s <= 18.0).sum())),
    ).reset_index()

    # Clean universe strictly passing active A3 (sp10 > 0) & A4 (sp30 > 18)
    fm = fm_all[(fm_all["sp10_t1"] > 0.0) & (fm_all["sp30_t1"] > 18.0)].copy()
    funnel_clean = fm.groupby("grp").size().rename("clean_a3a4_n").reset_index()
    funnel = funnel.merge(funnel_clean, on="grp", how="left")
    funnel.to_csv(OUT_DIR / "gate1_a3a4_funnel.csv", index=False)
    del fm_all
    gc.collect()

    buckets = [
        ("ALL_CLEAN(A3>0&A4>18)", lambda s: pd.Series(True, index=s.index)),
        ("B1_(0,6%]", lambda s: s["sp10_t1"] <= 6.0),
        ("B2_(6,10%]", lambda s: (s["sp10_t1"] > 6.0) & (s["sp10_t1"] <= 10.0)),
        ("B3_(10,15%]", lambda s: (s["sp10_t1"] > 10.0) & (s["sp10_t1"] <= 15.0)),
        ("B4_(15,20%]", lambda s: (s["sp10_t1"] > 15.0) & (s["sp10_t1"] <= 20.0)),
        ("B5_>20%", lambda s: s["sp10_t1"] > 20.0),
        ("ONEBOARD_10cm_(0,10%]", lambda s: s["sp10_t1"] <= 10.0),
        ("SAFE_10cm_(>10%)", lambda s: s["sp10_t1"] > 10.0),
        ("ONEBOARD_20cm_(0,20%]", lambda s: s["sp10_t1"] <= 20.0),
        ("B5b_(20,30%]", lambda s: (s["sp10_t1"] > 20.0) & (s["sp10_t1"] <= 30.0)),
        ("B6_>30%", lambda s: s["sp10_t1"] > 30.0),
    ]
    epochs = [
        ("2021-2024", "2021-02-01", "2024-12-31"),
        ("2025", "2025-01-01", "2025-12-31"),
        ("2026_OOS", "2026-01-01", "2026-12-14"),
        ("2026_H2", "2026-07-01", "2026-12-14"),
        ("2025-2026", "2025-01-01", "2026-12-14"),
        ("5Y_ALL", "2021-02-01", "2026-12-14"),
    ]
    grps_order = [
        "10cm_1进2", "10cm_1进2_反包", "10cm_2进3", "10cm_3进4", "10cm_4进5",
        "10cm_5板+", "10cm_4板+合计", "10cm_断板首阴_2b+", "10cm_断板首阴_4b+",
        "20cm_1进2", "20cm_2板+",
    ]

    seal_rows, d15_rows = [], []
    for grp_nm in grps_order:
        gdf = fm[fm["grp"] == grp_nm]
        if gdf.empty:
            continue
        for ep_nm, lo, hi in epochs:
            edf = gdf[(gdf["buy_date"] >= lo) & (gdf["buy_date"] <= hi)]
            base_m = _d15_metrics(edf, c300_px, d2prev, f"{grp_nm}|{ep_nm}|BASE")
            base_dew = float(base_m.get("dew_avg%", np.nan))
            base_ind_t1 = float(base_m.get("indep_t1_dew%", np.nan))
            base_x5 = float(base_m.get("ex_top5_dew%", np.nan))
            for b_nm, b_fn in buckets:
                sub = edf[b_fn(edf)]
                n_s = int(len(sub))
                seal_n = int(sub["seal_i"].sum()) if n_s else 0
                hit_n = int(sub["hit_zt_i"].sum()) if n_s else 0
                zb_n = int(sub["zb_i"].sum()) if n_s else 0
                seal_rows.append({
                    "grp": grp_nm, "epoch": ep_nm, "bucket": b_nm,
                    "n": n_s, "hit_zt_n": hit_n, "seal_n": seal_n, "zb_n": zb_n,
                    "touch_rate%": round(hit_n / n_s * 100.0, 2) if n_s else np.nan,
                    "seal_rate%": round(seal_n / n_s * 100.0, 2) if n_s else np.nan,
                    "zb_of_all%": round(zb_n / n_s * 100.0, 2) if n_s else np.nan,
                    "zb_of_touch%": round(zb_n / hit_n * 100.0, 2) if hit_n else np.nan,
                    "avg_ret80%": round(float(sub["net_ret"].mean() * 100.0), 2) if n_s else np.nan,
                    "wr80%": round(float((sub["net_ret"] > 0).mean() * 100.0), 1) if n_s else np.nan,
                    "bl7%": round(float((sub["net_ret"] <= -0.07).mean() * 100.0), 1) if n_s else np.nan,
                })
                st = _d15_metrics(sub, c300_px, d2prev, f"{grp_nm}|{ep_nm}|{b_nm}")
                dew = float(st.get("dew_avg%", np.nan))
                ind_t1 = float(st.get("indep_t1_dew%", np.nan))
                x5 = float(st.get("ex_top5_dew%", np.nan))
                st.update({
                    "grp": grp_nm, "epoch": ep_nm, "bucket": b_nm,
                    "dew_spread_pp": round(dew - base_dew, 2) if (np.isfinite(dew) and np.isfinite(base_dew)) else np.nan,
                    "indep_t1_sp_pp": round(ind_t1 - base_ind_t1, 2) if (np.isfinite(ind_t1) and np.isfinite(base_ind_t1)) else np.nan,
                    "ex_top5_sp_pp": round(x5 - base_x5, 2) if (np.isfinite(x5) and np.isfinite(base_x5)) else np.nan,
                })
                d15_rows.append(st)

    seal_df = pd.DataFrame(seal_rows)
    d15_df = pd.DataFrame(d15_rows)
    seal_df.to_csv(OUT_DIR / "gate1_seal_zhaban_rates.csv", index=False)
    d15_df.to_csv(OUT_DIR / "gate1_simple2_d15.csv", index=False)
    print("[Gate1 DONE] Saved gate1_seal_zhaban_rates.csv & gate1_simple2_d15.csv", flush=True)


if __name__ == "__main__":
    main()
