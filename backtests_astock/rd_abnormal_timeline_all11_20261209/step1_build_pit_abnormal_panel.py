#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 1: Build strict PIT abnormal & regulatory panel (2021-2026), enrich all-11 strategies & mother pools."""
from __future__ import annotations
import json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
import _abn_engine as eng  # noqa: E402

SFC_PQ = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
U11_PQ = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s42_capital_attention_all11_20261209/unified_all11_attention_pit_full.parquet"
KPL_SEV = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/kpl/severe_his.json"


def _sim_exit_ret(buy_idx: int, target_k: int, n: int, op: np.ndarray, cl: np.ndarray,
                  af: np.ndarray, is_dt: np.ndarray, yzd: np.ndarray, dts: list[str]) -> tuple[float, str] | tuple[None, None]:
    if buy_idx >= n or target_k >= n or op[buy_idx] <= 0 or af[buy_idx] <= 0:
        return None, None
    b_ac = op[buy_idx] * af[buy_idx]
    k = target_k
    while k < n - 1 and yzd[k]:
        k += 1
    if yzd[k]:
        return None, None
    if k > target_k:
        ex_px = op[k]
    elif is_dt[k] and k + 1 < n:
        k2 = k + 1
        while k2 < n - 1 and yzd[k2]:
            k2 += 1
        if yzd[k2]:
            return None, None
        ex_px = op[k2]
        k = k2
    else:
        ex_px = cl[k]
    if ex_px <= 0 or af[k] <= 0:
        return None, None
    return float((ex_px * af[k]) / b_ac - 1.0 - 0.008), dts[k]


def load_kpl_sev_map() -> dict[str, list[str]]:
    with open(KPL_SEV, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    mp = defaultdict(set)
    for r in rows:
        if r[8] == "触发严重异动" and r[0][:2] in ("60", "00", "30", "68"):
            mp[r[0]].add(r[18])
    return {k: sorted(v) for k, v in mp.items()}


def main() -> None:
    t0 = time.time()
    cols = [
        "date", "code6", "name", "board_type", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "ret", "open_ret",
        "amt_yi", "float_mv_yi", "is_zt", "is_yizi", "is_dt", "streak",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc = sfc[sfc["board_type"].isin(["SH10", "SZ10", "20cm"]) & sfc["code6"].str[:2].isin(["60", "00", "30", "68"])].copy()
    all_dts = sorted(sfc["date"].unique())
    d2pos = {d: i for i, d in enumerate(all_dts)}
    bms = eng.load_benchmarks(sfc, all_dts)
    hs300 = bms["hs300"]
    bm_arrs = {k: [bms[k].get(d, 0.0) for d in all_dts] for k in ("60", "00", "30", "68")}
    kpl_map = load_kpl_sev_map()

    u11 = pd.read_parquet(U11_PQ)
    u11_keys = set(zip(u11["sig_date"].astype(str), u11["code6"].astype(str).str.zfill(6)))

    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    n_tot = len(sfc)
    c_arr = sfc["code6"].to_numpy()
    starts = np.flatnonzero(np.r_[True, c_arr[1:] != c_arr[:-1]])
    ends = np.r_[starts[1:], n_tot]

    d_all = sfc["date"].to_numpy()
    mi_all = sfc["date"].map(d2pos).to_numpy(np.int32)
    nm_all = sfc["name"].to_numpy()
    bt_all = sfc["board_type"].to_numpy()
    st_all = sfc["is_st"].fillna(False).to_numpy(bool)
    ld_all = sfc["listed_days"].fillna(0).to_numpy(np.float32)
    op_all = sfc["open"].to_numpy(np.float64)
    hi_all = sfc["high"].to_numpy(np.float64)
    lo_all = sfc["low"].to_numpy(np.float64)
    cl_all = sfc["close"].to_numpy(np.float64)
    ac_all = sfc["adj_close"].to_numpy(np.float64)
    af_all = np.where(cl_all > 0, ac_all / cl_all, 0.0)
    ret_all = sfc["ret"].fillna(0.0).to_numpy(np.float64)
    oret_all = sfc["open_ret"].fillna(0.0).to_numpy(np.float64)
    amt_all = sfc["amt_yi"].fillna(0.0).to_numpy(np.float32)
    zt_all = sfc["is_zt"].fillna(False).to_numpy(bool)
    yz_all = sfc["is_yizi"].fillna(False).to_numpy(bool)
    dt_all = sfc["is_dt"].fillna(False).to_numpy(bool)
    stk_all = sfc["streak"].fillna(0).to_numpy(np.int16)
    rr_all = sfc["reg_risk_10d"].fillna(0).to_numpy(np.int16)
    rl_all = sfc["reg_letter_10d"].fillna(0).to_numpy(np.int16)
    hl_all = sfc["halt_10d"].fillna(0).to_numpy(np.int16)
    zd_all = sfc["zdjk_active"].fillna(False).to_numpy(bool)

    print(f"[Step1] Loaded {n_tot:,} rows, {len(starts)} stocks in {time.time()-t0:.1f}s", flush=True)
    u11_records = {}
    pool_rows = []
    t_loop = time.time()

    for idx_s, (st_i, en_i) in enumerate(zip(starts, ends)):
        c6 = str(c_arr[st_i])
        pref = c6[:2]
        imap_arr = bm_arrs[pref]
        th_ord = 30.0 if pref in ("30", "68") else 20.0
        lim_up = 0.195 if pref in ("30", "68") else 0.095
        is_20 = pref in ("30", "68")

        sl = slice(st_i, en_i)
        n_s = en_i - st_i
        dts = d_all[sl].tolist()
        ac = ac_all[sl].tolist()
        ld = ld_all[sl].tolist()
        mi = mi_all[sl].tolist()

        op, hi, lo, cl, af = op_all[sl], hi_all[sl], lo_all[sl], cl_all[sl], af_all[sl]
        is_dt, yz, zt, stk = dt_all[sl], yz_all[sl], zt_all[sl], stk_all[sl]
        yzd = is_dt & (op <= lo + 0.005) & (hi <= lo + 0.005)
        st_m, oret_s = st_all[sl], oret_all[sl]

        # Pre-compute which days need full space/history evaluation
        need_mask = [False] * n_s
        p10_flag = [False] * n_s
        p20z_flag = [False] * n_s
        p20h_flag = [False] * n_s
        u11_flag = [False] * n_s
        any_need = False
        for i in range(n_s):
            dt_s = dts[i]
            if (dt_s, c6) in u11_keys:
                u11_flag[i] = True
                need_mask[i] = True
                any_need = True
            if i + 1 < n_s and (not st_m[i]) and ld[i] > 45.0 and "2021-01-04" <= dt_s <= "2026-12-03":
                if mi[i + 1] == mi[i] + 1 and (not yz[i + 1]) and (not yzd[i + 1]) and (oret_s[i + 1] < lim_up) and op[i + 1] > 0.0:
                    if (not is_20) and stk[i] >= 2:
                        p10_flag[i] = True; need_mask[i] = True; any_need = True
                    elif is_20:
                        if zt[i]:
                            p20z_flag[i] = True; p20h_flag[i] = True; need_mask[i] = True; any_need = True
                        elif i >= 3 and ac[i - 3] > 0.0 and (ac[i] / ac[i - 3] - 1.0) >= 0.25:
                            p20h_flag[i] = True; need_mask[i] = True; any_need = True

        if not any_need:
            continue

        ab = eng.compute_stock_pit_abnormal(dts, ac, ld, mi, imap_arr, th_ord, need_mask)
        k_dts = kpl_map.get(c6, [])
        bt, ret_s, amt_s = bt_all[sl], ret_all[sl], amt_all[sl]
        rr, rl, hl, zd = rr_all[sl], rl_all[sl], hl_all[sl], zd_all[sl]

        for i in range(n_s):
            if not need_mask[i]:
                continue
            dt_s = dts[i]
            k_10 = any(all_dts[max(0, mi[i] - 9)] <= kd <= dt_s for kd in k_dts) if k_dts else False
            k_30 = any(all_dts[max(0, mi[i] - 29)] <= kd <= dt_s for kd in k_dts) if k_dts else False
            feat = {
                "ord_trig_today": ab["ord_trig"][i],
                "ord_cnt_10d": ab["ord_cnt_10d"][i],
                "dev10_eod": ab["dev10"][i],
                "trig_10d100_today": ab["trig10"][i],
                "space_10d100_t1": ab["space10_t1"][i],
                "dev30_eod": ab["dev30"][i],
                "trig_30d200_today": ab["trig30"][i],
                "space_30d200_t1": ab["space30_t1"][i],
                "sev_10d": ab["sev_10d"][i],
                "sev_30d": ab["sev_30d"][i],
                "sev_prior_10d": ab["sev_prior_10d"][i],
                "sev_prior_30d": ab["sev_prior_30d"][i],
                "kpl_sev_10d": k_10,
                "kpl_sev_30d": k_30,
                "reg_risk_10d": int(rr[i]),
                "reg_letter_10d": int(rl[i]),
                "halt_10d": int(hl[i]),
                "zdjk_active": bool(zd[i]) if dt_s >= "2026-10-19" else False,
                "zdjk_valid": dt_s >= "2026-10-19",
                "sig_streak": int(stk[i]),
                "sig_ret": float(ret_s[i]),
                "sig_amt_yi": float(amt_s[i]),
                "board_type": str(bt[i]),
            }
            if u11_flag[i]:
                u11_records[(dt_s, c6)] = feat

            if p10_flag[i] or p20h_flag[i]:
                r2, ex2 = _sim_exit_ret(i + 1, i + 2, n_s, op, cl, af, is_dt, yzd, dts)
                r4, ex4 = _sim_exit_ret(i + 1, i + 4, n_s, op, cl, af, is_dt, yzd, dts)
                if r2 is None:
                    continue
                c3_2 = (hs300.get(ex2, np.nan) / hs300.get(dt_s, np.nan) - 1.0) if (ex2 in hs300 and dt_s in hs300) else 0.0
                c3_4 = (hs300.get(ex4, np.nan) / hs300.get(dt_s, np.nan) - 1.0) if (ex4 and ex4 in hs300 and dt_s in hs300) else 0.0
                pool_rows.append({
                    "sig_date": dt_s, "buy_date": dts[i + 1], "code6": c6, "name": str(nm_all[st_i + i]),
                    "pool_10cm_2b": p10_flag[i], "pool_20cm_zt": p20z_flag[i], "pool_20cm_hot": p20h_flag[i],
                    "ret_2d_80": r2, "ret_4d_80": r4 if r4 is not None else np.nan,
                    "c300_2d": float(c3_2), "c300_4d": float(c3_4),
                    **feat,
                })

    print(f"[Step1] Loop done in {time.time()-t_loop:.1f}s (total {time.time()-t0:.1f}s)", flush=True)
    u11_feat_df = pd.DataFrame([u11_records.get((str(sd), str(c6).zfill(6)), {}) for sd, c6 in zip(u11["sig_date"], u11["code6"])])
    u11_out = pd.concat([u11.reset_index(drop=True), u11_feat_df.reset_index(drop=True)], axis=1)
    u11_out.to_parquet(OUT_DIR / "unified_all11_with_abn.parquet", index=False)

    pool_df = pd.DataFrame(pool_rows)
    pool_df.to_parquet(OUT_DIR / "mother_pools_with_abn.parquet", index=False)
    print(f"[Step1] Saved u11={len(u11_out)} | pool={len(pool_df):,} "
          f"(10cm_2b={pool_df['pool_10cm_2b'].sum():,}, 20cm_zt={pool_df['pool_20cm_zt'].sum():,}, 20cm_hot={pool_df['pool_20cm_hot'].sum():,})")


if __name__ == "__main__":
    main()
