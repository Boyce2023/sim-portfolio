#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 1b: Build full regulatory hard-action event & hot-stock matched control pool (2021-2026)."""
from __future__ import annotations
import os, sys, time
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
from step1_build_pit_abnormal_panel import _sim_exit_ret  # noqa: E402

SFC_PQ = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"


def main() -> None:
    t0 = time.time()
    cols = [
        "date", "code6", "name", "board_type", "is_st", "listed_days",
        "open", "high", "low", "close", "adj_close", "ret", "open_ret", "ret_10d",
        "amt_yi", "float_mv_yi", "is_zt", "is_yizi", "is_dt", "streak",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc = sfc[sfc["board_type"].isin(["SH10", "SZ10", "20cm"]) & sfc["code6"].str[:2].isin(["60", "00", "30", "68"])].copy()
    all_dts = sorted(sfc["date"].unique())
    d2pos = {d: i for i, d in enumerate(all_dts)}
    bms = eng.load_benchmarks(sfc, all_dts)
    hs300 = bms["hs300"]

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
    r10_all = sfc["ret_10d"].fillna(0.0).to_numpy(np.float64)
    zt_all = sfc["is_zt"].fillna(False).to_numpy(bool)
    yz_all = sfc["is_yizi"].fillna(False).to_numpy(bool)
    dt_all = sfc["is_dt"].fillna(False).to_numpy(bool)
    stk_all = sfc["streak"].fillna(0).to_numpy(np.int16)
    rr_all = sfc["reg_risk_10d"].fillna(0).to_numpy(np.int16)
    rl_all = sfc["reg_letter_10d"].fillna(0).to_numpy(np.int16)
    hl_all = sfc["halt_10d"].fillna(0).to_numpy(np.int16)
    zd_all = sfc["zdjk_active"].fillna(False).to_numpy(bool)

    rows = []
    for st_i, en_i in zip(starts, ends):
        c6 = str(c_arr[st_i])
        pref = c6[:2]
        lim_up = 0.195 if pref in ("30", "68") else 0.095
        sl = slice(st_i, en_i)
        n_s = en_i - st_i
        dts = d_all[sl].tolist()
        mi = mi_all[sl].tolist()
        op, hi, lo, cl, af = op_all[sl], hi_all[sl], lo_all[sl], cl_all[sl], af_all[sl]
        is_dt, yz, zt, stk = dt_all[sl], yz_all[sl], zt_all[sl], stk_all[sl]
        yzd = is_dt & (op <= lo + 0.005) & (hi <= lo + 0.005)
        st_m, ld, oret_s, r10_s = st_all[sl], ld_all[sl], oret_all[sl], r10_all[sl]
        rr, rl, hl, zd = rr_all[sl], rl_all[sl], hl_all[sl], zd_all[sl]

        for i in range(n_s - 1):
            dt_s = dts[i]
            if st_m[i] or ld[i] <= 45 or not ("2021-01-04" <= dt_s <= "2026-12-03"):
                continue
            has_reg = (rr[i] > 0) or (rl[i] > 0) or (hl[i] > 0) or bool(zd[i])
            is_hot = bool(zt[i]) or (r10_s[i] >= 0.30)
            if not (has_reg or is_hot):
                continue
            if mi[i + 1] != mi[i] + 1 or yz[i + 1] or yzd[i + 1] or oret_s[i + 1] >= lim_up or op[i + 1] <= 0:
                continue
            r2, ex2 = _sim_exit_ret(i + 1, i + 2, n_s, op, cl, af, is_dt, yzd, dts)
            r4, ex4 = _sim_exit_ret(i + 1, i + 4, n_s, op, cl, af, is_dt, yzd, dts)
            if r2 is None:
                continue
            c3_2 = (hs300.get(ex2, np.nan) / hs300.get(dt_s, np.nan) - 1.0) if (ex2 in hs300 and dt_s in hs300) else 0.0
            c3_4 = (hs300.get(ex4, np.nan) / hs300.get(dt_s, np.nan) - 1.0) if (ex4 and ex4 in hs300 and dt_s in hs300) else 0.0
            rows.append({
                "sig_date": dt_s, "buy_date": dts[i + 1], "code6": c6, "name": str(nm_all[st_i + i]),
                "board_type": str(bt_all[st_i + i]), "sig_streak": int(stk[i]), "sig_zt": bool(zt[i]),
                "sig_ret": float(ret_all[st_i + i]), "ret_10d": float(r10_s[i]),
                "reg_risk_10d": int(rr[i]), "reg_letter_10d": int(rl[i]), "halt_10d": int(hl[i]),
                "zdjk_active": bool(zd[i]) if dt_s >= "2026-10-19" else False,
                "zdjk_valid": dt_s >= "2026-10-19",
                "ret_2d_80": r2, "ret_4d_80": r4 if r4 is not None else np.nan,
                "c300_2d": float(c3_2), "c300_4d": float(c3_4),
            })

    df = pd.DataFrame(rows)
    df.to_parquet(OUT_DIR / "reg_event_and_hot_pool.parquet", index=False)
    print(f"[Step1b] Done in {time.time()-t0:.1f}s | rows={len(df):,} | "
          f"zdjk={df.loc[df['zdjk_valid'],'zdjk_active'].sum()} | "
          f"halt={(df['halt_10d']>0).sum()} | letter={(df['reg_letter_10d']>0).sum()} | risk={(df['reg_risk_10d']>0).sum()}")


if __name__ == "__main__":
    main()
