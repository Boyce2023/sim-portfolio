#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1b_isval_deep_dive.py — Strictly IS+VAL (<=2025-12-31) univariate & conditional factor discovery."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest")
sys.path.insert(0, str(OUT_DIR))

from m_px_hub import calc_fee_rates, load_px_hub  # noqa: E402
from m_pit_hub import load_pit_mats, query_tox_t1_0925  # noqa: E402
from m_exec_eval import CUTOFF_924_HI, CUTOFF_924_LO, trace_trade  # noqa: E402


def extract_pool(px: dict, pit: dict, mask: np.ndarray, i_end: int, exit_mode: str) -> pd.DataFrame:
    ti, jj = np.nonzero(mask[: i_end - 1])
    dates = px["dates"]
    ent_t = ti + 1
    ds_sig, ds_buy, c6 = dates[ti], dates[ent_t], px["codes"][jj]
    keep = ~((ds_buy >= CUTOFF_924_LO) & (ds_buy <= CUTOFF_924_HI))
    ti, jj, ent_t, ds_sig, ds_buy, c6 = ti[keep], jj[keep], ent_t[keep], ds_sig[keep], ds_buy[keep], c6[keep]
    tox = query_tox_t1_0925(ds_buy, c6, "2025-12-31")
    ok = (tox == 0)
    ti, jj, ent_t, ds_sig, ds_buy, c6 = ti[ok], jj[ok], ent_t[ok], ds_sig[ok], ds_buy[ok], c6[ok]

    tech = px["tech"]
    df = pd.DataFrame({
        "date": ds_sig, "buy_date": ds_buy, "sig_ti": ti, "ent_t": ent_t, "j": jj, "code6": c6,
        "is_20cm": (px["board_id"][jj] >= 2).astype(np.float64),
        "gap": (px["op_ret"][ent_t, jj] * 100.0).astype(np.float64),
        "ret1": tech["ret1"][ti, jj].astype(np.float64), "ret3": tech["ret3"][ti, jj].astype(np.float64),
        "ret20": tech["ret20"][ti, jj].astype(np.float64), "ret30": tech["ret30"][ti, jj].astype(np.float64),
        "max_r20": tech["max_ret20_in_25d"][ti, jj].astype(np.float64),
        "max_zt20": tech["max_zt20_in_25d"][ti, jj].astype(np.float64),
        "streak": pit["streak_sfc"][ti, jj].astype(np.float64),
        "rfm": pit["rfm_yi"][ti, jj].astype(np.float64), "rfm_rk": pit["rfm_rk"][ti, jj].astype(np.float64),
        "fc_rk": pit["fc_rk"][ti, jj].astype(np.float64), "abps": pit["abps"][ti, jj].astype(np.float64),
        "amt_yi": px["amt_yi"][ti, jj].astype(np.float64), "amt_rk": pit["amt_rk"][ti, jj].astype(np.float64),
        "avm5": tech["amt_vs_ma5"][ti, jj].astype(np.float64), "avm20": tech["amt_vs_ma20"][ti, jj].astype(np.float64),
        "prev_avm20": tech["prev_avm20"][ti, jj].astype(np.float64), "avpk": tech["amt_vs_pk20"][ti, jj].astype(np.float64),
        "d_hi20": tech["days_since_hi20"][ti, jj].astype(np.float64), "dd20": tech["dd_20"][ti, jj].astype(np.float64),
        "dd60": tech["dd_60"][ti, jj].astype(np.float64), "dd120": tech["dd_120"][ti, jj].astype(np.float64),
        "dm5": tech["dist_ma5"][ti, jj].astype(np.float64), "dm10": tech["dist_ma10"][ti, jj].astype(np.float64),
        "dm20": tech["dist_ma20"][ti, jj].astype(np.float64), "dm60": tech["dist_ma60"][ti, jj].astype(np.float64),
        "pos60": tech["pos60"][ti, jj].astype(np.float64), "brk_120d": tech["brk_120d"][ti, jj].astype(np.float64),
        "brk_180d": tech["brk_180d"][ti, jj].astype(np.float64), "ma_bull": tech["ma_bull"][ti, jj].astype(np.float64),
        "real_turn": pit["real_turn"][ti, jj].astype(np.float64), "clv": tech["clv"][ti, jj].astype(np.float64),
        "ush": tech["upper_shadow"][ti, jj].astype(np.float64),
        "lhb_inst": pit["lhb_inst"][ti, jj].astype(np.float64), "lhb_lasa": pit["lhb_lasa"][ti, jj].astype(np.float64),
        "sw2_t4_pct": pit["sw2_t4_pct"][ti, jj].astype(np.float64), "sw2_t2": pit["sw2_t2"][ti, jj].astype(np.float64),
        "sw2_r20_pct": pit["sw2_r20_pct"][ti, jj].astype(np.float64), "sw2_zt1d": pit["sw2_zt1d"][ti, jj].astype(np.float64),
        "mkt_adv": pit["mkt_adv_pct"][ti].astype(np.float64), "mkt_amt_r": pit["mkt_amt_ratio"][ti].astype(np.float64),
        "mkt_zt": pit["mkt_zt_cnt"][ti].astype(np.float64), "mkt_dt": pit["mkt_dt_cnt"][ti].astype(np.float64),
    })
    cb, cs = calc_fee_rates(80.0)
    rs = np.empty(len(df), dtype=np.float64)
    for k, (et, m_j) in enumerate(zip(ent_t, jj)):
        _, _, nr, _ = trace_trade(px, int(m_j), int(et), i_end - 1, exit_mode, cb, cs)
        rs[k] = nr * 100.0
    df["r80"] = rs
    df["win"] = np.where(df["buy_date"] <= "2023-12-31", "IS", "VAL")
    return df


def feature_scan(df: pd.DataFrame, name: str) -> None:
    skip = {"date", "buy_date", "sig_ti", "ent_t", "j", "code6", "r80", "win"}
    cols = [c for c in df.columns if c not in skip]
    rows = []
    d_is, d_vl = df[df["win"] == "IS"], df[df["win"] == "VAL"]
    for c in cols:
        v_i, r_i = d_is[c].to_numpy(), d_is["r80"].to_numpy()
        v_v, r_v = d_vl[c].to_numpy(), d_vl["r80"].to_numpy()
        mi, mv = np.isfinite(v_i), np.isfinite(v_v)
        if mi.sum() < 50 or mv.sum() < 50:
            continue
        q20_i, q80_i = np.nanpercentile(v_i[mi], [20, 80])
        q20_v, q80_v = np.nanpercentile(v_v[mv], [20, 80])
        sp_i = float(pd.Series(v_i[mi]).corr(pd.Series(r_i[mi]), method="spearman"))
        sp_v = float(pd.Series(v_v[mv]).corr(pd.Series(r_v[mv]), method="spearman"))
        hi_i = float(r_i[mi & (v_i >= q80_i)].mean()) if (mi & (v_i >= q80_i)).any() else np.nan
        lo_i = float(r_i[mi & (v_i <= q20_i)].mean()) if (mi & (v_i <= q20_i)).any() else np.nan
        hi_v = float(r_v[mv & (v_v >= q80_v)].mean()) if (mv & (v_v >= q80_v)).any() else np.nan
        lo_v = float(r_v[mv & (v_v <= q20_v)].mean()) if (mv & (v_v <= q20_v)).any() else np.nan
        if np.isfinite(sp_i) and np.isfinite(sp_v) and (sp_i * sp_v > 0):
            rows.append({
                "col": c, "sp_IS": round(sp_i, 4), "sp_VAL": round(sp_v, 4),
                "lo_IS": round(lo_i, 2), "hi_IS": round(hi_i, 2),
                "lo_VAL": round(lo_v, 2), "hi_VAL": round(hi_v, 2),
                "abs_min": min(abs(sp_i), abs(sp_v)),
            })
    out = pd.DataFrame(rows).sort_values("abs_min", ascending=False)
    print(f"\n=== {name} SAME-SIGN FEATURES (IS & VAL) ===")
    print(out.drop(columns=["abs_min"]).to_string(index=False))


def check_pockets(df: pd.DataFrame, name: str, specs: list[tuple[str, np.ndarray]]) -> None:
    print(f"\n--- {name} SUB-POCKETS (@80bps) ---")
    for snm, mk in specs:
        s_i = df[mk & (df["win"] == "IS")]
        s_v = df[mk & (df["win"] == "VAL")]
        di = s_i.groupby("buy_date")["r80"].mean() if len(s_i) else pd.Series(dtype=float)
        dv = s_v.groupby("buy_date")["r80"].mean() if len(s_v) else pd.Series(dtype=float)
        # Top-1 by simple negative/positive proxy or just day_mean
        print(f"  {snm:30s}: IS(n={len(s_i):4d},d={len(di):3d})={di.mean() if len(di) else 0:+.2f}% wr={(s_i['r80']>0).mean()*100 if len(s_i) else 0:.1f}% | VAL(n={len(s_v):4d},d={len(dv):3d})={dv.mean() if len(dv) else 0:+.2f}% wr={(s_v['r80']>0).mean()*100 if len(s_v) else 0:.1f}%")


def main() -> None:
    t0 = time.time()
    px = load_px_hub("2026-12-10", with_tech=True)
    pit = load_pit_mats("2026-12-10")
    dates = px["dates"]
    i_end = int(np.searchsorted(dates, "2025-12-31", side="right"))
    tech = px["tech"]
    safe = pit["safe_hyg"][:i_end]
    ld = pit["listed_days"][:i_end]
    rfm = pit["rfm_yi"][:i_end]
    fc_rk = pit["fc_rk"][:i_end]
    st_px = pit["streak_sfc"][:i_end]
    is20 = (px["board_id"] >= 2)[None, :]
    buy_t1 = np.zeros_like(safe)
    buy_t1[:-1] = px["buyable_open"][1:i_end]

    # 1. Track A
    m_a = safe & (ld >= 6) & buy_t1 & (rfm <= 45.0) & (fc_rk <= 0.70) & ((st_px >= 2) | (is20 & (tech["ret1"][:i_end] >= 0.14)))
    df_a = extract_pool(px, pit, m_a, i_end, "MA5_BRK")
    feature_scan(df_a, "Track A ALL (MA5_BRK)")
    feature_scan(df_a[df_a["is_20cm"] == 0], "Track A 10cm (MA5_BRK)")
    feature_scan(df_a[df_a["is_20cm"] == 1], "Track A 20cm (MA5_BRK)")
    check_pockets(df_a, "Track A", [
        ("20cm & rfm<=25 & g[-2,4]", (df_a["is_20cm"]==1) & (df_a["rfm"]<=25) & (df_a["gap"]>=-2) & (df_a["gap"]<=4)),
        ("20cm & pos60<=0.6 & g[-2,4]", (df_a["is_20cm"]==1) & (df_a["pos60"]<=0.6) & (df_a["gap"]>=-2) & (df_a["gap"]<=4)),
        ("10cm st=2 & pos60<=0.6 & g[-2,3]", (df_a["is_20cm"]==0) & (df_a["streak"]==2) & (df_a["pos60"]<=0.6) & (df_a["gap"]>=-2) & (df_a["gap"]<=3)),
        ("10cm st>=2 & rfm<=18 & g[-2,4]", (df_a["is_20cm"]==0) & (df_a["streak"]>=2) & (df_a["rfm"]<=18) & (df_a["gap"]>=-2) & (df_a["gap"]<=4)),
        ("20cm & sw2_t4>=0.7 & avm20<=3", (df_a["is_20cm"]==1) & (df_a["sw2_t4_pct"]>=0.7) & (df_a["avm20"]<=3) & (df_a["gap"]>=-2) & (df_a["gap"]<=4.5)),
    ])

    # 2. Track B
    m_b = safe & (ld >= 20) & buy_t1 & (rfm <= 45.0) & (fc_rk <= 0.70) & ((tech["max_ret20_in_25d"][:i_end] >= 0.40) | (tech["max_zt20_in_25d"][:i_end] >= 3)) & (tech["days_since_hi20"][:i_end] >= 2) & (tech["days_since_hi20"][:i_end] <= 12) & (tech["dd_20"][:i_end] <= -0.06) & (tech["dd_20"][:i_end] >= -0.28) & (tech["dist_ma20"][:i_end] >= -0.03)
    df_b = extract_pool(px, pit, m_b, i_end, "MA10_BRK")
    feature_scan(df_b, "Track B ALL (MA10_BRK)")
    check_pockets(df_b, "Track B", [
        ("Dip<=0 & avpk<=0.30 & dm20[0,0.08]", (df_b["ret1"]<=0) & (df_b["avpk"]<=0.30) & (df_b["dm20"]>=0) & (df_b["dm20"]<=0.08) & (df_b["gap"]>=-2) & (df_b["gap"]<=2)),
        ("Dip<=0 & avpk<=0.25 & rfm<=25", (df_b["ret1"]<=0) & (df_b["avpk"]<=0.25) & (df_b["rfm"]<=25) & (df_b["gap"]>=-2) & (df_b["gap"]<=2)),
        ("Dip[-5,0] & d_hi20>=5 & avpk<=0.25", (df_b["ret1"]>=-0.05) & (df_b["ret1"]<=0) & (df_b["d_hi20"]>=5) & (df_b["avpk"]<=0.25) & (df_b["gap"]>=-2) & (df_b["gap"]<=2)),
        ("Reb>=0.03 & avpk<=0.45 & g[-2,3]", (df_b["ret1"]>=0.03) & (df_b["avpk"]<=0.45) & (df_b["gap"]>=-2) & (df_b["gap"]<=3)),
        ("20cm_Wave2 & avpk<=0.35 & ret1<=0.02", (df_b["is_20cm"]==1) & (df_b["avpk"]<=0.35) & (df_b["ret1"]<=0.02) & (df_b["gap"]>=-2) & (df_b["gap"]<=3)),
        ("sw2_t4>=0.7 & avpk<=0.30 & ret1<=0.01", (df_b["sw2_t4_pct"]>=0.7) & (df_b["avpk"]<=0.30) & (df_b["ret1"]<=0.01) & (df_b["gap"]>=-2) & (df_b["gap"]<=2)),
    ])

    # 3. Track C
    m_c = safe & (ld >= 60) & buy_t1 & (rfm <= 35.0) & (fc_rk <= 0.70) & (tech["brk_120d"][:i_end] >= 0.94) & (tech["ma20_gt_ma60"][:i_end] == 1) & (tech["amt_vs_ma20"][:i_end] >= 1.4) & (tech["ret1"][:i_end] >= 0.04)
    df_c = extract_pool(px, pit, m_c, i_end, "THICK_20_10_H20")
    feature_scan(df_c, "Track C ALL (THICK_20_10_H20)")
    feature_scan(df_c[df_c["is_20cm"] == 1], "Track C 20cm (THICK_20_10_H20)")
    check_pockets(df_c, "Track C", [
        ("20cm & 1stDay(pavm<1.5) & g[-2,4.5]", (df_c["is_20cm"]==1) & (df_c["prev_avm20"]<1.5) & (df_c["gap"]>=-2) & (df_c["gap"]<=4.5)),
        ("20cm & brk180>=0.98 & pavm<1.5", (df_c["is_20cm"]==1) & (df_c["brk_180d"]>=0.98) & (df_c["prev_avm20"]<1.5) & (df_c["gap"]>=-2) & (df_c["gap"]<=4.5)),
        ("20cm & dm60<=0.25 & pavm<1.5", (df_c["is_20cm"]==1) & (df_c["dm60"]<=0.25) & (df_c["prev_avm20"]<1.5) & (df_c["gap"]>=-2) & (df_c["gap"]<=4.5)),
        ("ALL & pavm<1.5 & dm60<=0.20 & g[-2,3]", (df_c["prev_avm20"]<1.5) & (df_c["dm60"]<=0.20) & (df_c["gap"]>=-2) & (df_c["gap"]<=3)),
        ("ALL & rfm<=20 & pavm<1.5 & r20<=0.25", (df_c["rfm"]<=20) & (df_c["prev_avm20"]<1.5) & (df_c["ret20"]<=0.25) & (df_c["gap"]>=-2) & (df_c["gap"]<=4)),
    ])
    print(f"Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
