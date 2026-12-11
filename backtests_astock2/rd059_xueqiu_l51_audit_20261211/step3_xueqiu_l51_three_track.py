import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/rd059_xueqiu_l51_audit_20261211"
sys.path.insert(0, str(ROOT / "sim-portfolio/l51_factor_lab"))
sys.path.insert(0, str(OUT))

import l51_lab_core as lc
import l50_referee as ref
import l50_referee_ext as rext
from xq_data_loader import load_xueqiu_pit_tables, map_posts_to_trade_day


def run_eval(df, px, sc_mod, base, label):
    """Run exact L5.1 evaluator at 30/80/120bps across IS/VAL/OOS26/FULL."""
    ex = lc.eval_80bps_and_ex(df, sc_mod, base["hd"], base["tr"], base["tie"], base["veto"], px, end_date=lc.FULL_END)
    r = rext.evaluate_strategy_ext(
        df, sc_mod, base["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
        tier_vec=base["tr"], tie_vec=base["tie"], veto_mask=base["veto"], px=px, end_date=lc.FULL_END,
    )
    ew = r["EW_Top1"]
    p5f = r["MC50_Perturb5"]["FULL"]
    p5o = r["MC50_Perturb5"]["OOS26"]
    return {
        "label": label,
        "nDays": int(ew["n_signal_days"]),
        "EW80_IS": ex["EW80_TR"], "EW80_VL": ex["EW80_VL"], "EW80_26": ex["EW80_26"], "EW80_FU": ex["EW80_FU"],
        "EW120_FU": ew["FULL_120"]["mult"],
        "2S80_FU": ex["2S80_FU"], "2S80_26": ex["2S80_26"],
        "S1_80_FU": ex["Act1S80_FU"], "S1_80_Ex3": ex["Act1S80_Ex3"], "S1_120_FU": ex["Act1S120_FU"],
        "S1_30_26": p5o["Actual_Start0"], "MC_Med": p5f["Perturb5_Med"],
        "WR80": ex["Act1S80_WR"], "MDD80": ex["Act1S80_MDD"], "Ex300": ex["Act1S80_Ex300"],
    }


def main():
    panel_p = lc.L50_DIR / "l50_master_panel_2021_2026.parquet"
    df = pd.read_parquet(panel_p)
    px = ref._get_px(lc.FULL_END)
    td = np.asarray(px["dates"], dtype=str)
    base = lc.build_l51_base(df, px, lc.FULL_END)
    sc0 = base["sc_l51"].copy()
    br = base["br"]
    dt = df["date"].astype(str).to_numpy()
    c6 = df["code6"].astype(str).str.zfill(6).to_numpy()

    # Verify baseline parity
    par = lc.verify_l51_baseline_parity(df, base, px, lc.FULL_END)["parity"]
    print("L5.1 PARITY VERIFIED:", par)

    # Load Xueqiu (historical + live)
    xqd = load_xueqiu_pit_tables()
    xq_all = pd.concat([
        xqd["xq1"][["post_id", "c6", "dt", "hhmm", "reply_count", "retweet_count", "fav_count"]],
        xqd["xq2"][["post_id", "c6", "dt", "hhmm", "reply_count", "retweet_count", "fav_count"]],
    ], ignore_index=True).drop_duplicates(subset=["post_id"])
    pm = map_posts_to_trade_day(xq_all, td)
    day_cnt = pm.groupby(["c6", "sig_dt"]).size().reset_index(name="xq_1d")
    cnt_map = {(r.c6, r.sig_dt): int(r.xq_1d) for r in day_cnt.itertuples(index=False)}

    keys = list(zip(c6, dt))
    xq_1d = np.fromiter((cnt_map.get(k, 0) for k in keys), dtype=np.int32, count=len(df))
    near = (df["sc_l48"].to_numpy() >= 85.0) | (sc0 >= 90.0)
    ti_arr = df["sig_ti"].to_numpy(np.int32)
    xq_3d = np.zeros(len(df), dtype=np.int32)
    for idx in np.flatnonzero(near):
        cc, ti = c6[idx], int(ti_arr[idx])
        s3 = 0
        for k in range(max(0, ti - 2), ti + 1):
            s3 += cnt_map.get((cc, td[k]), 0)
        xq_3d[idx] = s3

    rows = [run_eval(df, px, sc0, base, "BASELINE_L51")]

    # Track 1: Entry injection (ALL & branch-specific, penalty / veto / bonus)
    specs = [
        ("T1_ALL_veto_xq1d>=1", np.where((sc0 >= 95.0) & (xq_1d >= 1), -1e9, sc0)),
        ("T1_ALL_veto_xq1d>=3", np.where((sc0 >= 95.0) & (xq_1d >= 3), -1e9, sc0)),
        ("T1_ALL_pen3_xq1d>=1", np.where(sc0 >= 95.0, sc0 - 3.0 * (xq_1d >= 1), sc0)),
        ("T1_ALL_pen3_xq1d>=3", np.where(sc0 >= 95.0, sc0 - 3.0 * (xq_1d >= 3), sc0)),
        ("T1_ALL_veto_xq3d>=3", np.where((sc0 >= 95.0) & (xq_3d >= 3), -1e9, sc0)),
        ("T1_ALL_veto_xq3d>=5", np.where((sc0 >= 95.0) & (xq_3d >= 5), -1e9, sc0)),
        ("T1_POL_veto_xq1d>=1", np.where((sc0 >= 95.0) & (br == "POL") & (xq_1d >= 1), -1e9, sc0)),
        ("T1_US_veto_xq1d>=1",  np.where((sc0 >= 95.0) & (br == "US") & (xq_1d >= 1), -1e9, sc0)),
        ("T1_SG_veto_xq1d>=1",  np.where((sc0 >= 95.0) & (br == "SG") & (xq_1d >= 1), -1e9, sc0)),
        ("T1_PB_veto_xq1d>=1",  np.where((sc0 >= 95.0) & (br == "PB") & (xq_1d >= 1), -1e9, sc0)),
        ("T1_ALL_bonus2_xq1d>=1", np.where((sc0 >= 93.0) & (xq_1d >= 1), sc0 + 2.0, sc0)),
        ("T1_ALL_bonus2_xq1d==0", np.where((sc0 >= 93.0) & (xq_1d == 0), sc0 + 2.0, sc0)),
    ]
    for name, sc_m in specs:
        rows.append(run_eval(df, px, sc_m, base, name))

    # Track 3: Replace ZSXQ hot bonus (zsxq_cnt30>25 +2) or ZSXQ silence penalty on sc_pre -> compare!
    # Check correlations on >=2025-05-15 near-pass pool
    m_z = (dt >= "2025-05-15") & near
    print("\n=== SPEARMAN CORRELATIONS on L5.1 near-pass (sc>=85, >=2025-05-15) ===")
    sub_c = pd.DataFrame({
        "xq_1d": xq_1d[m_z], "xq_3d": xq_3d[m_z],
        "zsxq_cnt30": df.loc[m_z, "zsxq_cnt30"].to_numpy(),
        "hn_clean": df.loc[m_z, "hn_clean"].to_numpy(),
        "brok_cnt_90d": df.loc[m_z, "brok_cnt_90d"].to_numpy(),
        "lhb_lasa_1d": df.loc[m_z, "lhb_lasa_1d"].to_numpy(),
        "ret20": df.loc[m_z, "ret20"].to_numpy(),
        "real_turn": df.loc[m_z, "real_turn"].to_numpy(),
        "float_mv_yi": df.loc[m_z, "float_mv_yi"].to_numpy(),
    })
    print(sub_c.corr(method="spearman").round(3))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT / "l51_xueqiu_track1_results.csv", index=False)
    print("\n=== TRACK 1 L5.1 BACKTEST RESULTS (30/80/120bps) ===")
    print(res_df.to_string(index=False))

    # Eviction-free Eastmoney Guba cross-check (2021-2024 dense full pages!) on L5.1 exact trades
    tr_df = pd.read_parquet(OUT / "l51_exact_trades_with_xq.parquet")
    tr_2124 = tr_df[(tr_df["yr"] <= "2024") & (tr_df["rk"] == 1)].copy()
    if len(tr_2124):
        con = sqlite3.connect(f"file:{ROOT}/sim-portfolio/data/xueqiu_guba_5y_pit.db?mode=ro", uri=True)
        c6_list = sorted(tr_2124["c6"].unique().tolist())
        ph = ",".join("?" for _ in c6_list)
        gb = pd.read_sql(
            f"SELECT sec_code AS c6, substr(pub_time,1,10) AS dt, COUNT(*) AS g_cnt, SUM(read_cnt) AS g_reads "
            f"FROM guba_posts WHERE sec_code IN ({ph}) AND pub_time >= '2021-01-01' AND pub_time <= '2024-12-31' "
            f"GROUP BY sec_code, substr(pub_time,1,10)",
            con, params=c6_list
        )
        con.close()
        gmap = {(r.c6, r.dt): int(r.g_cnt) for r in gb.itertuples(index=False)}
        tr_2124["gb_pre"] = [gmap.get((r.c6, r.sig_dt), 0) for r in tr_2124.itertuples(index=False)]
        tr_2124["gb_t0"] = [gmap.get((r.c6, r.ent_dt), 0) for r in tr_2124.itertuples(index=False)]
        print(f"\n=== EVICTION-FREE CONTROL: EASTMONEY GUBA on L5.1 Rank#1 (2021-2024, N={len(tr_2124)}) ===")
        for col, ttl in [("gb_pre", "Guba PRE-BUY (S day)"), ("gb_t0", "Guba BUY-DAY (T0)")]:
            q = tr_2124[col].quantile([0.33, 0.67]).values
            print(f"  {ttl} (q33={q[0]:.0f}, q67={q[1]:.0f}):")
            for lbl, m in [("低讨论", tr_2124[col] <= q[0]), ("中讨论", (tr_2124[col] > q[0]) & (tr_2124[col] <= q[1])), ("高讨论", tr_2124[col] > q[1])]:
                g = tr_2124[m]
                if len(g):
                    print(f"    {lbl:6s} n={len(g):3d} | t0_gap={g['t0_open_gap'].mean()*100:+5.2f}% | t1_open={g['t1_open'].mean()*100:+5.2f}% | net_r={g['net_r'].mean()*100:+6.2f}% | wr={g['win'].mean()*100:5.1f}%")


if __name__ == "__main__":
    main()
