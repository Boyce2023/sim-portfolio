import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_d_breadth_l51"
sys.path.insert(0, str(L50_DIR))
sys.path.insert(0, str(OUT_DIR))

import l50_referee as ref
import stage4_l50_modules as s4a
from l50_px_builder import calc_fee_rates


def build_l51_and_breadth(df: pd.DataFrame, mb: pd.DataFrame, px: dict, cutoff: str) -> dict:
    m2 = s4a.build_m2_seesaw_pit(px, cutoff)
    m3 = s4a.build_m3_resid_pit(px, cutoff)
    bun = s4a.build_pit_bundle(df, px, cutoff, m2_daily=m2, m3_mat=m3)
    l5 = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")

    n = len(df)
    key_d = df["date"].astype(str).to_numpy()
    key_c = df["code6"].astype(str).to_numpy()
    ord_i = np.lexsort((key_d, key_c))
    inv_i = np.empty_like(ord_i)
    inv_i[ord_i] = np.arange(n)
    cs = key_c[ord_i]
    avm_panel = df["amt_vs_ma20"].fillna(0).to_numpy(np.float64)
    ok_p = np.concatenate((np.zeros(1, bool), cs[1:] == cs[:-1]))
    prev_avm_panel = np.where(ok_p, np.roll(avm_panel[ord_i], 1), np.nan)[inv_i]

    br = l5["br"]
    l5p = l5["sc"] >= 95.0
    c6 = (br != "POL") & (prev_avm_panel < 1.5) & (avm_panel >= 1.8)
    sc_l51 = np.where(l5p & c6, -1e9, l5["sc"])

    mb_s = mb[mb["date"] <= cutoff].sort_values("date").reset_index(drop=True)
    mb_s["adv_3d_ma"] = mb_s["adv_pct"].rolling(3, min_periods=1).mean()
    adv_v = df["date"].astype(str).map(mb_s.set_index("date")["adv_pct"]).to_numpy(np.float64)
    adv3_v = df["date"].astype(str).map(mb_s.set_index("date")["adv_3d_ma"]).to_numpy(np.float64)

    sc_np35 = np.where((sc_l51 >= 95.0) & (br != "POL") & (adv_v < 35.0), -1e9, sc_l51)
    sc_sg40 = np.where((sc_l51 >= 95.0) & (br == "SG") & (adv_v < 40.0), -1e9, sc_l51)
    return {
        "L51_BASELINE": sc_l51, "NP_VETO_lt35": sc_np35, "SG_VETO_lt40": sc_sg40,
        "br": br, "tr": l5["tr"], "hd": l5["hd"], "tie": l5["tie"],
        "adv_v": adv_v, "adv3_v": adv3_v,
    }


def verify_raw_trades() -> pd.DataFrame:
    targets = [
        ("2025-05-23", "300255", "常山药业", "SG", 10),
        ("2021-06-29", "300077", "国民技术", "PB", 10),
        ("2024-09-20", "300567", "精测电子", "US", 20),
        ("2023-06-19", "688095", "福昕软件", "SG", 10),
        ("2025-02-25", "688333", "铂力特", "SG", 10),
    ]
    tickers = [f"{c}.{'SH' if c.startswith(('6', '9')) else 'SZ'}" for _, c, _, _, _ in targets]
    ad = pd.read_parquet(
        DATA_DIR / "cn_hk_price_db/a_daily.parquet",
        columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "qfq_factor"],
        filters=[("ticker", "in", tickers), ("date", ">=", pd.Timestamp("2021-06-01")), ("date", "<=", pd.Timestamp("2025-07-01"))],
    )
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad["code6"] = ad["ticker"].astype(str).str[:6]
    ad = ad.sort_values(["code6", "ds"]).reset_index(drop=True)

    # Also check sig_df backtest values
    sig_df = pd.read_csv(OUT_DIR / "l51_dev25_signals_with_breadth.csv", dtype={"code6": str})
    sig_df["code6"] = sig_df["code6"].str.zfill(6)

    px = ref._get_px("2025-12-31")
    dates = px["dates"]
    d2i = {str(d): i for i, d in enumerate(dates)}
    cb30, cs30 = calc_fee_rates(30.0)

    spot_rows = []
    for sig_d, c6, nm, br, hb in targets:
        row_bt = sig_df[(sig_df["date"] == sig_d) & (sig_df["code6"] == c6)].iloc[0]
        bt_net30 = float(row_bt["net30"]) / 100.0
        ent_d = str(row_bt["entry_date"])
        ex_d_bt = str(row_bt["exit_date"])

        sub = ad[(ad["code6"] == c6) & (ad["ds"] >= sig_d) & (ad["ds"] <= "2025-07-01")].copy()
        sub = sub[sub["volume"] > 0].sort_values("ds").reset_index(drop=True)
        # Compute raw qfq open/close matching l50_px_builder (float32 -> float64)
        sub["qr"] = np.where(sub["adj_close"] > 0, sub["adj_close"] / sub["close"], 1.0)
        sub["ao_raw"] = (sub["open"] * sub["qr"]).astype(np.float32).astype(np.float64)
        sub["ac_raw"] = sub["adj_close"].astype(np.float32).astype(np.float64)

        # Replay L41 trailing exit on raw daily calendar dates starting from ent_d
        # Need prior 4 days for m5 window
        sub_all = ad[(ad["code6"] == c6) & (ad["volume"] > 0)].sort_values("ds").reset_index(drop=True)
        sub_all["qr"] = np.where(sub_all["adj_close"] > 0, sub_all["adj_close"] / sub_all["close"], 1.0)
        sub_all["ao_raw"] = (sub_all["open"] * sub_all["qr"]).astype(np.float32).astype(np.float64)
        sub_all["ac_raw"] = sub_all["adj_close"].astype(np.float32).astype(np.float64)
        # Reconstruct trading-calendar aligned arrays using px dates & sellable_open/is_zt check from raw close/pre_close
        m_j = int(np.flatnonzero(px["codes"] == c6)[0])
        ent_ti = d2i[ent_d]
        px_in = float(sub_all[sub_all["ds"] == ent_d]["ao_raw"].iloc[0])
        raw_map = sub_all.set_index("ds").to_dict(orient="index")

        # Map calendar dates [ent_ti - 4 .. ent_ti + 40]
        last_ac, pk, pending = px_in, 0.0, False
        ac_hist = []
        for t0 in range(max(0, ent_ti - 4), ent_ti):
            rec0 = raw_map.get(str(dates[t0]))
            ac_hist.append(float(rec0["ac_raw"]) if rec0 else np.nan)
        ex_d_raw, ex_px_raw = ent_d, px_in
        for d in range(ent_ti, len(dates)):
            ds_d = str(dates[d])
            rec = raw_map.get(ds_d)
            sell_ok = bool(px["sellable_open"][d, m_j])
            if pending and rec is not None and sell_ok and rec["ao_raw"] > 0:
                ex_px_raw = float(rec["ao_raw"])
                ex_d_raw = ds_d
                break
            cur_ac = float(rec["ac_raw"]) if (rec is not None and rec["ac_raw"] > 0) else last_ac
            last_ac = cur_ac
            ac_hist.append(cur_ac)
            if not pending:
                cr = cur_ac / px_in - 1.0
                pk = max(pk, cr)
                age = d - ent_ti + 1
                zt_d = bool(px["is_zt"][d, m_j])
                if not (zt_d and age < hb + 3):
                    win = np.array(ac_hist[-5:], dtype=np.float64)
                    fin = np.isfinite(win) & (win > 0)
                    m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                    if (not zt_d and age >= 4 and pk >= 0.20 and cr < pk - 0.09 and cur_ac < m5 * 0.998) or (age >= hb):
                        pending = True
        raw_net30 = (ex_px_raw * (1.0 - cs30)) / (px_in * (1.0 + cb30)) - 1.0
        abs_diff = abs(raw_net30 - bt_net30)
        spot_rows.append({
            "sig_date": sig_d, "code6": c6, "name": nm, "branch": br,
            "entry_date": ent_d, "exit_bt": ex_d_bt, "exit_raw": ex_d_raw,
            "px_in_raw": round(px_in, 4), "px_out_raw": round(ex_px_raw, 4),
            "bt_net30_pct": round(bt_net30 * 100.0, 6),
            "raw_net30_pct": round(raw_net30 * 100.0, 6),
            "abs_diff": float(abs_diff),
            "pass_1e6": bool(abs_diff < 1e-6),
        })
    return pd.DataFrame(spot_rows)


def main() -> None:
    t0 = time.time()
    mb = pd.read_parquet(DATA_DIR / "feature_store/mkt_breadth_daily_pit.parquet")
    mb["date"] = pd.to_datetime(mb["date"]).dt.strftime("%Y-%m-%d")

    df_full = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    px_full = ref._get_px("2026-12-09")
    res_full = build_l51_and_breadth(df_full, mb, px_full, "2026-12-02")

    # Physical truncation at 2024-12-31
    trunc_cut = "2024-12-31"
    df_t = df_full[df_full["date"] <= trunc_cut].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    mb_t = mb[mb["date"] <= trunc_cut].copy()
    px_t = ref._get_px(trunc_cut)
    res_t = build_l51_and_breadth(df_t, mb_t, px_t, trunc_cut)

    m_f24 = (df_full["date"] <= trunc_cut).to_numpy()
    adv_diff = float(np.max(np.abs(res_full["adv_v"][m_f24] - res_t["adv_v"])))
    adv3_diff = float(np.max(np.abs(res_full["adv3_v"][m_f24] - res_t["adv3_v"])))

    dates_t = df_t["date"].astype(str).to_numpy()
    c6_t = df_t["code6"].astype(str).to_numpy()
    buy_t = (df_t["buyable_t1o"].to_numpy() == 1) & (df_t["t1_open_gap_pct"].to_numpy() >= -2.0) & (df_t["t1_open_gap_pct"].to_numpy() <= 4.5)

    print("=== 2024-12-31 PHYSICAL TRUNCATION DRIFT CHECK ===")
    print(f"adv_pct max_abs_diff = {adv_diff:.12f}, adv_3d_ma max_abs_diff = {adv3_diff:.12f}")
    trunc_ok = (adv_diff == 0.0) and (adv3_diff == 0.0)
    for sid in ("L51_BASELINE", "NP_VETO_lt35", "SG_VETO_lt40"):
        sc_f = res_full[sid][m_f24]
        sc_t = res_t[sid]
        diff = float(np.max(np.abs(np.where(sc_f > -1e8, sc_f, 0.0) - np.where(sc_t > -1e8, sc_t, 0.0))))
        m1, m2 = (sc_f >= 95.0) & buy_t, (sc_t >= 95.0) & buy_t
        p1 = pd.DataFrame({"d": dates_t[m1], "sc": sc_f[m1], "tr": res_full["tr"][m_f24][m1], "c": c6_t[m1]}).sort_values(["d", "tr", "sc", "c"], ascending=[True, False, False, True]).drop_duplicates("d")
        p2 = pd.DataFrame({"d": dates_t[m2], "sc": sc_t[m2], "tr": res_t["tr"][m2], "c": c6_t[m2]}).sort_values(["d", "tr", "sc", "c"], ascending=[True, False, False, True]).drop_duplicates("d")
        picks_ok = bool(p1.reset_index(drop=True).equals(p2.reset_index(drop=True)))
        ok = (diff == 0.0) and picks_ok
        trunc_ok = trunc_ok and ok
        print(f"  {sid:<14s}: max_score_diff={diff:.12f}, picks_ok={picks_ok}, PASS={ok}")

    # Also verify adv_pct definition on 5 sample dates directly from a_daily + a_delisted_daily vs mkt_breadth_daily_pit
    sfc = pd.read_parquet(DATA_DIR / "feature_store/stock_flow_chip_pit.parquet", columns=["date", "code6", "mkt", "ret"], filters=[("date", "in", ["2025-05-23", "2021-06-29", "2024-09-20", "2023-06-19", "2025-02-25"])])
    print("\n=== RAW BREADTH SPOT CHECK (mkt_breadth_daily_pit vs stock_flow_chip_pit non-30cm) ===")
    for d in ["2021-06-29", "2023-06-19", "2024-09-20", "2025-02-25", "2025-05-23"]:
        mb_r = mb[mb["date"] == d].iloc[0]
        s_all = sfc[sfc["date"] == d]
        s_no_bj = s_all[s_all["mkt"] != "30cm"]
        adv_all = float((s_all["ret"] > 0).mean() * 100.0)
        adv_nobj = float((s_no_bj["ret"] > 0).mean() * 100.0)
        print(f"  {d}: mb_adv={mb_r['adv_pct']:.3f}% (n={int(mb_r['mkt_n'])}) | sfc_noBJ_adv={adv_nobj:.3f}% (n={len(s_no_bj)}) | sfc_all_adv={adv_all:.3f}% (n={len(s_all)})")

    del df_full, df_t, res_full, res_t
    gc.collect()

    print("\n=== RAW a_daily.parquet SPOT CHECK OF TOP-5 AFFECTED TRADES (< 1e-6) ===")
    spot_df = verify_raw_trades()
    spot_df.to_csv(OUT_DIR / "raw_adaily_spotcheck_top5.csv", index=False)
    print(spot_df.to_string(index=False))
    print(f"\nALL_SPOTCHECK_PASS={bool(spot_df['pass_1e6'].all())}, TRUNC_PASS={trunc_ok} | Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
