import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_d_breadth_l51"
sys.path.insert(0, str(L50_DIR))

import l50_referee as ref
import l50_referee_ext as rext
import stage4_l50_modules as s4a


def compute_true_avm_pair(df: pd.DataFrame, px: dict) -> tuple[np.ndarray, np.ndarray]:
    amt_m, ht_m = px["amt_yi"], px["ht"]
    ti_arr = df["sig_ti"].to_numpy(np.int32)
    jj_arr = df["j"].to_numpy(np.int32)
    cur_v = np.full(len(df), np.nan, dtype=np.float64)
    prv_v = np.full(len(df), np.nan, dtype=np.float64)
    for jv in np.unique(jj_arr):
        m_j = jj_arr == jv
        tr_pos = np.flatnonzero(ht_m[:, int(jv)])
        if not len(tr_pos):
            continue
        am_s = amt_m[tr_pos, int(jv)].astype(np.float64)
        cs = np.concatenate(([0.0], np.cumsum(am_s)))
        idx = np.arange(len(am_s))
        lo = np.maximum(0, idx - 19)
        avm_s = am_s / np.maximum((cs[idx + 1] - cs[lo]) / (idx - lo + 1), 0.05)
        r_idx = np.flatnonzero(m_j)
        pos_k = np.searchsorted(tr_pos, ti_arr[r_idx])
        ok = (pos_k < len(tr_pos)) & (tr_pos[np.minimum(pos_k, len(tr_pos) - 1)] == ti_arr[r_idx])
        cur_v[r_idx[ok]] = avm_s[pos_k[ok]]
        ok_p = ok & (pos_k >= 1)
        prv_v[r_idx[ok_p]] = avm_s[pos_k[ok_p] - 1]
    return cur_v, prv_v


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    mb = pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/mkt_breadth_daily_pit.parquet")
    mb["date"] = pd.to_datetime(mb["date"]).dt.strftime("%Y-%m-%d")

    # Check alignment between df['mkt_up_ratio'] and mb['adv_pct']
    d_df = df[["date", "mkt_up_ratio"]].drop_duplicates("date").merge(mb[["date", "adv_pct", "t1_adv_pct"]], on="date", how="left")
    d_df["diff_same"] = d_df["mkt_up_ratio"] * 100.0 - d_df["adv_pct"]
    d_df["diff_t1"] = d_df["mkt_up_ratio"] * 100.0 - d_df["t1_adv_pct"]
    print(f"Panel dates={len(d_df)}, missing mb={d_df['adv_pct'].isna().sum()}")
    print(f"corr(mkt_up_ratio*100, adv_pct)={d_df['mkt_up_ratio'].corr(d_df['adv_pct']):.6f}, max|diff|={d_df['diff_same'].abs().max():.4f}")
    print(f"corr(mkt_up_ratio*100, t1_adv_pct)={d_df['mkt_up_ratio'].corr(d_df['t1_adv_pct']):.6f}, mean|diff|={d_df['diff_t1'].abs().mean():.4f}")

    end_date = "2026-12-02"
    px = ref._get_px("2026-12-09")
    m2 = s4a.build_m2_seesaw_pit(px, "2026-12-09")
    m3 = s4a.build_m3_resid_pit(px, "2026-12-09")
    bun = s4a.build_pit_bundle(df, px, end_date, m2_daily=m2, m3_mat=m3)
    base = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")

    # Method A: eval_all42 panel lag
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

    l5p = base["sc"] >= 95.0
    br = base["br"]
    c6_a = (br != "POL") & (prev_avm_panel < 1.5) & (avm_panel >= 1.8)
    sc_a = np.where(l5p & c6_a, -1e9, base["sc"])

    # Method B: verify_l51_live_parity true avm from px
    avm_true, prev_avm_true = compute_true_avm_pair(df, px)
    c6_b = (br != "POL") & np.isfinite(prev_avm_true) & (prev_avm_true < 1.5) & (avm_true >= 1.8)
    sc_b = np.where(l5p & c6_b, -1e9, base["sc"])

    print(f"Veto count diff among L5_CORE_CLEAN passed: A={int((l5p & c6_a).sum())}, B={int((l5p & c6_b).sum())}, diff={int(((l5p & c6_a) != (l5p & c6_b)).sum())}")

    for label, sc_use in [("L5_CORE_CLEAN", base["sc"]), ("L51_MethodA_PanelLag", sc_a), ("L51_MethodB_TrueAvm", sc_b)]:
        r = rext.evaluate_strategy_ext(
            df, sc_use, base["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
            tier_vec=base["tr"], tie_vec=base["tie"], veto_mask=base["veto"],
            px=px, end_date=end_date, return_vectors=False,
        )
        ew, s2 = r["EW_Top1"], r["TwoSlot"]["30bps"]
        p5f, p5o = r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]
        print(
            f"[{label}] nD={ew['n_signal_days']} | EW_TR={ew['TRAIN_30']['mult']}x EW_VL={ew['VAL_30']['mult']}x EW_26={ew['OOS26_30']['mult']}x "
            f"EW_FU={ew['FULL_30']['mult']}x EW120={ew['FULL_120']['mult']}x | 2S_FU={s2['FULL']['mult']}x 2S_26={s2['OOS26']['mult']}x | "
            f"Act1S={p5f['Actual_Start0']}x Ex3={p5f['Actual_Start0_Ex3']}x OOS26_1S={p5o['Actual_Start0']}x | "
            f"P5Med={p5f['Perturb5_Med']}x P5P10={p5f['Perturb5_P10']}x"
        )
    print(f"Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
