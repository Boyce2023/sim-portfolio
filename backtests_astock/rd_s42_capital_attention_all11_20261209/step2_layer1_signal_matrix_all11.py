#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_layer1_signal_matrix_all11.py — Layer 1 signal audit across all 11 astock strategies & 29 strictly-PIT attention flags."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True
OUT_DIR = Path(__file__).resolve().parent


def build_signal_flags(df: pd.DataFrame) -> dict[str, tuple[pd.Series, bool]]:
    """Return {sig_id: (bool_mask_or_nan_filtered_series, is_zsxq_window_only)}."""
    zw = df["zsxq_win"].astype(bool)
    hn_ok = df["hn_chg_pct"].notna()
    rz_ok = df["rzye_chg20"].notna()
    am_ok = df["amt_ratio20"].notna()
    return {
        "A1_zsxq_sil": (pd.Series(np.where(zw, (df["zsxq_gap_any"] > 14) | (df["zsxq_cnt30_any"] < 3), np.nan), index=df.index), True),
        "A2_zsxq_zero30": (pd.Series(np.where(zw, df["zsxq_cnt30_any"] == 0, np.nan), index=df.index), True),
        "A3_zsxq_hot": (pd.Series(np.where(zw, (df["zsxq_gap_any"] <= 7) & (df["zsxq_cnt30_any"] >= 5), np.nan), index=df.index), True),
        "A4_zsxq_foc30": (pd.Series(np.where(zw, df["zsxq_cnt30_foc"] >= 1, np.nan), index=df.index), True),
        "B1_lhb60_any": ((df["lhb_cnt60"].fillna(0) >= 1).astype(float), False),
        "B2_lhb60_inst": ((df["lhb_inst_cnt60"].fillna(0) >= 1).astype(float), False),
        "B3_lhb60_inst_buy": ((df["lhb_inst_net60_yi"].fillna(0) > 0).astype(float), False),
        "B4_lhb60_inst_sell": ((df["lhb_inst_net60_yi"].fillna(0) < -0.5).astype(float), False),
        "C1_zt60_any": ((df["zt_cnt_60d"].fillna(0) >= 1).astype(float), False),
        "C2_zt60_sweet": (((df["zt_cnt_60d"].fillna(0) >= 1) & (df["zt_cnt_60d"].fillna(0) <= 5)).astype(float), False),
        "C3_zt60_high6": ((df["zt_cnt_60d"].fillna(0) >= 6).astype(float), False),
        "D1_brok_30d": ((df["brok_gap"].fillna(9999) <= 30).astype(float), False),
        "D2_brok_org2": ((df["brok_orgs90"].fillna(0) >= 2).astype(float), False),
        "D3_brok_zero90": ((df["brok_cnt90"].fillna(0) == 0).astype(float), False),
        "E1_fund_ge10": ((df["fund_cnt"].fillna(0) >= 10).astype(float), False),
        "E2_fund_crowd350": ((df["fund_cnt"].fillna(0) >= 350).astype(float), False),
        "E3_pm_top50": ((df["top50_pm_cnt"].fillna(0) >= 1).astype(float), False),
        "E4_fund_qoq_up": ((df["fund_cnt_qoq"].fillna(0) >= 5).astype(float), False),
        "F1_hn_dec5": (pd.Series(np.where(hn_ok, df["hn_fresh60_dec5"] == 1, np.nan), index=df.index), False),
        "F2_hn_consec2": (pd.Series(np.where(hn_ok, df["hn_consec2_dec"] == 1, np.nan), index=df.index), False),
        "F3_hn_surge10": (pd.Series(np.where(hn_ok, df["hn_chg_pct"] >= 10.0, np.nan), index=df.index), False),
        "G1_bt_any30": ((df["bt_cnt_30d"].fillna(0) >= 1).astype(float), False),
        "G2_bt_inst30": ((df["bt_inst_buy_30d"].fillna(0) == 1).astype(float), False),
        "G3_bt_deepdisc60": ((df["bt_deepdisc_noinst_60d"].fillna(0) == 1).astype(float), False),
        "H1_sv_30d": ((df["sv_cnt_30d"].fillna(0) >= 1).astype(float), False),
        "H2_sv_org20_60d": ((df["sv_org_60d"].fillna(0) >= 20).astype(float), False),
        "H3_sv_zero90": ((df["sv_cnt_90d"].fillna(0) == 0).astype(float), False),
        "I1_vol_surge15": (pd.Series(np.where(am_ok, df["amt_ratio20"] >= 1.5, np.nan), index=df.index), False),
        "I2_rz_surge10": (pd.Series(np.where(rz_ok, df["rzye_chg20"] >= 0.10, np.nan), index=df.index), False),
    }


def _split_stats(sub: pd.DataFrame, s: pd.Series) -> dict:
    m = s.notna()
    sub = sub[m]; sv = s[m].astype(bool)
    g1, g0 = sub[sv], sub[~sv]
    n1, n0 = len(g1), len(g0)
    a1 = float(g1["ret_30"].mean() * 100) if n1 else np.nan
    a0 = float(g0["ret_30"].mean() * 100) if n0 else np.nan
    w1 = float((g1["ret_30"] > 0).mean() * 100) if n1 else np.nan
    w0 = float((g0["ret_30"] > 0).mean() * 100) if n0 else np.nan
    # Same-day paired comparison (controls for market beta)
    p_wins, p_n, p_diff = 0, 0, []
    if n1 >= 2 and n0 >= 2:
        for _, gd in sub.assign(_sv=sv.values).groupby("buy_date", sort=False):
            m1 = gd["_sv"].values
            if m1.any() and (~m1).any():
                d = float(gd.loc[m1, "ret_30"].mean() - gd.loc[~m1, "ret_30"].mean()) * 100.0
                p_diff.append(d); p_n += 1
                if d > 0: p_wins += 1
    return {
        "n1": n1, "n0": n0, "a1": a1, "a0": a0, "sp": (a1 - a0) if (n1 and n0) else np.nan,
        "w1": w1, "w0": w0, "pn": p_n, "pwr": round(p_wins / p_n * 100, 1) if p_n else np.nan,
        "pdiff": round(float(np.mean(p_diff)), 2) if p_n else np.nan,
    }


def check_trunc_zero_drift() -> None:
    f = pd.read_parquet(OUT_DIR / "unified_all11_attention_pit_full.parquet")
    t = pd.read_parquet(OUT_DIR / "unified_all11_attention_pit_trunc_20241231.parquet")
    f24 = f[f["buy_date"] <= "2024-12-31"].sort_values(["strategy", "buy_date", "code6"]).reset_index(drop=True)
    t24 = t.sort_values(["strategy", "buy_date", "code6"]).reset_index(drop=True)
    assert len(f24) == len(t24), f"Row mismatch: {len(f24)} vs {len(t24)}"
    att_cols = [c for c in f24.columns if c.startswith(("zsxq_", "brok_", "lhb_", "zt_", "fund_", "top50_", "hn_", "bt_", "sv_", "amt_ratio", "rzye_"))]
    drifts = {}
    for c in att_cols:
        a = pd.to_numeric(f24[c], errors="coerce").to_numpy(float)
        b = pd.to_numeric(t24[c], errors="coerce").to_numpy(float)
        diff = np.nanmax(np.abs(np.where(np.isnan(a) & np.isnan(b), 0.0, a - b)))
        if diff > 1e-6 or np.isnan(diff):
            drifts[c] = float(diff) if np.isfinite(diff) else -1.0
    print(f"=== 2024-12-31 截断零漂移检验 (rows={len(f24)}, cols={len(att_cols)}) ===")
    print("  DRIFTS:", "ZERO_DRIFT (100% PASS)" if not drifts else drifts)


def main() -> None:
    check_trunc_zero_drift()
    df = pd.read_parquet(OUT_DIR / "unified_all11_attention_pit_full.parquet")
    flags = build_signal_flags(df)
    rows = []
    strats = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_fangong",
              "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_5ban", "s_duli_20cm"]
    for st in strats:
        gp = df[(df["strategy"] == st) & df["is_pass"]].copy()
        is_t0 = st in ("s_5ban", "s_duli_20cm")
        for fid, (fser, zonly) in flags.items():
            s = fser.loc[gp.index]
            if is_t0:
                st_all = _split_stats(gp, s)
                rows.append({"strategy": st, "sig": fid, "zonly": zonly,
                             "dev_n1": 0, "dev_n0": 0, "dev_sp": np.nan, "dev_w1": np.nan, "dev_w0": np.nan,
                             "z16_n1": st_all["n1"], "z16_n0": st_all["n0"], "z16_sp": st_all["sp"], "z16_w1": st_all["w1"], "z16_w0": st_all["w0"],
                             "o26_n1": st_all["n1"], "o26_n0": st_all["n0"], "o26_sp": st_all["sp"], "o26_w1": st_all["w1"], "o26_w0": st_all["w0"],
                             "pn": st_all["pn"], "pwr": st_all["pwr"], "pdiff": st_all["pdiff"], "same_dir": True})
                continue
            m_dev = (gp["buy_date"] < "2026-01-01") & (gp["zsxq_win"].eq(1) if zonly else True)
            m_z16 = gp["buy_date"] >= "2025-05-15"
            m_26 = gp["buy_date"] >= "2026-01-01"
            sd = _split_stats(gp[m_dev], s[m_dev])
            sz = _split_stats(gp[m_z16], s[m_z16])
            so = _split_stats(gp[m_26], s[m_26])
            sa = _split_stats(gp[m_z16] if zonly else gp, s[m_z16] if zonly else s)
            same = (pd.notna(sd["sp"]) and pd.notna(so["sp"]) and (sd["sp"] * so["sp"] > 0))
            rows.append({"strategy": st, "sig": fid, "zonly": zonly,
                         "dev_n1": sd["n1"], "dev_n0": sd["n0"], "dev_sp": round(sd["sp"], 2) if pd.notna(sd["sp"]) else np.nan,
                         "dev_w1": round(sd["w1"], 1) if pd.notna(sd["w1"]) else np.nan, "dev_w0": round(sd["w0"], 1) if pd.notna(sd["w0"]) else np.nan,
                         "z16_n1": sz["n1"], "z16_n0": sz["n0"], "z16_sp": round(sz["sp"], 2) if pd.notna(sz["sp"]) else np.nan,
                         "z16_w1": round(sz["w1"], 1) if pd.notna(sz["w1"]) else np.nan, "z16_w0": round(sz["w0"], 1) if pd.notna(sz["w0"]) else np.nan,
                         "o26_n1": so["n1"], "o26_n0": so["n0"], "o26_sp": round(so["sp"], 2) if pd.notna(so["sp"]) else np.nan,
                         "o26_w1": round(so["w1"], 1) if pd.notna(so["w1"]) else np.nan, "o26_w0": round(so["w0"], 1) if pd.notna(so["w0"]) else np.nan,
                         "pn": sa["pn"], "pwr": sa["pwr"], "pdiff": sa["pdiff"], "same_dir": same})

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "layer1_all11_signal_matrix.csv", index=False)
    print(f"\nSaved layer1_all11_signal_matrix.csv ({len(res)} rows)")
    print("\n=== LAYER 1 跨期同向显著信号精选 (DEV 与 2026 OOS 同向, min_N>=3, |spread|>=1.5pp) ===")
    for st in strats:
        sub = res[res["strategy"] == st].copy()
        if st in ("s_5ban", "s_duli_20cm"):
            hit = sub[(sub["o26_n1"] >= 3) & (sub["o26_n0"] >= 3) & (sub["o26_sp"].abs() >= 3.0)].sort_values("o26_sp", ascending=False)
        else:
            hit = sub[sub["same_dir"] & (sub["dev_n1"] >= 3) & (sub["dev_n0"] >= 3) & (sub["o26_n1"] >= 3) & (sub["o26_n0"] >= 3) & (sub["dev_sp"].abs() >= 1.5) & (sub["o26_sp"].abs() >= 1.5)].copy()
            hit["score_sort"] = hit["dev_sp"].abs() + hit["o26_sp"].abs()
            hit = hit.sort_values("score_sort", ascending=False)
        print(f"\n[{st}] 达标同向信号={len(hit)}")
        for r in hit.head(10).itertuples(index=False):
            print(f"  {r.sig:18s} | DEV({r.dev_n1:3d}/{r.dev_n0:3d})={r.dev_sp:+6.2f}pp WR({r.dev_w1}/{r.dev_w0}) | Z16={r.z16_sp:+6.2f}pp | O26({r.o26_n1:3d}/{r.o26_n0:3d})={r.o26_sp:+6.2f}pp WR({r.o26_w1}/{r.o26_w0}) | pair({r.pn})={r.pwr}%({r.pdiff})")


if __name__ == "__main__":
    main()
