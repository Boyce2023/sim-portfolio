#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_branch_layer1_audit.py — Attach 3 new PIT attention + 2 strict-fund cols & run 5-branch Layer 1 audit."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = Path(__file__).resolve().parent
CAND_PQ = ROOT / "sim-portfolio/backtests_astock2/fund_all_signals_l47_20261209/cand_pool_f5a.parquet"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import attention_pit_lib as apl  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
BRANCHES = ["POL", "US", "SG", "PB", "ROT"]


def build_cand_with_attention(cutoff: str = "2026-12-01") -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    df = pd.read_parquet(CAND_PQ)
    ds = df["date"].astype(str).to_numpy()
    c6 = df["code6"].astype(str).str.zfill(6).to_numpy()
    rfm = np.where(np.isfinite(df["rfm_yi"]), df["rfm_yi"].to_numpy(np.float32), df["fmv_yi"].to_numpy(np.float32))
    all_idx = np.arange(len(df), dtype=np.int32)

    hn_d = apl.attach_holder_num_pit(ds, c6, all_idx, cutoff)
    bt_d = apl.attach_block_trade_pit(ds, c6, all_idx, rfm, cutoff)
    sv_d, sv_cov = apl.attach_inst_survey_pit(ds, c6, all_idx, cutoff)
    sf_d = apl.load_strict_fund_cols(ds, c6, cutoff)

    for grp in (hn_d, bt_d, sv_d, sf_d):
        for k, v in grp.items():
            df[k] = v

    # Derived composite states for Layer 1 binning
    no_ipo = (df["hn_pre_num"] >= 100.0) & (df["listed_days"] >= 120.0)
    df["hn_chg_clean"] = np.where(no_ipo, df["hn_chg_pct"], np.nan).astype(np.float32)
    df["fc_stale_zero"] = ((df["w10_fc"] > 0.0) & (df["fc_strict"] == 0.0)).astype(np.int8)
    out_pq = OUT_DIR / "cand_pool_f5a_att.parquet"
    df.to_parquet(out_pq, index=False)
    print(f"[Step1] Built {out_pq.name} ({len(df)} rows) in {time.time()-t0:.1f}s | survey_cov={sv_cov}")
    return df, sv_cov


def _eval_bins(df: pd.DataFrame, col_b: pd.Series, order: list[str], meta: dict[str, Any]) -> list[dict[str, Any]]:
    sub = df.copy()
    sub["_b"] = col_b
    sub = sub[sub["_b"].notna() & sub["ret_t10"].notna()]
    if len(sub) < 5:
        return []
    rows = []
    for k in order:
        g = sub[sub["_b"] == k]
        if len(g) == 0:
            continue
        g15 = g[g["ret_t15"].notna()]
        gl = g[g["ret_l47"].notna()]
        gw = g[g["wdb10"].notna()]
        wdb_day = float(gw.groupby("date")["wdb10"].mean().mean() * 100.0) if len(gw) else np.nan
        rows.append({
            **meta, "bin": str(k), "n": int(len(g)),
            "t10_mean": round(float(g["ret_t10"].mean() * 100.0), 2),
            "t10_wr": round(float((g["ret_t10"] > 0).mean() * 100.0), 1),
            "t10_ex300": round(float(g["ex300_t10"].mean() * 100.0), 2),
            "t15_mean": round(float(g15["ret_t15"].mean() * 100.0), 2) if len(g15) else np.nan,
            "l47_mean": round(float(gl["ret_l47"].mean() * 100.0), 2) if len(gl) else np.nan,
            "l47_wr": round(float((gl["ret_l47"] > 0).mean() * 100.0), 1) if len(gl) else np.nan,
            "wdb10_day_pp": round(wdb_day, 2) if np.isfinite(wdb_day) else np.nan,
        })
    return rows


def build_factor_series(df: pd.DataFrame) -> list[tuple[str, str, pd.Series, list[str], bool]]:
    """Return list of (src, factor_id, categorical_series, bin_order, oos26_only)."""
    hc = df["hn_chg_clean"]
    s_hn1 = pd.cut(hc, [-1e9, -10.0, -5.0, 10.0, 1e9], labels=["<=-10%", "(-10,-5%]", "(-5,10%)", ">=+10%"])
    s_hn1b = pd.cut(hc, [-1e9, -5.0, 10.0, 1e9], labels=["Conc<=-5%", "Mid(-5,10%)", "Disp>=+10%"])
    s_hn2 = pd.Series(np.where(df["hn_consec2_dec"] == 1, "consec2=1", "0"), index=df.index)
    s_hn3 = pd.Series(np.where(df["hn_fresh60_dec5"] == 1, "fresh60<=-5%", "0"), index=df.index)
    s_hn4 = pd.Series(np.where(df["hn_fresh60_dec10"] == 1, "fresh60<=-10%", "0"), index=df.index)

    s_bt1 = pd.Series(np.where(df["bt_inst_buy_30d"] == 1, "instBuy30=1", "0"), index=df.index)
    s_bt2 = pd.Series(np.where(df["bt_inst_buy_60d"] == 1, "instBuy60=1", "0"), index=df.index)
    s_bt3 = pd.cut(df["bt_inst_rfm_pct_60d"], [-1e9, 1e-6, 0.5, 1e9], labels=["0", "(0,0.5%]", ">0.5%"])

    def _bt_reg(w: int) -> pd.Series:
        reg = np.where(
            df[f"bt_cnt_{w}d"] == 0, "NoBT",
            np.where(df[f"bt_inst_lowdisc_{w}d"] == 1, "InstLowDisc(>=-3%)",
                     np.where(df[f"bt_inst_buy_{w}d"] == 1, "InstDeepDisc(<-3%)",
                              np.where(df[f"bt_deepdisc_noinst_{w}d"] == 1, "NoInstDeepDisc(<=-8%)", "NoInstMild")))
        )
        return pd.Series(reg, index=df.index)

    bt_ord = ["NoBT", "NoInstDeepDisc(<=-8%)", "NoInstMild", "InstDeepDisc(<-3%)", "InstLowDisc(>=-3%)"]

    s_sv1 = pd.cut(df["sv_cnt_30d"], [-1, 0, 1, 999], labels=["0", "1", "2+"])
    s_sv2 = pd.cut(df["sv_cnt_90d"], [-1, 0, 2, 999], labels=["0", "1_2", "3+"])
    s_sv3 = pd.cut(df["sv_org_30d"], [-1, 0, 19, 99999], labels=["0", "1_19", ">=20"])
    s_sv4 = pd.cut(df["sv_org_60d"], [-1, 0, 19, 99999], labels=["0", "1_19", ">=20"])
    s_sv5 = pd.cut(df["sv_org_90d"], [-1, 0, 19, 99999], labels=["0", "1_19", ">=20"])
    sv_rec = np.where(
        (df["sv_days_since"] <= 30) & (df["sv_org_30d"] >= 20), "<=30d&org>=20",
        np.where(df["sv_days_since"] <= 30, "<=30d&org<20",
                 np.where(df["sv_days_since"] <= 90, "(30,90]d", ">90d/never"))
    )
    s_sv6 = pd.Series(sv_rec, index=df.index)
    s_sv7 = pd.cut(df["sv_fund_30d"], [-1, 0, 4, 99999], labels=["0", "1_4", ">=5"])
    s_sv8 = pd.cut(df["sv_fund_90d"], [-1, 0, 9, 99999], labels=["0", "1_9", ">=10"])

    fc_st = np.where(
        df["fc_strict"] > 0, "strict>0",
        np.where(df["w10_fc"] > 0, "stale_cleared(old>0,str=0)", "both=0")
    )
    s_fc1 = pd.Series(fc_st, index=df.index)
    s_fc2 = pd.cut(df["fc_strict"], [-1, 0, 7, 29, 89, 99999], labels=["0", "1_7", "8_29", "30_89", "90+"])
    s_pm1 = pd.Series(np.where(df["pm_curr_yr"] >= 2, "2+", np.where(df["pm_curr_yr"] == 1, "1", "0")), index=df.index)
    s_pm2 = pd.Series(np.where(df["pm_curr_yr"] >= 1, ">=1", "0"), index=df.index)

    return [
        ("HolderNum", "HN1_chg_clean", s_hn1, ["<=-10%", "(-10,-5%]", "(-5,10%)", ">=+10%"], False),
        ("HolderNum", "HN1b_conc_disp", s_hn1b, ["Conc<=-5%", "Mid(-5,10%)", "Disp>=+10%"], False),
        ("HolderNum", "HN2_consec2_dec", s_hn2, ["0", "consec2=1"], False),
        ("HolderNum", "HN3_fresh60_dec5", s_hn3, ["0", "fresh60<=-5%"], False),
        ("HolderNum", "HN4_fresh60_dec10", s_hn4, ["0", "fresh60<=-10%"], False),
        ("BlockTrade", "BT1_inst_buy_30d", s_bt1, ["0", "instBuy30=1"], False),
        ("BlockTrade", "BT2_inst_buy_60d", s_bt2, ["0", "instBuy60=1"], False),
        ("BlockTrade", "BT3_inst_rfm60", s_bt3, ["0", "(0,0.5%]", ">0.5%"], False),
        ("BlockTrade", "BT4_regime_30d", _bt_reg(30), bt_ord, False),
        ("BlockTrade", "BT5_regime_60d", _bt_reg(60), bt_ord, False),
        ("InstSurvey", "SV1_cnt_30d", s_sv1, ["0", "1", "2+"], False),
        ("InstSurvey", "SV2_cnt_90d", s_sv2, ["0", "1_2", "3+"], False),
        ("InstSurvey", "SV3_org_30d", s_sv3, ["0", "1_19", ">=20"], False),
        ("InstSurvey", "SV4_org_60d", s_sv4, ["0", "1_19", ">=20"], False),
        ("InstSurvey", "SV5_org_90d", s_sv5, ["0", "1_19", ">=20"], False),
        ("InstSurvey", "SV6_recency", s_sv6, [">90d/never", "(30,90]d", "<=30d&org<20", "<=30d&org>=20"], False),
        ("InstSurvey", "SV7_fund30_26", s_sv7, ["0", "1_4", ">=5"], True),
        ("InstSurvey", "SV8_fund90_26", s_sv8, ["0", "1_9", ">=10"], True),
        ("FundStrict", "FC1_stale_zero", s_fc1, ["both=0", "stale_cleared(old>0,str=0)", "strict>0"], False),
        ("FundStrict", "FC2_strict_fc", s_fc2, ["0", "1_7", "8_29", "30_89", "90+"], False),
        ("Top50PM_CY", "PM1_curr_yr", s_pm1, ["0", "1", "2+"], False),
        ("Top50PM_CY", "PM2_curr_yr_ge1", s_pm2, ["0", ">=1"], False),
    ]


def main() -> None:
    df, _ = build_cand_with_attention("2026-12-01")
    cln = df[df["buy_ok"] & df["gap_ok"] & (~df["is_924"]) & (~df["rot_veto"])].copy()
    grp_m = cln.groupby(["date", "branch"])["ret_t10"].transform("mean")
    grp_n = cln.groupby(["date", "branch"])["ret_t10"].transform("count")
    cln["wdb10"] = np.where(grp_n >= 2, cln["ret_t10"] - grp_m, np.nan)

    factors = build_factor_series(cln)
    all_rows: list[dict[str, Any]] = []

    for br in BRANCHES:
        sub_br = cln[cln["branch"] == br]
        pools = [("ELIG", sub_br), ("SC85", sub_br[sub_br["sc0"] >= 85.0]), ("PASS95", sub_br[sub_br["pass95"]])]
        for pnm, pu in pools:
            splits = [
                ("DEV5Y", (pu["date"] >= "2021-01-04") & (pu["date"] <= "2025-12-31")),
                ("OOS26", (pu["date"] >= "2026-01-01") & (pu["date"] <= "2026-12-01")),
            ]
            for sp_nm, sp_m in splits:
                part = pu[sp_m]
                if len(part) < 5:
                    continue
                for src, fid, ser, order, oos_only in factors:
                    if oos_only and sp_nm != "OOS26":
                        continue
                    meta = {"branch": br, "pool": pnm, "split": sp_nm, "src": src, "factor": fid}
                    all_rows.extend(_eval_bins(part, ser.loc[part.index], order, meta))

    res = pd.DataFrame(all_rows)
    res.to_csv(OUT_DIR / "layer1_branch_matrix.csv", index=False)
    print(f"Saved layer1_branch_matrix.csv ({len(res)} rows).")

    # Concise summary across key ELIG & PASS95 comparisons per branch
    sum_rows = []
    for (br, pnm, src, fid), g in res.groupby(["branch", "pool", "src", "factor"], sort=False):
        gd = g[g["split"] == "DEV5Y"]
        go = g[g["split"] == "OOS26"]
        if len(gd) >= 2:
            d0, d1 = gd.iloc[0], gd.iloc[-1]
            d_sp = round(float(d1["t10_mean"] - d0["t10_mean"]), 2)
            d_wdb = round(float(d1["wdb10_day_pp"] - d0["wdb10_day_pp"]), 2) if np.isfinite(d1["wdb10_day_pp"]) and np.isfinite(d0["wdb10_day_pp"]) else np.nan
            d_str = f"{d0['bin']}({d0['n']},{d0['t10_mean']:+.2f}%)->{d1['bin']}({d1['n']},{d1['t10_mean']:+.2f}%) [d={d_sp:+.2f}pp,wdb={d_wdb:+.2f}]"
        else:
            d_sp, d_wdb, d_str = np.nan, np.nan, "NA"
        if len(go) >= 2:
            o0, o1 = go.iloc[0], go.iloc[-1]
            o_sp = round(float(o1["t10_mean"] - o0["t10_mean"]), 2)
            o_str = f"{o0['bin']}({o0['n']},{o0['t10_mean']:+.2f}%)->{o1['bin']}({o1['n']},{o1['t10_mean']:+.2f}%) [d={o_sp:+.2f}pp]"
        else:
            o_sp, o_str = np.nan, "NA"
        sum_rows.append({"branch": br, "pool": pnm, "src": src, "factor": fid, "dev_diff_pp": d_sp, "dev_wdb_pp": d_wdb, "oos_diff_pp": o_sp, "dev_desc": d_str, "oos_desc": o_str})

    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(OUT_DIR / "layer1_branch_summary.csv", index=False)
    for br in BRANCHES:
        print(f"\n=== {br} (ELIG / PASS95 key spreads) ===")
        sb = sdf[(sdf["branch"] == br) & (sdf["pool"].isin(["ELIG", "PASS95"]))]
        for r in sb.itertuples(index=False):
            if pd.notna(r.dev_diff_pp) and (abs(r.dev_diff_pp) >= 1.5 or pd.notna(r.oos_diff_pp) and abs(r.oos_diff_pp) >= 1.5 or r.src in ("FundStrict", "Top50PM_CY")):
                print(f"  {r.pool:6s} | {r.factor:18s} | DEV: {r.dev_desc:52s} | OOS26: {r.oos_desc}")


if __name__ == "__main__":
    main()
