#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""t2_1to2_lhb_dedup_5y.py — Blind Spot 2: 1to2 LHB TRADE_ID 1d-priority dedup vs mixed 3d."""
from __future__ import annotations

import re
import sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_w1 as cw  # noqa: E402

SURF_YZ_PURE = re.compile(r"(?:上塘路|财通.*杭州上塘|佛山|绿景路|苏南|消闲派|国泰(?:君安|海通).*宜昌|开源.*西安西大街)")
THREE_DAY_RE = re.compile(r"(?:三个交易日|连续三|3日|三日)")
P12_PQ = cw.SIM / "backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base/pool_1to2_master_pit.parquet"


def main() -> None:
    ssot = cw.load_ssot()
    hs300 = ssot["hs300_map"]
    s12 = pd.concat([ssot["v2_s62"], ssot["v3_s62"]], ignore_index=True)
    s12 = s12[s12["strategy"] == "1to2"].copy()
    s12["code6"] = s12["code6"].astype(str).str.zfill(6)
    s12["sig_date"] = s12["sig_date"].astype(str).str[:10]
    s12["buy_date"] = s12["buy_date"].astype(str).str[:10]

    p12 = pd.read_parquet(P12_PQ, columns=[
        "buy_date", "exit_date", "sig_date", "code", "name", "net_ret", "orig_score",
        "is_pass_official", "s12_lhb_lh_cnt_d1", "s12_surf_yz_d1", "pool_layer",
    ])
    p12["code6"] = p12["code"].astype(str).str[:6].str.zfill(6)
    p12["buy_date"] = p12["buy_date"].astype(str).str[:10]
    p12["exit_date"] = p12["exit_date"].astype(str).str[:10]
    prev_all = ssot["prev_all"]
    p12["sig_date"] = p12["sig_date"].fillna("").astype(str).str[:10]
    p12.loc[p12["sig_date"] == "", "sig_date"] = p12.loc[p12["sig_date"] == "", "buy_date"].map(lambda d: prev_all.get(d, ""))

    need_dts = set(s12["sig_date"]) | set(p12["sig_date"])
    need_c6 = set(s12["code6"]) | set(p12["code6"])
    lhb = pd.read_parquet(cw.LHB_PQ, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "EXPLANATION", "TRADE_ID"])
    lhb["dt_str"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb["c6"] = lhb["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    sub = lhb[lhb["dt_str"].isin(need_dts) & lhb["c6"].isin(need_c6)].copy()
    sub["is_3d"] = sub["EXPLANATION"].astype(str).str.contains(THREE_DAY_RE, regex=True, na=False)
    sub["tid_s"] = sub["TRADE_ID"].astype(str)

    def _bad(seats: list[str]) -> tuple[int, int]:
        return sum(1 for s in seats if "拉萨" in s), int(any(SURF_YZ_PURE.search(s) for s in seats))

    old_m, d1c_m, d1p_m = {}, {}, {}
    typ_m = {}
    for (dt_s, c6), g in sub.groupby(["dt_str", "c6"], sort=False):
        k = (dt_s, c6)
        old_m[k] = _bad(g.drop_duplicates("OPERATEDEPT_NAME")["OPERATEDEPT_NAME"].astype(str).tolist())
        typ_m[k] = "MIX" if (g["is_3d"].any() and (~g["is_3d"]).any()) else ("3D" if g["is_3d"].all() else "1D")
        g1 = g[~g["is_3d"]]
        if not g1.empty:
            gc = g1[g1["tid_s"] == g1["tid_s"].min()].drop_duplicates("OPERATEDEPT_NAME")
            b1 = _bad(gc["OPERATEDEPT_NAME"].astype(str).tolist())
            d1c_m[k] = b1
            d1p_m[k] = b1
        else:
            d1c_m[k] = (0, 0)
            g3 = g[g["is_3d"]]
            gc3 = g3[g3["tid_s"] == g3["tid_s"].min()].drop_duplicates("OPERATEDEPT_NAME")
            d1p_m[k] = _bad(gc3["OPERATEDEPT_NAME"].astype(str).tolist())

    def annotate(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
        out = []
        for r in df.itertuples(index=False):
            k = (r.sig_date, r.code6)
            om = old_m.get(k, (0, 0))
            m1c = d1c_m.get(k, (0, 0))
            m1p = d1p_m.get(k, (0, 0))
            bo = int(om[0] > 0 or om[1] == 1)
            bc = int(m1c[0] > 0 or m1c[1] == 1)
            bp = int(m1p[0] > 0 or m1p[1] == 1)
            out.append({
                "buy_date": r.buy_date, "exit_date": str(r.exit_date)[:10], "sig_date": r.sig_date,
                "window": cw.assign_window(r.buy_date), "code6": r.code6, "name": str(r.name),
                "net_ret": float(r.net_ret) if pd.notna(r.net_ret) else np.nan,
                "score": float(getattr(r, score_col)) if pd.notna(getattr(r, score_col)) else np.nan,
                "lhb_type": typ_m.get(k, "NONE"),
                "old_lh": om[0], "old_sf": om[1], "bad_old": bo,
                "d1c_lh": m1c[0], "d1c_sf": m1c[1], "bad_1d_canon": bc,
                "d1p_lh": m1p[0], "d1p_sf": m1p[1], "bad_1d_prio": bp,
                "chg_1c": int(bo != bc), "chg_1p": int(bo != bp),
            })
        return pd.DataFrame(out)

    df_s = annotate(s12, "score")
    df_p = annotate(p12, "orig_score")
    df_s.to_csv(cw.OUT_DIR / "t2_1to2_ssot139_lhb_audit.csv", index=False)
    df_p.to_csv(cw.OUT_DIR / "t2_1to2_master703_lhb_diff.csv", index=False)

    print(f"SSOT 139: types={df_s['lhb_type'].value_counts().to_dict()} | bad_old={df_s['bad_old'].sum()} bad_1dc={df_s['bad_1d_canon'].sum()} bad_1dp={df_s['bad_1d_prio'].sum()} | chg_1c={df_s['chg_1c'].sum()} chg_1p={df_s['chg_1p'].sum()}")
    print(f"Master703: types={df_p['lhb_type'].value_counts().to_dict()} | bad_old={df_p['bad_old'].sum()} bad_1dc={df_p['bad_1d_canon'].sum()} bad_1dp={df_p['bad_1d_prio'].sum()} | chg_1c={df_p['chg_1c'].sum()} chg_1p={df_p['chg_1p'].sum()}")

    rows = []
    for src, d in [("SSOT139", df_s), ("MASTER703", df_p)]:
        for tag, mk in [
            ("RESCUED_BY_1DC", (d["bad_old"] == 1) & (d["bad_1d_canon"] == 0)),
            ("RESCUED_BY_1DP", (d["bad_old"] == 1) & (d["bad_1d_prio"] == 0)),
            ("NEW_KILL_1DC", (d["bad_old"] == 0) & (d["bad_1d_canon"] == 1)),
            ("BAD_OLD", d["bad_old"] == 1),
            ("BAD_1DC", d["bad_1d_canon"] == 1),
            ("CLEAN_1DC", (d["lhb_type"] != "NONE") & (d["bad_1d_canon"] == 0)),
        ]:
            sub_d = d[mk]
            for wn, lo, hi in cw.WINDOWS:
                m = cw.calc_d15_metrics(sub_d, hs300, score_col="score", win_lo=lo, win_hi=hi)
                if m["n"] > 0:
                    rows.append({"src": src, "bucket": tag, "window": wn, **m})
    df_d15 = pd.DataFrame(rows)
    df_d15.to_csv(cw.OUT_DIR / "t2_1to2_lhb_d15_comparison.csv", index=False)
    print(df_d15[["src", "bucket", "window", "n", "wr_pct", "mean_pct", "med_pct", "ss_comp_pct", "ss_excess_hs300_pct"]].to_string(index=False))

    # Print exact flipped rows in SSOT139 & MASTER703
    fp_s = df_s[(df_s["chg_1c"] == 1) | (df_s["chg_1p"] == 1)]
    if len(fp_s):
        print("SSOT139_FLIPPED:")
        print(fp_s[["buy_date", "code6", "name", "lhb_type", "old_lh", "old_sf", "d1c_lh", "d1c_sf", "net_ret"]].to_string(index=False))
    fp_p = df_p[(df_p["chg_1c"] == 1)]
    if len(fp_p):
        print(f"MASTER703_FLIPPED_1DC (n={len(fp_p)}):")
        print(fp_p[["buy_date", "code6", "name", "lhb_type", "old_lh", "old_sf", "d1c_lh", "d1c_sf", "net_ret"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
