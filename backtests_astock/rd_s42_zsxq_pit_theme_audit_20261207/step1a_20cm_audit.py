#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 1A: Strict PIT audit of astock2 ZSXQ theme upgrade on 3 independent 20cm legs (L4, L2, L1)."""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))
from _pit_zsxq_lib import ZsxqPitLookup  # noqa: E402

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
B2_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_20cm_audit_20261204/_cache/leg_audit_cache.pkl"
B1_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl"


def eval_daily_pick(df: pd.DataFrame, score_col: str, ret_col: str, keep_mask: np.ndarray, thr: float = 70.0):
    sub = df[keep_mask & (df[score_col] >= thr) & df[ret_col].notna()].copy()
    if len(sub) == 0:
        return {"dev_n": 0, "dev_x30": 1.0, "dev_x80": 1.0, "dev_wr": 0.0, "dev_avg": 0.0,
                "oos_n": 0, "oos_x30": 1.0, "oos_x80": 1.0, "oos_wr": 0.0, "oos_avg": 0.0}
    sub["tie"] = sub["prev_amt_yi"].fillna(0) if "prev_amt_yi" in sub.columns else 0.0
    picks = sub.sort_values(["dt_s", score_col, "tie"], ascending=[True, False, False]).drop_duplicates("dt_s", keep="first")
    out = {}
    for tag, m in [("dev", picks["dt_s"] < "2026-01-01"), ("oos", picks["dt_s"] >= "2026-01-01")]:
        r = picks.loc[m, ret_col].astype(float).values
        out[f"{tag}_n"] = int(len(r))
        out[f"{tag}_x30"] = round(float(np.prod(1.0 + r)) if len(r) else 1.0, 3)
        out[f"{tag}_x80"] = round(float(np.prod(1.0 + r - 0.005)) if len(r) else 1.0, 3)
        out[f"{tag}_wr"] = round(float((r > 0).mean() * 100) if len(r) else 0.0, 1)
        out[f"{tag}_avg"] = round(float(r.mean() * 100) if len(r) else 0.0, 2)
    return out


def main():
    lut = ZsxqPitLookup()
    b2 = pickle.load(open(B2_PATH, "rb"))
    b1 = pickle.load(open(B1_PATH, "rb"))
    cal = [str(x)[:10] for x in b1["cal"]]
    p1k = pd.Series(np.cumprod(1.0 + np.nan_to_num(np.asarray(b1["c1k"], dtype=float))), index=cal)
    c1k_below_pit = (p1k < p1k.rolling(20).mean()).shift(1).fillna(False).to_dict()

    l4_s42 = b2["l4_s42_cache"].copy()
    l4_s42["dt_s"] = l4_s42["dt"].astype(str).str[:10]
    l4_s42["c6"] = l4_s42["c6"].astype(str).str.zfill(6)

    rows = []
    for leg, ret_col, sc_col, has_ov_gate in [
        ("L4_V11_DeepOpen", "v11_4b_ret_030", "score_uni", True),
        ("L2_Inst", "simp_ret_030", "score_uni", False),
        ("L1_LowOpen", "s4_ret_030", "score_uni", True),
    ]:
        df = b2["leg_feat_dfs"][leg].copy()
        df["dt_s"] = df["dt"].astype(str).str[:10]
        df["c6"] = df["c6"].astype(str).str.zfill(6)
        df = df[df["dt_s"] >= "2025-02-14"].reset_index(drop=True)
        df = lut.attach(df, "dt_s", "c6")
        df["c1k_below"] = df["dt_s"].map(c1k_below_pit).fillna(False).astype(bool)
        df["old_ov"] = df["c6"].isin(lut.old_overseas)

        if leg == "L4_V11_DeepOpen":
            import re
            re_trad = re.compile(r"建材|家居|装饰|食品|饮料|纺织|服装|农业|畜牧|养殖|零售|百货|商贸|地产|物业|煤炭|钢铁|水泥|水务|环保|燃气|旅游|酒店|餐饮|影视|传媒")
            re_bio = re.compile(r"生物|基因|医药|制药|医疗|药业|康泰|诊断|疫苗")
            nm_s = df["name"].astype(str) if "name" in df.columns else pd.Series("", index=df.index)
            fc_s = df["fund_cnt"].fillna(0).astype(float) if "fund_cnt" in df.columns else pd.Series(0.0, index=df.index)
            b2_hit = nm_s.str.contains(re_trad, regex=True) | (nm_s.str.contains(re_bio, regex=True) & (fc_s < 15))
            b2_ok = (~b2_hit).values
            df["b1_pen"] = np.minimum(8.0, 4.0 * df["b1_250"].fillna(0.0)) if "b1_250" in df.columns else 0.0
            df["s42_score"] = df[sc_col].astype(float) - df["b1_pen"]
            base_keep = b2_ok & (~(df["c1k_below"] & df["old_ov"])).values
        elif leg == "L1_LowOpen":
            df["s42_score"] = df[sc_col].astype(float)
            base_keep = (~(df["c1k_below"] & df["old_ov"])).values
        else:
            df["s42_score"] = df[sc_col].astype(float)
            base_keep = np.ones(len(df), dtype=bool)

        variants = [("M0_S42_Base", df["s42_score"].values, base_keep)]
        if has_ov_gate:
            variants.append(("V1_OvGate_WideK3", df["s42_score"].values, base_keep & (~(df["c1k_below"] & df["pit_ov_k3_wide"])).values))
            variants.append(("V2_OvGate_NarrowK5", df["s42_score"].values, base_keep & (~(df["c1k_below"] & df["pit_ov_k5_narrow"])).values))
        if leg == "L4_V11_DeepOpen":
            b2_exempt = (b2_ok | df["pit_cross_upgrade"].values) & (~(df["c1k_below"] & df["old_ov"])).values
            variants.append(("V3_B2_Exempt_CrossUpg", df["s42_score"].values, b2_exempt))
        variants.extend([
            ("V4_Bonus_K3_+4", df["s42_score"].values + np.where(df["pit_k3_cnt"] >= 1, 4.0, 0.0), base_keep),
            ("V5_Penalty_K3_-4", df["s42_score"].values - np.where(df["pit_k3_cnt"] >= 1, 4.0, 0.0), base_keep),
            ("V6_Bonus_CrossUpg_+5", df["s42_score"].values + np.where(df["pit_cross_upgrade"], 5.0, 0.0), base_keep),
            ("V7_Penalty_MultiTag5_-4", df["s42_score"].values - np.where(df["pit_k3_cnt"] >= 5, 4.0, 0.0), base_keep),
            ("V8_Filter_MustK3", df["s42_score"].values, base_keep & (df["pit_k3_cnt"] >= 1).values),
        ])
        print(f"\n=== 20CM LEG: {leg} (rows={len(df)}) ===")
        for vname, sc_arr, km in variants:
            df["__sc"] = sc_arr
            st = eval_daily_pick(df, "__sc", ret_col, km, thr=70.0)
            st.update({"leg": leg, "variant": vname})
            rows.append(st)
            print(f"  {vname:24s} | DEV: {st['dev_n']:3d}t WR {st['dev_wr']:4.1f}% avg {st['dev_avg']:+5.2f}% 30bp={st['dev_x30']:6.2f}x 80bp={st['dev_x80']:6.2f}x | OOS: {st['oos_n']:3d}t WR {st['oos_wr']:4.1f}% avg {st['oos_avg']:+5.2f}% 30bp={st['oos_x30']:6.2f}x 80bp={st['oos_x80']:6.2f}x")

    pd.DataFrame(rows).to_csv(DIR / "part1_20cm_showdown.csv", index=False)


if __name__ == "__main__":
    main()
