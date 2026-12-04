#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""R6 Deep Diagnostics (strictly <= 2025-06-30, ZERO VAULT!): check why 10CM_HIT_ZT dragged in 2023 & why 20CM_HIT_ZT had variance drag in 24Q4-25H1."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
import _engine as eng
import step3b_r4_to_r6_and_val as s3b


def main():
    ctx = eng.build_pit_context("2025-06-30")
    df_tr = pd.read_parquet(CACHE_DIR / "mother_pool_trunc2024.parquet")
    df_full = pd.read_parquet(CACHE_DIR / "mother_pool_full_230plus.parquet")
    df_25h1 = df_full[(df_full["buy_date"] >= "2025-01-01") & (df_full["buy_date"] <= "2025-06-30")].copy()
    del df_full
    df = pd.concat([df_tr[df_tr["buy_date"] <= "2024-12-31"], df_25h1], ignore_index=True)
    del df_tr, df_25h1
    df["buy_ti"] = df["buy_date"].map(ctx["d2i"]).astype(np.int32)
    df["j"] = df["code6"].map(ctx["c2j"]).astype(np.int32)

    # 1. 10CM_HIT_ZT R6 thr>=77 autopsy: compare winners vs broken disasters in IS
    p10 = df[(df["is_20cm"] == 0) & df["buy_touch_zt"]].copy().reset_index(drop=True)
    p10["sc_r4"] = s3b.score_10cm_hitz_r4(p10)
    sub10 = p10[(p10["sc_r4"] >= 77.0) & (p10["buy_date"] <= "2023-12-31")].copy()
    sub10["r80"] = sub10["r_touch_ztext"] - 0.0050
    print(f"=== [10CM_HIT_ZT R6 thr>=77 IS (n={len(sub10)}): Sealed vs Broken] ===")
    print(sub10.groupby("buy_is_zt").agg(n=("r80","count"), mean=("r80",lambda x: round(x.mean()*100,2)), min=("r80",lambda x: round(x.min()*100,2)), wr=("r80",lambda x: round((x>0).mean()*100,1))))
    # Check which features inside sub10 (thr>=77) STILL predict bad broken disasters in IS!
    print("  IS sub10 (>=77) correlations with r80 & buy_is_zt:")
    cand_cols = ["best_sub_t4_nb","any_bcn08","any_q1","best_sub_sp","best_sub_cw","best_sub_diff","best_sub_rel5","best_sub_rel10","t_pion_cnt_t1","t_pion_hiop_0925","t_pion_yizi_0925","t_nonzt_hiop_0925","buy_op_ret","buy_op_vs_theme","t_sub_op_rank_pct","amt_yi","amt_ratio_20d","turn_pct","real_turn_pct","lock_top10_pct","real_free_mcap_yi","zt_cnt_60d","days_since_prev_zt","last_zt_reopen_cnt","ret","prev_ret","dist_ma20","dist_ma60","pos_60d_box","upper_shadow_pct","lower_shadow_pct","kpl_add_20d","ir_qa_20d","mainop_max_rev_pct","ih_surge_5v60","ih_inst_minus_retail"]
    rows = []
    for c in cand_cols:
        v = pd.to_numeric(sub10[c], errors="coerce").fillna(0.0).to_numpy(float)
        if np.std(v) < 1e-9: continue
        q20, q80 = np.quantile(v, [0.2, 0.8])
        if q80 <= q20:
            hi = sub10[v > np.median(v)]; lo = sub10[v <= np.median(v)]
        else:
            hi = sub10[v >= q80]; lo = sub10[v <= q20]
        if len(hi)>=20 and len(lo)>=20:
            rows.append({"col":c, "hi_m":round(hi["r80"].mean()*100,2), "lo_m":round(lo["r80"].mean()*100,2), "diff":round((hi["r80"].mean()-lo["r80"].mean())*100,2), "hi_seal":round(hi["buy_is_zt"].mean()*100,1), "lo_seal":round(lo["buy_is_zt"].mean()*100,1)})
    print(pd.DataFrame(rows).sort_values("diff", key=abs, ascending=False).head(15).to_string(index=False))

    # 2. 20CM_HIT_ZT R6 thr>=74 in IS vs VAL (check what happened in VAL_EX924 & 24Q4_25H1)
    p20 = df[(df["is_20cm"] == 1) & df["buy_touch_zt"]].copy().reset_index(drop=True)
    p20["sc_r4"] = s3b.score_20cm_hitz_r4(p20)
    sub20_val = p20[(p20["sc_r4"] >= 74.0) & (p20["buy_date"] >= "2024-01-01")].copy()
    sub20_val["r80"] = (sub20_val["r_touch_ztext"] - 0.0050) * 100
    print(f"\n=== [20CM_HIT_ZT R6 thr>=74 VAL trades (n={len(sub20_val)}): Worst 12 & Best 10] ===")
    cols_v = ["buy_date","code6","name","best_sub_id_nb","r80","buy_is_zt","sc_r4","best_sub_t4_nb","any_bcn08","best_sub_bcn08_net","dist_ma5","pos_20d_box","ret","buy_op_ret","real_free_mcap_yi","t_is_friday"]
    print(sub20_val.sort_values("r80").head(12)[cols_v].to_string(index=False))

    # Check 20CM_HIT_ZT pillar correlation on IS vs VAL inside top-half (sc_r4>=68)
    sub20_pre = p20[p20["sc_r4"] >= 68.0].copy()
    sub20_pre["r80"] = sub20_pre["r_touch_ztext"] - 0.0050
    m_is = sub20_pre["buy_date"] <= "2023-12-31"
    m_vl = (sub20_pre["buy_date"] >= "2024-01-01") & (~((sub20_pre["buy_date"] >= "2024-09-24") & (sub20_pre["buy_date"] <= "2024-10-10")))
    print(f"\n=== [20CM_HIT_ZT (sc_r4>=68) Feature Check IS (n={m_is.sum()}) vs VAL_EX924 (n={m_vl.sum()})] ===")
    for nm, cm in [
        ("any_bcn08==1", sub20_pre["any_bcn08"]==1),
        ("best_sub_bcn08_net>=1.0", sub20_pre["best_sub_bcn08_net"]>=1.0),
        ("best_sub_t4_nb>=65", sub20_pre["best_sub_t4_nb"]>=65),
        ("any_q1==1", sub20_pre["any_q1"]==1),
        ("t_is_friday==1", sub20_pre["t_is_friday"]==1),
        ("buy_op_ret in [-2%,+6%]", (sub20_pre["buy_op_ret"]>=-0.02)&(sub20_pre["buy_op_ret"]<=0.06)),
        ("buy_op_ret in [+1%,+7%]", (sub20_pre["buy_op_ret"]>=0.01)&(sub20_pre["buy_op_ret"]<=0.07)),
        ("pos_20d_box<=0.65", sub20_pre["pos_20d_box"]<=0.65),
        ("dist_ma5<=0.02", sub20_pre["dist_ma5"]<=0.02),
        ("ret<=0.02", sub20_pre["ret"]<=0.02),
        ("real_free_mcap<=40", sub20_pre["real_free_mcap_yi"].fillna(999)<=40),
        ("t_sub_op_rank_pct>=0.7", sub20_pre["t_sub_op_rank_pct"]>=0.7),
        ("amt_yi>=1.5", sub20_pre["amt_yi"]>=1.5),
        ("lock_top10_pct>=40", sub20_pre["lock_top10_pct"].fillna(0)>=40),
        ("mainop_max_rev_pct>=50", sub20_pre["mainop_max_rev_pct"]>=50),
    ]:
        g_is = sub20_pre[m_is & cm]; g_vl = sub20_pre[m_vl & cm]
        print(f"  {nm:26s} | IS: n={len(g_is):3d}, seal={g_is['buy_is_zt'].mean()*100:4.1f}%, m={g_is['r80'].mean()*100:+5.2f}% | VAL: n={len(g_vl):3d}, seal={g_vl['buy_is_zt'].mean()*100:4.1f}%, m={g_vl['r80'].mean()*100:+5.2f}%")

if __name__ == "__main__":
    main()
