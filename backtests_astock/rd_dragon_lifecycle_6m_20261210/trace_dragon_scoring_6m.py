#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""trace_dragon_scoring_6m.py — Complete Lifecycle Scoring & Miss Anatomy for All 261 6-Month Dragons."""
from __future__ import annotations
import os, pickle, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache"
W2B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge/_cache_w2b.pkl"
W5B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"
OUT = SIM / "backtests_astock/rd_dragon_lifecycle_6m_20261210"
LO_DT, HI_DT = "2026-06-01", "2026-12-03"


def main():
    t0 = time.time()
    # 0. Sanity check SFC uniqueness + load dragons
    cols = ["date", "code6", "name", "mkt", "is_st", "open", "close", "adj_close", "ret", "open_ret", "amt_yi", "turn_pct", "is_zt", "is_yizi", "is_dt", "streak"]
    sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    s6 = sfc[(sfc["date"] >= LO_DT) & (sfc["date"] <= HI_DT)]
    dup_cnt = int(s6.duplicated(["date", "code6"]).sum())
    print(f"SFC 6m rows={len(s6):,}, dup(date,code6)={dup_cnt}", flush=True)

    dragons = pd.read_csv(OUT / "dragons_6m_universe.csv", dtype={"code6": str})
    dragons["code6"] = dragons["code6"].str.zfill(6)
    d_set = set(dragons["code6"])
    d_info = dragons.set_index("code6").to_dict("index")

    # 1. Load ALL S4.4 uncompeted passed trades + M3 actual main-slot executed ledger
    tr_all = pd.read_csv(SIM / "backtests_astock/rd_pre_board_washout_20261210/s44_all_strategies_washout_trades.csv", dtype={"code6": str})
    tr_all["buy_date"] = tr_all["buy_date"].astype(str).str[:10]
    tr_all["code6"] = tr_all["code6"].astype(str).str.zfill(6)
    tr6 = tr_all[(tr_all["buy_date"] >= LO_DT) & (tr_all["buy_date"] <= HI_DT)].copy()

    led = pd.read_csv(W5B / "fm_trade_ledger_s44.csv", dtype={"code6": str})
    led["buy_date"] = led["buy_date"].astype(str).str[:10]
    led["code6"] = led["code6"].astype(str).str.zfill(6)
    m3_6 = led[(led["model"] == "M3_FINAL_S44_CLEAN_Tier0SZ") & (led["buy_date"] >= LO_DT) & (led["buy_date"] <= HI_DT)].copy()

    # Check dragon capture rates by archetype!
    print("\n=== [1] 半年 261 只游资大牛股 S4.4 召回率与实买统计 (2026.06-2026.12) ===")
    pass_by_c6 = tr6.groupby("code6")["sid"].apply(list).to_dict()
    pass_cnt_c6 = tr6.groupby("code6").size().to_dict()
    buy_by_c6 = m3_6.groupby("code6").apply(lambda g: list(zip(g["buy_date"], g["sid"], (g["net_ret"] * 100).round(1))), include_groups=False).to_dict()
    for arch, g in dragons.groupby("arch"):
        c6s = g["code6"].tolist()
        n_tot = len(c6s)
        n_pass1 = sum(1 for c in c6s if pass_cnt_c6.get(c, 0) >= 1)
        n_pass2 = sum(1 for c in c6s if pass_cnt_c6.get(c, 0) >= 2)
        n_bought = sum(1 for c in c6s if c in buy_by_c6)
        tot_pass_hits = sum(pass_cnt_c6.get(c, 0) for c in c6s)
        tot_buy_hits = sum(len(buy_by_c6.get(c, [])) for c in c6s)
        m3_sub = m3_6[m3_6["code6"].isin(c6s)]
        m3_avg = m3_sub["net_ret"].mean() * 100 if len(m3_sub) else 0.0
        print(f"  {arch:20s}: 牛股数={n_tot:3d} | 策略曾过线={n_pass1:2d}({n_pass1/n_tot*100:4.1f}%) | 过线>=2次={n_pass2:2d} | 总过线次={tot_pass_hits:3d} | M3主仓实买={n_bought:2d}只({tot_buy_hits:2d}笔,均益{m3_avg:+.1f}%) | 全程零命中={n_tot-n_pass1:3d}")

    # Strategy contribution on these 261 dragons
    print("\n=== [2] 哪些策略抓到了这 261 只大牛股 (未占槽通过池 vs M3 实买) ===")
    p_dr = tr6[tr6["code6"].isin(d_set)]
    b_dr = m3_6[m3_6["code6"].isin(d_set)]
    s_cmp = pd.DataFrame({
        "passed_hits": p_dr.groupby("sid").size(),
        "passed_unique_dragons": p_dr.groupby("sid")["code6"].nunique(),
        "passed_avg%": (p_dr.groupby("sid")["net_ret"].mean() * 100).round(2),
        "m3_bought_hits": b_dr.groupby("sid").size(),
        "m3_avg%": (b_dr.groupby("sid")["net_ret"].mean() * 100).round(2),
    }).fillna(0).sort_values("passed_hits", ascending=False)
    print(s_cmp.to_string())

    # 2. Load exact scoring candidate pools (1to2, 2to3, 3to4, 4to5, 20cm L4/L2/L1) for 6m!
    d12 = pickle.load(open(W2A / "w2a_1to2_data.pkl", "rb"))
    d23 = pickle.load(open(W2A / "w2a_2to3_data.pkl", "rb"))
    d34 = pickle.load(open(W2A / "w2a_3to4_data.pkl", "rb"))
    d45 = pickle.load(open(W2A / "w2a_4to5_data.pkl", "rb"))
    d2b = pickle.load(open(W2B, "rb"))

    # Combine df_h + df_tf for 1to2 and 2to3 within LO_DT..HI_DT
    def _prep_12():
        h = d12["df_h"].copy()
        h["bd"] = h["d2_dt"].astype(str).str[:10]
        h["sc"] = h["score_active"].astype(float)
        h["op_ok"] = h["open_in_win"].astype(bool)
        h["op_pct"] = h["d2_o_pct"].astype(float)
        h["passed"] = h["pass_v20"].astype(bool)
        t = d12["df_tf"].copy()
        t["bd"] = t["dt"].astype(str).str[:10]
        t["sc"] = t["sc_kpl"].astype(float)
        t["op_ok"] = t["o_ok"].astype(bool)
        t["op_pct"] = t["open_pct"].astype(float)
        t["passed"] = t["passed_v18"].astype(bool)
        common_c = list(set(h.columns) & set(t.columns))
        x = pd.concat([h[common_c], t[common_c]], ignore_index=True)
        x["c6"] = x["c6"].astype(str).str.zfill(6)
        return x[(x["bd"] >= LO_DT) & (x["bd"] <= HI_DT)].drop_duplicates(["bd", "c6"])

    c12 = _prep_12()
    c23_h = d23["df_h"].copy(); c23_h["bd"] = c23_h["dt"].astype(str).str[:10]
    c23_t = d23["df_tf"].copy(); c23_t["bd"] = c23_t["dt"].astype(str).str[:10]
    c23_cols = list(set(c23_h.columns) & set(c23_t.columns))
    c23 = pd.concat([c23_h[c23_cols], c23_t[c23_cols]], ignore_index=True)
    c23["c6"] = c23["c6"].astype(str).str.zfill(6)
    c23 = c23[(c23["bd"] >= LO_DT) & (c23["bd"] <= HI_DT)].drop_duplicates(["bd", "c6"])

    c34 = d34["df_all"].copy()
    c34["bd"] = c34["dt"].astype(str).str[:10]; c34["c6"] = c34["c6"].astype(str).str.zfill(6)
    c34 = c34[(c34["bd"] >= LO_DT) & (c34["bd"] <= HI_DT)]

    c45 = d45["df_all"].copy()
    c45["bd"] = c45["dt"].astype(str).str[:10]; c45["c6"] = c45["c6"].astype(str).str.zfill(6)
    c45 = c45[(c45["bd"] >= LO_DT) & (c45["bd"] <= HI_DT)]

    # Build lookup dicts for quick day-by-day dragon lifecycle reconstruction
    lu12 = {(r.bd, r.c6): r._asdict() for r in c12.itertuples(index=False)}
    lu23 = {(r.bd, r.c6): r._asdict() for r in c23.itertuples(index=False)}
    lu34 = {(r.bd, r.c6): r._asdict() for r in c34.itertuples(index=False)}
    lu45 = {(r.bd, r.c6): r._asdict() for r in c45.itertuples(index=False)}

    # 20cm pools
    lu20 = {}
    for leg in ("l4", "l2", "l1"):
        df2 = d2b[leg].copy()
        df2["bd"] = df2["dt"].astype(str).str[:10]; df2["c6"] = df2["c6"].astype(str).str.zfill(6)
        df2 = df2[(df2["bd"] >= LO_DT) & (df2["bd"] <= HI_DT)]
        lu20[leg] = {(r.bd, r.c6): r._asdict() for r in df2.itertuples(index=False)}

    # 3. Stage-by-stage miss anatomy on ALL 10cm dragons (1to2, 2to3, 3to4, 4to5)
    print("\n=== [3] 10cm 大牛股各板位打分与被杀原因全景 (对比同期非牛股胜率防事后诸葛) ===")
    # 3a. 1to2 anatomy on dragons vs non-dragons
    c12_dr = c12[c12["c6"].isin(d_set)]
    c12_nd = c12[~c12["c6"].isin(d_set)]
    print(f"\n[1to2 半年候选池] 牛股出现={len(c12_dr)}次(过线={int(c12_dr['passed'].sum())}), 非牛股={len(c12_nd)}次(过线={int(c12_nd['passed'].sum())})")
    for lbl, m_dr, m_nd in [
        ("开盘出窗口(!op_ok)", ~c12_dr["op_ok"], ~c12_nd["op_ok"]),
        ("低开<0%或高开>7.8%", (c12_dr["op_pct"] < 0.022) | (c12_dr["op_pct"] > 0.078), (c12_nd["op_pct"] < 0.022) | (c12_nd["op_pct"] > 0.078)),
        ("未过common_ok硬门", ~c12_dr["common_ok"].astype(bool), ~c12_nd["common_ok"].astype(bool)),
        ("过硬门但总分<thr", c12_dr["common_ok"].astype(bool) & c12_dr["op_ok"] & (c12_dr["sc"] < c12_dr["thr_vec"]), c12_nd["common_ok"].astype(bool) & c12_nd["op_ok"] & (c12_nd["sc"] < c12_nd["thr_vec"])),
        ("总分差<=20分擦边(thr-20..thr)", c12_dr["common_ok"].astype(bool) & c12_dr["op_ok"] & (c12_dr["sc"] >= c12_dr["thr_vec"] - 20) & (c12_dr["sc"] < c12_dr["thr_vec"]), c12_nd["common_ok"].astype(bool) & c12_nd["op_ok"] & (c12_nd["sc"] >= c12_nd["thr_vec"] - 20) & (c12_nd["sc"] < c12_nd["thr_vec"])),
    ]:
        print(f"  {lbl:28s}: 牛股命中={int(m_dr.sum()):3d} ({m_dr.mean()*100:4.1f}%) | 非牛股命中={int(m_nd.sum()):4d} ({m_nd.mean()*100:4.1f}%)")
    # Top negative deductions on dragon 1to2 candidates that passed op_ok & common_ok but failed score
    fail12_dr = c12_dr[c12_dr["common_ok"].astype(bool) & c12_dr["op_ok"] & (c12_dr["sc"] < c12_dr["thr_vec"])]
    fail12_nd = c12_nd[c12_nd["common_ok"].astype(bool) & c12_nd["op_ok"] & (c12_nd["sc"] < c12_nd["thr_vec"])]
    fcols12 = [c for c in c12.columns if c.startswith("f_")]
    pen12 = []
    for fc in fcols12:
        if pd.api.types.is_numeric_dtype(fail12_dr[fc]):
            mdr = float(fail12_dr[fc].fillna(0).mean()) if len(fail12_dr) else 0.0
            mnd = float(fail12_nd[fc].fillna(0).mean()) if len(fail12_nd) else 0.0
            n_neg = int((fail12_dr[fc].fillna(0) < 0).sum())
            if mdr < -2.0 or n_neg >= 15:
                pen12.append((fc, round(mdr, 1), round(mnd, 1), n_neg, len(fail12_dr)))
    pen12.sort(key=lambda x: x[1])
    print("  1to2 落选牛股扣分最狠前8项 (因子, 牛股均分, 非牛股均分, 扣分次/总数):")
    for x in pen12[:8]:
        print("   ", x)

    # 3b. 2to3 anatomy
    c23_dr = c23[c23["c6"].isin(d_set)]
    c23_nd = c23[~c23["c6"].isin(d_set)]
    p23_dr = c23_dr["bmask"].astype(bool) & (c23_dr["plate_sz"] < 15) & (c23_dr["base_sc"] >= 90)
    p23_nd = c23_nd["bmask"].astype(bool) & (c23_nd["plate_sz"] < 15) & (c23_nd["base_sc"] >= 90)
    print(f"\n[2to3 半年候选池] 牛股出现={len(c23_dr)}次(过线={int(p23_dr.sum())}), 非牛股={len(c23_nd)}次(过线={int(p23_nd.sum())})")
    for lbl, m_dr, m_nd in [
        ("未过bmask(开盘<-6.5%或>+2.5%等)", ~c23_dr["bmask"].astype(bool), ~c23_nd["bmask"].astype(bool)),
        ("高开>+2.5%(强股高开出窗!)", c23_dr["open_pct"] > 0.025, c23_nd["open_pct"] > 0.025),
        ("板块过大(plate_sz>=15)", c23_dr["bmask"].astype(bool) & (c23_dr["plate_sz"] >= 15), c23_nd["bmask"].astype(bool) & (c23_nd["plate_sz"] >= 15)),
        ("过硬门但分<90", c23_dr["bmask"].astype(bool) & (c23_dr["plate_sz"] < 15) & (c23_dr["base_sc"] < 90), c23_nd["bmask"].astype(bool) & (c23_nd["plate_sz"] < 15) & (c23_nd["base_sc"] < 90)),
    ]:
        print(f"  {lbl:30s}: 牛股={int(m_dr.sum()):3d} ({m_dr.mean()*100:4.1f}%) | 非牛股={int(m_nd.sum()):3d} ({m_nd.mean()*100:4.1f}%)")

    # 3c. 3to4 anatomy
    c34_dr = c34[c34["c6"].isin(d_set)]
    c34_nd = c34[~c34["c6"].isin(d_set)]
    p34_dr = c34_dr["can_buy"].astype(bool) & c34_dr["bmask"].astype(bool) & (c34_dr["base_sc"] >= 90)
    p34_nd = c34_nd["can_buy"].astype(bool) & c34_nd["bmask"].astype(bool) & (c34_nd["base_sc"] >= 90)
    print(f"\n[3to4 半年候选池] 牛股出现={len(c34_dr)}次(过线={int(p34_dr.sum())}), 非牛股={len(c34_nd)}次(过线={int(p34_nd.sum())})")
    for lbl, m_dr, m_nd in [
        ("一字/不可买(!can_buy)", ~c34_dr["can_buy"].astype(bool), ~c34_nd["can_buy"].astype(bool)),
        ("可买但未过bmask", c34_dr["can_buy"].astype(bool) & (~c34_dr["bmask"].astype(bool)), c34_nd["can_buy"].astype(bool) & (~c34_nd["bmask"].astype(bool))),
        ("可买过硬门但分<90", c34_dr["can_buy"].astype(bool) & c34_dr["bmask"].astype(bool) & (c34_dr["base_sc"] < 90), c34_nd["can_buy"].astype(bool) & c34_nd["bmask"].astype(bool) & (c34_nd["base_sc"] < 90)),
    ]:
        print(f"  {lbl:24s}: 牛股={int(m_dr.sum()):3d} ({m_dr.mean()*100:4.1f}%) | 非牛股={int(m_nd.sum()):3d} ({m_nd.mean()*100:4.1f}%)")
    fail34 = c34_dr[c34_dr["can_buy"].astype(bool) & c34_dr["bmask"].astype(bool) & (c34_dr["base_sc"] < 90)]
    pen34 = [(fc, round(float(fail34[fc].fillna(0).mean()), 1), int((fail34[fc].fillna(0) < 0).sum())) for fc in d34["atom_cols"] if len(fail34) and float(fail34[fc].fillna(0).mean()) < -1.0]
    pen34.sort(key=lambda x: x[1])
    print("  3to4 落选牛股扣分最狠项:", pen34[:8])

    # 3d. 4to5 anatomy
    c45_dr = c45[c45["c6"].isin(d_set)]
    c45_nd = c45[~c45["c6"].isin(d_set)]
    p45_dr = c45_dr["can_buy"].astype(bool) & (c45_dr["base_sc"] >= 114)
    p45_nd = c45_nd["can_buy"].astype(bool) & (c45_nd["base_sc"] >= 114)
    print(f"\n[4to5 半年候选池] 牛股出现={len(c45_dr)}次(过线={int(p45_dr.sum())}), 非牛股={len(c45_nd)}次(过线={int(p45_nd.sum())})")
    fail45 = c45_dr[c45_dr["can_buy"].astype(bool) & (c45_dr["base_sc"] < 114)]
    pen45 = [(fc, round(float(fail45[fc].fillna(0).mean()), 1), int((fail45[fc].fillna(0) < 0).sum())) for fc in d45["atom_cols"] if len(fail45) and float(fail45[fc].fillna(0).mean()) < -1.0]
    pen45.sort(key=lambda x: x[1])
    print("  4to5 落选牛股扣分最狠项:", pen45[:8])

    # 3e. 20cm anatomy on 91 20cm super-dragons
    c20_set = set(dragons[dragons["arch"] == "C_20cm超级牛股"]["code6"])
    print(f"\n[20cm 91只超级牛股 半年在 L4/L2/L1 候选池表现]")
    for leg in ("l4", "l2", "l1"):
        df2 = d2b[leg].copy()
        df2["bd"] = df2["dt"].astype(str).str[:10]; df2["c6"] = df2["c6"].astype(str).str.zfill(6)
        df2 = df2[(df2["bd"] >= LO_DT) & (df2["bd"] <= HI_DT)]
        sub_d = df2[df2["c6"].isin(c20_set)]
        sc_col = "old_score_uni"
        n_ge70 = int((sub_d[sc_col] >= 70).sum()) if sc_col in sub_d.columns else 0
        print(f"  {leg.upper()}: 候选出现={len(sub_d):3d}次({sub_d['c6'].nunique():2d}只牛股), 分>=70={n_ge70:2d}次, 中位分={sub_d[sc_col].median() if len(sub_d) else 0:.1f}")

    # 4. Print detailed DAY-BY-DAY lifecycle stories for TOP 8 iconic dragons (4连板+ / 反包二波 / 20cm)
    top_pick = (
        dragons[dragons["arch"] == "A_10cm连板高标(>=5板)"].head(4)["code6"].tolist()
        + dragons[dragons["arch"] == "B_10cm反包/强二波大牛"].head(3)["code6"].tolist()
        + dragons[dragons["arch"] == "C_20cm超级牛股"].head(3)["code6"].tolist()
    )
    print("\n=== [4] 十大代表游资大牛股逐日打分历程 (从首板到见顶) ===")
    sfc_g = s6[s6["code6"].isin(top_pick)].sort_values(["code6", "date"])
    p_map = tr6.groupby(["buy_date", "code6"]).apply(lambda g: [(r.sid, round(r.net_ret * 100, 1)) for r in g.itertuples()], include_groups=False).to_dict()
    b_map = m3_6.groupby(["buy_date", "code6"]).apply(lambda g: [(r.sid, round(r.net_ret * 100, 1)) for r in g.itertuples()], include_groups=False).to_dict()
    for c6 in top_pick:
        info = d_info[c6]
        g = sfc_g[(sfc_g["code6"] == c6) & (sfc_g["date"] >= info["start_d"]) & (sfc_g["date"] <= info["peak_d"])].reset_index(drop=True)
        print(f"\n>>> {c6} {info['name']} [{info['arch']}] 最高{info['max_stk']}板 涨停{info['zt_cnt']}次 区间+{info['max_r30%']}% ({info['start_d']}..{info['peak_d']})")
        for i in range(1, len(g)):
            prev, cur = g.iloc[i - 1], g.iloc[i]
            bd = cur["date"]
            # Only print interesting days: prev was ZT, or cur is ZT, or in any strategy pool, or passed/bought
            in_any = (bd, c6) in lu12 or (bd, c6) in lu23 or (bd, c6) in lu34 or (bd, c6) in lu45 or any((bd, c6) in lu20[l] for l in lu20) or (bd, c6) in p_map
            if not (prev["is_zt"] or cur["is_zt"] or in_any):
                continue
            tags = []
            if cur["is_yizi"] and cur["is_zt"]:
                tags.append("一字顶死不可买")
            if (bd, c6) in lu12:
                r = lu12[(bd, c6)]
                tags.append(f"1to2分={r['sc']:.1f}/{r['thr_vec']:.1f}(opOK={int(r['op_ok'])},pass={int(r['passed'])})")
            if (bd, c6) in lu23:
                r = lu23[(bd, c6)]
                tags.append(f"2to3分={r['base_sc']:.1f}/90(bm={int(r['bmask'])},psz={int(r['plate_sz'])})")
            if (bd, c6) in lu34:
                r = lu34[(bd, c6)]
                tags.append(f"3to4分={r['base_sc']:.1f}/90(cb={int(r['can_buy'])},bm={int(r['bmask'])})")
            if (bd, c6) in lu45:
                r = lu45[(bd, c6)]
                tags.append(f"4to5分={r['base_sc']:.1f}/114(cb={int(r['can_buy'])})")
            for l in ("l4", "l2", "l1"):
                if (bd, c6) in lu20[l]:
                    r = lu20[l][(bd, c6)]
                    tags.append(f"20cm_{l.upper()}分={r.get('old_score_uni', np.nan):.1f}/70")
            if (bd, c6) in p_map:
                tags.append(f"【策略过线:{p_map[(bd,c6)]}】")
            if (bd, c6) in b_map:
                tags.append(f"★M3实买:{b_map[(bd,c6)]}")
            if not tags:
                tags.append("不在现役策略覆盖区")
            print(f"  {bd} 昨{int(prev['streak'])}板 今开{cur['open_ret']*100:+5.1f}% 收{cur['ret']*100:+5.1f}%({'板' if cur['is_zt'] else '断'}) | " + " ; ".join(tags))

    print(f"\nDONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
