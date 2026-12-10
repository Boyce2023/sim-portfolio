#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1b_deep_inspect.py — Deep-dive F011 (20cm:L1 + Ortho), F019, F016 (10cm:3to4), F018 (20cm:L4)."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _common_critic as cc  # noqa: E402
import step1_lo_factor_ablation as s1  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL  # noqa: E402


def main() -> None:
    pack = pickle.load(open(cc.W2B_DIR / "_cache_w2b.pkl", "rb"))
    l1 = pack["l1"].copy().reset_index(drop=True)
    l4 = pack["l4"].copy().reset_index(drop=True)
    d34 = pickle.load(open(cc.W2A_DIR / "_cache/w2a_3to4_data.pkl", "rb"))
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))

    tpairs = (
        set(zip(l1["dt"].astype(str).str[:10], l1["c6"].astype(str).str.zfill(6)))
        | set(zip(l4["dt"].astype(str).str[:10], l4["c6"].astype(str).str.zfill(6)))
        | set(zip(d34["df_all"]["dt"].astype(str).str[:10], d34["df_all"]["c6"].astype(str).str.zfill(6)))
    )
    _, lus = cc.build_lu_all(["F011", "F016", "F018", "F019"], target_pairs=tpairs)

    # --- A. F011 Deep Dive on 20cm:L1 ---
    sc1 = l1["old_score_uni"].to_numpy(float)
    km1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)
    lu11 = lus["F011"]
    l1_dts, l1_c6s = l1["dt"].astype(str).str[:10].tolist(), l1["c6"].astype(str).str.zfill(6).tolist()
    sig = np.array([lu11.get((d, c), {}).get("theme_struct_sig", 0.0) for d, c in zip(l1_dts, l1_c6s)], float)
    iso = np.array([lu11.get((d, c), {}).get("isolated_no_followup", 0.0) for d, c in zip(l1_dts, l1_c6s)], float)
    sup = np.array([lu11.get((d, c), {}).get("suppressed_follower", 0.0) for d, c in zip(l1_dts, l1_c6s)], float)
    sol = np.array([lu11.get((d, c), {}).get("is_theme_sole_leader_with_echo", 0.0) for d, c in zip(l1_dts, l1_c6s)], float)
    flaw = (iso >= 1.0) | (sup >= 1.0)

    print("=== A1. F011 DISTRIBUTION INSIDE L1 QUALIFIED POOL (km1 & ret_use.notna) ===")
    m_v = km1 & l1["ret_use"].notna().to_numpy(bool)
    for bnm, bm in [("[65,70)", (sc1 >= 65) & (sc1 < 70)), ("[67,70)", (sc1 >= 67) & (sc1 < 70)), ("[70,75)", (sc1 >= 70) & (sc1 < 75)), ("[>=75]", sc1 >= 75)]:
        mm = m_v & bm
        print(f"  {bnm}: n={mm.sum()} | iso={(mm&(iso>=1)).sum()} sup={(mm&(sup>=1)).sum()} flaw={(mm&flaw).sum()} neutral={(mm&(sig==0)).sum()} sole={(mm&(sol>=1)).sum()}")

    print("\n=== A2. F011 REV_-5 DECOMPOSITION VS UNIFORM THRESHOLD ===")
    _, pk_b = cc.eval_l1_with_thr("BASE_70", l1, sc1, km1, pack, 70.0)
    _, pk_u67 = cc.eval_l1_with_thr("UNI_67", l1, sc1, km1, pack, 67.0)
    _, pk_u65 = cc.eval_l1_with_thr("UNI_65", l1, sc1, km1, pack, 65.0)
    decomp = [
        ("BASE_70", sc1, 70.0),
        ("UNI_67", sc1, 67.0),
        ("UNI_65", sc1, 65.0),
        ("F011:REV_-5_FULL(-5*sig)", sc1 - 5.0 * sig, 70.0),
        ("F011:ONLY_BOOST_FLAW_+5", sc1 + np.where(flaw, 5.0, 0.0), 70.0),
        ("F011:ONLY_BOOST_SUP_+5", sc1 + np.where(sup >= 1.0, 5.0, 0.0), 70.0),
        ("F011:ONLY_BOOST_ISO_+5", sc1 + np.where(iso >= 1.0, 5.0, 0.0), 70.0),
        ("F011:ONLY_PEN_SOLE_-5", sc1 - np.where(sol >= 1.0, 5.0, 0.0), 70.0),
        ("UNI_65_VETO_SOLE(sol==0)", sc1, 65.0),
    ]
    drows = []
    pk_map = {}
    for nm, sc_u, thr_u in decomp:
        km_u = (km1 & (sol < 1.0)) if "VETO_SOLE" in nm else km1
        r, pk = cc.eval_l1_with_thr(nm, l1, sc_u, km_u, pack, thr_u)
        bk = set(zip(pk_b["dt"], pk_b["c6"]))
        vk = set(zip(pk["dt"], pk["c6"]))
        r["drop_n"], r["add_n"] = len(bk - vk), len(vk - bk)
        drows.append(r)
        pk_map[nm] = pk
    df_dec = pd.DataFrame(drows)
    df_dec.to_csv(cc.OUT_DIR / "f011_decomposition.csv", index=False)
    print(df_dec[["tag", "n_raw", "n_trades", "drop_n", "add_n", "y21_24_nav80", "y25_nav80", "oos26_nav80", "nav80_5y", "ex3_5y", "mdd80", "wr80", "bl7%"]].to_string(index=False))

    # Compare F011 REV_-5 adds/drops vs UNI_65 adds
    bk = set(zip(pk_b["dt"], pk_b["c6"]))
    pk_f11 = pk_map["F011:REV_-5_FULL(-5*sig)"]
    f11_k = set(zip(pk_f11["dt"], pk_f11["c6"]))
    u65_k = set(zip(pk_u65["dt"], pk_u65["c6"]))
    u67_k = set(zip(pk_u67["dt"], pk_u67["c6"]))
    print(f"\n  F011 REV_-5 adds={len(f11_k-bk)} (in U65={len((f11_k-bk)&u65_k)}, in U67={len((f11_k-bk)&u67_k)}), drops={len(bk-f11_k)}")
    drops_f11 = pk_b[pk_b.apply(lambda r: (r["dt"], r["c6"]) in (bk - f11_k), axis=1)]
    print("  F011 REV_-5 DROPPED trades:", drops_f11[["dt", "c6", "name", "net_ret"]].to_dict("records"))
    adds_f11 = pk_f11[pk_f11.apply(lambda r: (r["dt"], r["c6"]) in (f11_k - bk), axis=1)]
    print(f"  F011 REV_-5 ADDED trades avg={adds_f11['net_ret'].mean()*100:.2f}%, wr={(adds_f11['net_ret']>0).mean()*100:.1f}%, 26_n={(adds_f11['dt']>='2026-01-01').sum()}, 26_avg={adds_f11.loc[adds_f11['dt']>='2026-01-01','net_ret'].mean()*100:.2f}%")
    adds_u67 = pk_u67[pk_u67.apply(lambda r: (r["dt"], r["c6"]) in (u67_k - bk), axis=1)]
    print(f"  UNI_67 ADDED trades ({len(adds_u67)}) avg={adds_u67['net_ret'].mean()*100:.2f}%, wr={(adds_u67['net_ret']>0).mean()*100:.1f}%, 26_n={(adds_u67['dt']>='2026-01-01').sum()}, 26_avg={adds_u67.loc[adds_u67['dt']>='2026-01-01','net_ret'].mean()*100:.2f}%")
    adds_u65 = pk_u65[pk_u65.apply(lambda r: (r["dt"], r["c6"]) in (u65_k - bk), axis=1)]
    print(f"  UNI_65 ADDED trades ({len(adds_u65)}) avg={adds_u65['net_ret'].mean()*100:.2f}%, wr={(adds_u65['net_ret']>0).mean()*100:.1f}%, 26_n={(adds_u65['dt']>='2026-01-01').sum()}, 26_avg={adds_u65.loc[adds_u65['dt']>='2026-01-01','net_ret'].mean()*100:.2f}%")

    # --- A3. F011 Gate 4 Orthogonality specifically against 20cm:L1 columns ---
    l1_feat_cols = [
        "prev_ret", "prev_ret_3d", "prev_seal_ratio", "prev_zt_cnt_60d", "prev_zt_cnt_20d", "prev_streak",
        "stk_amt_mkt_bps", "stk_amt_vs_ma20", "old_kpl180_hit", "old_d10_plate", "old_cli_plate",
        "old_d10_max_streak", "old_d10_open_ret", "old_d10_ret5_rk", "old_plate_0925_strong_cnt",
        "old_plate_mem_cnt", "old_plate_prev_zt_cnt", "old_kp_eff", "old_act5", "old_zt_t1",
        "old_mon5", "old_c2p", "old_seal", "old_yz09", "old_k20_sol7", "old_k20_mon5",
        "old_k20_flk5", "old_k20_spb", "old_d_p1", "old_d_p2_siph", "old_score_uni",
        "sw2_max_stk", "kpl_max_stk", "sec_max_stk", "t1_wave2_dt", "mkt_ice_3d_max",
    ]
    orows = []
    for fkey, farr in [("theme_struct_sig", sig), ("suppressed_follower", sup), ("isolated_no_followup", iso), ("is_theme_sole_leader_with_echo", sol)]:
        fb = (farr != 0) if fkey == "theme_struct_sig" else (farr >= 1.0)
        for col in l1_feat_cols:
            if col not in l1.columns:
                continue
            av = pd.to_numeric(l1[col], errors="coerce").to_numpy(float)
            m = km1 & np.isfinite(farr) & np.isfinite(av)
            if m.sum() < 20 or np.std(farr[m]) < 1e-12 or np.std(av[m]) < 1e-12:
                continue
            corr = float(np.corrcoef(farr[m], av[m])[0, 1])
            ab = av[m] != 0
            inter, uni = int((fb[m] & ab).sum()), int((fb[m] | ab).sum())
            orows.append({"f011_col": fkey, "l1_col": col, "corr": round(corr, 4), "abs_corr": round(abs(corr), 4), "jaccard": round(inter / uni if uni else 0.0, 4)})
    df_o = pd.DataFrame(orows).sort_values("abs_corr", ascending=False)
    df_o.to_csv(cc.OUT_DIR / "f011_ortho_vs_20cm_l1.csv", index=False)
    print("\n=== A3. F011 TOP CORRELATIONS VS 20cm:L1 COLUMNS ===")
    print(df_o.head(15).to_string(index=False))

    # --- B. F019 adds/drops on 20cm:L1 ---
    lu19 = lus["F019"]
    rz_hit = np.array([lu19.get((d, c), {}).get("t1_rz_overheat", 0.0) >= 1.0 for d, c in zip(l1_dts, l1_c6s)], bool)
    for w in (3.0, 6.0, 9.0):
        _, pk19 = cc.eval_l1_with_thr(f"F019:POS_+{int(w)}", l1, sc1 + np.where(rz_hit, w, 0.0), km1, pack, 70.0)
        k19 = set(zip(pk19["dt"], pk19["c6"]))
        ad = pk19[pk19.apply(lambda r: (r["dt"], r["c6"]) in (k19 - bk), axis=1)]
        dr = pk_b[pk_b.apply(lambda r: (r["dt"], r["c6"]) in (bk - k19), axis=1)]
        print(f"\n=== B. F019 POS_+{int(w)} (add={len(ad)}, drop={len(dr)}) ===")
        if not ad.empty:
            print("  ADDS:", ad[["dt", "c6", "name", "net_ret"]].to_dict("records"))
        if not dr.empty:
            print("  DROPS:", dr[["dt", "c6", "name", "net_ret"]].to_dict("records"))

    # --- C. F016 on 10cm:3to4 drop_n real trades ---
    df34 = d34["df_all"]
    sc34 = df34["base_sc"].to_numpy(float)
    lu16 = lus["F016"]
    d34_dts, d34_c6s = df34["dt"].astype(str).str[:10].tolist(), df34["c6"].astype(str).str.zfill(6).tolist()
    lasa_pct = np.array([lu16.get((d, c), {}).get("t1_lasa_pct", 0.0) for d, c in zip(d34_dts, d34_c6s)], float)
    lasa_hit = lasa_pct >= 12.0
    ev34_b = s1.eval_3to4_variant(d34, s42, sc34)
    pk34_b = ev34_b["_picked"]
    bk34 = set(zip(pk34_b["dt"], pk34_b["c6"]))
    print("\n=== C. F016 ON 10cm:3to4 (BASE n=73, hit_in_bmask_25_26 vs 21_24) ===")
    bm34 = df34["bmask"].to_numpy(bool) & df34["can_buy"].to_numpy(bool) & (sc34 >= 90.0)
    print("  Qualified Base >=90 & can_buy hits:", "21-24:", int((bm34 & lasa_hit & (df34["dt"] < "2025-01-01")).sum()),
          "2025:", int((bm34 & lasa_hit & (df34["dt"] >= "2025-01-01") & (df34["dt"] < "2026-01-01")).sum()),
          "2026:", int((bm34 & lasa_hit & (df34["dt"] >= "2026-01-01")).sum()))
    for tag16, dlt16 in [("REV_-8", np.where(lasa_hit, -8.0, 0.0)), ("REV_VETO", np.where(lasa_hit, -999.0, 0.0))]:
        ev34_v = s1.eval_3to4_variant(d34, s42, sc34 + dlt16)
        pk34_v = ev34_v["_picked"]
        vk34 = set(zip(pk34_v["dt"], pk34_v["c6"]))
        dr34 = pk34_b[pk34_b.apply(lambda r: (r["dt"], r["c6"]) in (bk34 - vk34), axis=1)].copy()
        ad34 = pk34_v[pk34_v.apply(lambda r: (r["dt"], r["c6"]) in (vk34 - bk34), axis=1)].copy()
        dr34["t1_lasa_pct"] = [lu16.get((str(r.dt)[:10], str(r.c6).zfill(6)), {}).get("t1_lasa_pct", 0.0) for r in dr34.itertuples()]
        print(f"  {tag16} DROPS ({len(dr34)}):", dr34[["dt", "c6", "name", "net_ret_080", "t1_lasa_pct"]].to_dict("records"))
        print(f"  {tag16} ADDS ({len(ad34)}):", ad34[["dt", "c6", "name", "net_ret_080"]].to_dict("records"))

    # --- D. F018 on 20cm:L4 REV_-3/-6 ---
    lu18 = lus["F018"]
    sc4 = l4["old_score_uni"].to_numpy(float)
    km4 = (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
    l4_dts, l4_c6s = l4["dt"].astype(str).str[:10].tolist(), l4["c6"].astype(str).str.zfill(6).tolist()
    bl4x = np.array([lu18.get((d, c), {}).get("t1_blowoff_4x", 0.0) >= 1.0 for d, c in zip(l4_dts, l4_c6s)], bool)
    ev4_b = cc.w2b.calc_slot1_5y_metrics(
        pd.DataFrame({"dt": l4.loc[km4&(sc4>=70)&l4["ret_use"].notna(),"dt"], "exit_dt": l4.loc[km4&(sc4>=70)&l4["ret_use"].notna(),"ed_use"],
                      "hhmm": 925, "c6": l4.loc[km4&(sc4>=70)&l4["ret_use"].notna(),"c6"], "name": l4.loc[km4&(sc4>=70)&l4["ret_use"].notna(),"name"],
                      "ret_gross": (1.0+l4.loc[km4&(sc4>=70)&l4["ret_use"].notna(),"ret_use"].astype(float))/0.997-1.0,
                      "score": sc4[km4&(sc4>=70)&l4["ret_use"].notna()], "tie_bps": l4.loc[km4&(sc4>=70)&l4["ret_use"].notna(),"tie_bps"].fillna(0.0).astype(float),
                      "buy_ao": l4.loc[km4&(sc4>=70)&l4["ret_use"].notna(),"adj_open"].astype(float), "leg": "L4"}).sort_values(["dt","c6","score","tie_bps"],ascending=[True,True,False,False]).drop_duplicates(["dt","c6"]),
        pack["all_dts"], pack["adjc"], pack["csi300"], pack["csi1000"], keep_picked=True)
    pk4_b = ev4_b["FULL_5Y"]["_picked80"]
    bk4 = set(zip(pk4_b["dt"], pk4_b["c6"]))
    for w4 in (3.0, 6.0):
        m4 = km4 & ((sc4 - np.where(bl4x, w4, 0.0)) >= 70.0) & l4["ret_use"].notna().to_numpy(bool)
        c4 = pd.DataFrame({"dt": l4.loc[m4,"dt"], "exit_dt": l4.loc[m4,"ed_use"], "hhmm": 925, "c6": l4.loc[m4,"c6"], "name": l4.loc[m4,"name"],
                           "ret_gross": (1.0+l4.loc[m4,"ret_use"].astype(float))/0.997-1.0, "score": (sc4 - np.where(bl4x, w4, 0.0))[m4],
                           "tie_bps": l4.loc[m4,"tie_bps"].fillna(0.0).astype(float), "buy_ao": l4.loc[m4,"adj_open"].astype(float), "leg": "L4"}).sort_values(["dt","c6","score","tie_bps"],ascending=[True,True,False,False]).drop_duplicates(["dt","c6"])
        ev4_v = cc.w2b.calc_slot1_5y_metrics(c4, pack["all_dts"], pack["adjc"], pack["csi300"], pack["csi1000"], keep_picked=True)
        pk4_v = ev4_v["FULL_5Y"]["_picked80"]
        vk4 = set(zip(pk4_v["dt"], pk4_v["c6"]))
        dr4 = pk4_b[pk4_b.apply(lambda r: (r["dt"], r["c6"]) in (bk4 - vk4), axis=1)]
        ad4 = pk4_v[pk4_v.apply(lambda r: (r["dt"], r["c6"]) in (vk4 - bk4), axis=1)]
        print(f"\n=== D. F018 L4 REV_-{int(w4)} (drop={len(dr4)}, add={len(ad4)}) ===")
        print(f"  DROP avg={dr4['net_ret'].mean()*100:.2f}% wr={(dr4['net_ret']>0).mean()*100:.1f}% | ADD avg={ad4['net_ret'].mean()*100:.2f}% wr={(ad4['net_ret']>0).mean()*100:.1f}%")
        print("  25-26 DROPS:", dr4[dr4["dt"]>="2025-01-01"][["dt","c6","name","net_ret"]].to_dict("records"))


if __name__ == "__main__":
    main()
