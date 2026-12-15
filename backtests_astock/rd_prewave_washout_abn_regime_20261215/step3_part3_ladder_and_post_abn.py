#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_part3_ladder_and_post_abn.py — Task 3(a) ladder nodes, 3(b) post-abn paths, 3(c) slide-out release."""
from __future__ import annotations

import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = os.path.dirname(os.path.abspath(__file__))
if CUR not in sys.path:
    sys.path.insert(0, CUR)
import lib_abn_fast as lib


def eval_ladder_3a(ldf: pd.DataFrame, c300: dict, d2prev: dict) -> pd.DataFrame:
    """Task 3(a): 3to4, 4to5, 5plus promotion & Simple2 80bps D15 comparison."""
    periods = [
        ("ALL_21_26", "2021-01-01", "2026-12-31"),
        ("P1_21_24", "2021-01-01", "2024-12-31"),
        ("Y2025", "2025-01-01", "2025-12-31"),
        ("Y2026", "2026-01-01", "2026-12-31"),
        ("P2_25_26", "2025-01-01", "2026-12-31"),
        ("POST_2410", "2024-10-01", "2026-12-31"),
        ("POST_2610", "2026-10-01", "2026-12-31"),
    ]
    groups = [
        ("PreWave_All", ldf["wave_class"] == "PreWave_1_8d"),
        ("PW_1_2B", ldf["pw_sub"].isin(["PW_1B", "PW_2B"])),
        ("PW_3pB", ldf["pw_sub"] == "PW_3pB"),
        ("Clean_FlatBase", ldf["wave_class"] == "Clean_FlatBase"),
    ]
    rows = []
    for ep, lo, hi in periods:
        em = (ldf["buy_date"] >= lo) & (ldf["buy_date"] <= hi)
        for node in ("3to4", "4to5", "5plus"):
            nm = em & (ldf["node"] == node)
            for gname, gm in groups:
                sub = ldf[nm & gm]
                if sub.empty:
                    continue
                buy = sub[sub["buy_ok"] & sub["resolved"]].copy()
                d15 = lib.d15_eval_full(buy, c300, d2prev, f"{ep}|{node}|{gname}") if not buy.empty else {}
                dd5 = buy["dd5_low_buy"].dropna() if not buy.empty else pd.Series(dtype=float)
                rows.append({
                    "epoch": ep, "node": node, "group": gname,
                    "n_all": int(len(sub)), "all_zt%": round(float(sub["next_zt"].mean() * 100), 1),
                    "yizi_zt%": round(float(sub["next_yizi_zt"].mean() * 100), 1),
                    "n_buy": int(len(buy)),
                    "buy_zt%": round(float(buy["next_zt"].mean() * 100), 1) if len(buy) else np.nan,
                    "dew_avg80%": d15.get("dew_avg80%", np.nan),
                    "dew_ex300_pp": d15.get("dew_ex300_pp", np.nan),
                    "raw_wr%": d15.get("raw_wr%", np.nan),
                    "raw_plr": d15.get("raw_plr", np.nan),
                    "bl7%": d15.get("bl7%", np.nan),
                    "dd5_le15%": round(float((dd5 <= -0.15).mean() * 100), 1) if len(dd5) else np.nan,
                    "n_slot": d15.get("n_slot", 0),
                    "slot_wr%": d15.get("slot_wr%", np.nan),
                    "nav80x": d15.get("nav80x", np.nan),
                    "c300x": d15.get("c300x", np.nan),
                    "ex300_ratio": d15.get("ex300_ratio", np.nan),
                    "mdd80%": d15.get("mdd80%", np.nan),
                })
    return pd.DataFrame(rows)


def eval_post_abn_3b(adf: pd.DataFrame) -> pd.DataFrame:
    """Task 3(b): Forward paths after hitting sp10 in (0%, 12%] (and <=0% ref)."""
    a10 = adf[adf["is_10cm"]].copy()
    a10["clean_reg"] = (~a10["zdjk"]) & (a10["reg_letter"] == 0) & (a10["sp30"] > 18.0)
    cohorts = [
        ("ZT_Near12_First", a10["is_zt"] & (a10["sp10"] > 0) & (a10["sp10"] <= 12.0) & a10["is_first_near"]),
        ("ZT_Near12_All", a10["is_zt"] & (a10["sp10"] > 0) & (a10["sp10"] <= 12.0)),
        ("ZT_Near12_CleanReg", a10["is_zt"] & (a10["sp10"] > 0) & (a10["sp10"] <= 12.0) & a10["clean_reg"]),
        ("ZT_Trig10_le0", a10["is_zt"] & (a10["sp10"] <= 0.0)),
    ]
    splits = [
        ("ALL_Types", pd.Series(True, index=a10.index)),
        ("PreWave_All", a10["wave_class"] == "PreWave_1_8d"),
        ("PW_1_2B", a10["pw_sub"].isin(["PW_1B", "PW_2B"])),
        ("Clean_FlatBase", a10["wave_class"] == "Clean_FlatBase"),
        ("No_3B_Wave", a10["wave_class"] == "No_3B_Wave"),
        ("SlideOut_le3d", a10["bind_slide_days"] <= 3),
        ("StillIn_ge4d", a10["bind_slide_days"] >= 4),
    ]
    periods = [
        ("ALL_21_26", "2021-01-01", "2026-12-31"),
        ("P1_21_24", "2021-01-01", "2024-12-31"),
        ("Y2025", "2025-01-01", "2025-12-31"),
        ("Y2026", "2026-01-01", "2026-12-31"),
        ("P2_25_26", "2025-01-01", "2026-12-31"),
        ("POST_2410", "2024-10-01", "2026-12-31"),
        ("POST_2610", "2026-10-01", "2026-12-31"),
    ]
    rows = []
    for cname, cm in cohorts:
        for ep, lo, hi in periods:
            em = cm & (a10["sig_date"] >= lo) & (a10["sig_date"] <= hi)
            for sname, sm in splits:
                if cname != "ZT_Near12_All" and sname in ("SlideOut_le3d", "StillIn_ge4d"):
                    continue
                sub = a10[em & sm]
                if len(sub) < 5:
                    continue
                t1v = sub["t1_zt"].dropna()
                t1dt = sub["t1_dt"].dropna()
                dd5_c = sub["dd5_from_t_c"].dropna()
                dd5_p = sub["dd5_p2t_c"].dropna()
                dd5_l = sub["dd5_p2t_low"].dropna()
                re2 = sub["pause_t1_then_rezt"].dropna()
                nh = sub["new_high_2_10"].dropna()
                rec = {
                    "cohort": cname, "epoch": ep, "split": sname, "n": int(len(sub)),
                    "t1_zt%": round(float(t1v.mean() * 100), 1) if len(t1v) else np.nan,
                    "t1_dt%": round(float(t1dt.mean() * 100), 1) if len(t1dt) else np.nan,
                    "dd5_fromT_le15%": round(float((dd5_c <= -0.15).mean() * 100), 1) if len(dd5_c) else np.nan,
                    "dd5_p2tC_le15%": round(float((dd5_p <= -0.15).mean() * 100), 1) if len(dd5_p) else np.nan,
                    "dd5_p2tLow_le15%": round(float((dd5_l <= -0.15).mean() * 100), 1) if len(dd5_l) else np.nan,
                    "pause_rezt_2_10%": round(float(re2.mean() * 100), 1) if len(re2) else np.nan,
                    "new_high_2_10%": round(float(nh.mean() * 100), 1) if len(nh) else np.nan,
                }
                for k in (1, 2, 3, 5, 10):
                    fk = sub[f"fwd_c_{k}d"].dropna()
                    rec[f"T+{k}_avg%"] = round(float(fk.mean() * 100), 2) if len(fk) else np.nan
                    rec[f"T+{k}_med%"] = round(float(fk.median() * 100), 2) if len(fk) else np.nan
                rows.append(rec)
    return pd.DataFrame(rows)


def _prep_d15_slice(sub: pd.DataFrame, prefix: str, ex: str, d2prev: dict[str, str], is_close_entry: bool) -> pd.DataFrame:
    ok_col, bd_col, r80_col, ed_col, eo_col = f"{prefix}_{ex}_ok", f"{prefix}_buy_date", f"{prefix}_{ex}_r80", f"{prefix}_{ex}_ed", f"{prefix}_{ex}_eo"
    if ok_col not in sub.columns:
        return pd.DataFrame()
    m = sub[f"{prefix}_ok"].fillna(False) & sub[ok_col].fillna(False) & sub[r80_col].notna()
    s = sub[m].copy()
    if s.empty:
        return s
    s["buy_date"] = s[bd_col].astype(str)
    s["exit_date"] = s[ed_col].astype(str)
    s["exit_open"] = s[eo_col].astype(bool)
    s["net_ret_80"] = s[r80_col].astype(float)
    s["net_ret_30"] = s["net_ret_80"] + 0.0050
    s["sig_date"] = s["buy_date"] if is_close_entry else s["buy_date"].map(lambda d: d2prev.get(d, d))
    return s.drop_duplicates(["buy_date", "code6"])


def eval_slideout_3c(adf: pd.DataFrame, c300: dict, d2prev: dict) -> pd.DataFrame:
    """Task 3(c): SlideOut <=3d vs StillIn >=4d under pause & shrink low-buy (80bps D15)."""
    a10 = adf[adf["is_10cm"]].copy()
    a10["clean_reg"] = (~a10["zdjk"]) & (a10["reg_letter"] == 0) & (a10["sp30"] > 18.0)
    pools = [
        ("ZT_Near12_All", a10["is_zt"] & (a10["sp10"] > 0) & (a10["sp10"] <= 12.0)),
        ("ZT_Near12_CleanReg", a10["is_zt"] & (a10["sp10"] > 0) & (a10["sp10"] <= 12.0) & a10["clean_reg"]),
        ("Any_Near12_CleanReg", (a10["sp10"] > 0) & (a10["sp10"] <= 12.0) & a10["clean_reg"]),
    ]
    splits = [
        ("ALL", pd.Series(True, index=a10.index)),
        ("SlideOut_le3d", a10["bind_slide_days"] <= 3),
        ("StillIn_ge4d", a10["bind_slide_days"] >= 4),
        ("SlideOut_StrongRel8", (a10["bind_slide_days"] <= 3) & (a10["win_release_3d"] >= 8.0)),
        ("SlideOut_WeakRel", (a10["bind_slide_days"] <= 3) & (a10["win_release_3d"] < 8.0)),
        ("PreWave_Slide3d", (a10["wave_class"] == "PreWave_1_8d") & (a10["bind_slide_days"] <= 3)),
        ("PreWave_All", a10["wave_class"] == "PreWave_1_8d"),
        ("Clean_FlatBase", a10["wave_class"] == "Clean_FlatBase"),
    ]
    setups = [
        ("C1_T1Tail_Simple2", "c1", "s2", True, None),
        ("C1_T1Tail_Hold2d_T3Close", "c1", "h2", True, None),
        ("C1_T1Tail_Hold3d_T4Close", "c1", "h3", True, None),
        ("C2_T2Open_All_Simple2", "c2", "s2", False, None),
        ("C2_T2Open_Low4p2_Simple2", "c2", "s2", False, "c2_lowopen"),
        ("C2_T2Open_Low4p2_Hold2d", "c2", "h2", False, "c2_lowopen"),
        ("C3_D1_3Shrink_Low4p2_Simple2", "c3", "s2", False, None),
        ("C3_D1_3Shrink_Low4p2_Hold2d", "c3", "h2", False, None),
    ]
    periods = [
        ("ALL_21_26", "2021-01-01", "2026-12-31"),
        ("P1_21_24", "2021-01-01", "2024-12-31"),
        ("Y2025", "2025-01-01", "2025-12-31"),
        ("Y2026", "2026-01-01", "2026-12-31"),
        ("P2_25_26", "2025-01-01", "2026-12-31"),
        ("POST_2610", "2026-10-01", "2026-12-31"),
    ]
    rows = []
    for pname, pm in pools:
        for stname, pref, ex, is_cl, extra_col in setups:
            for ep, lo, hi in periods:
                em = pm & (a10["sig_date"] >= lo) & (a10["sig_date"] <= hi)
                if extra_col:
                    em = em & a10[extra_col].fillna(False)
                for spname, sm in splits:
                    sub = a10[em & sm]
                    tr = _prep_d15_slice(sub, pref, ex, d2prev, is_cl)
                    if len(tr) < 3:
                        continue
                    d15 = lib.d15_eval_full(tr, c300, d2prev, f"{pname}|{stname}|{ep}|{spname}")
                    rows.append({"pool": pname, "setup": stname, "epoch": ep, "split": spname, **d15})
    return pd.DataFrame(rows)


def main() -> None:
    _, c300, d2prev = lib.load_indices()
    ldf = pd.read_parquet(lib.OUT_DIR / "ladder_nodes.parquet")
    adf = pd.read_parquet(lib.OUT_DIR / "near_abn_events.parquet")
    r3a = eval_ladder_3a(ldf, c300, d2prev)
    r3b = eval_post_abn_3b(adf)
    r3c = eval_slideout_3c(adf, c300, d2prev)
    r3a.to_csv(lib.OUT_DIR / "part3a_ladder_nodes.csv", index=False)
    r3b.to_csv(lib.OUT_DIR / "part3b_post_abn_paths.csv", index=False)
    r3c.to_csv(lib.OUT_DIR / "part3c_slideout_lowbuy_d15.csv", index=False)

    print("=== 3(a) LADDER NODES (ALL / 2025 / 2026) ===")
    print(r3a[r3a["epoch"].isin(["ALL_21_26", "Y2025", "Y2026", "POST_2610"]) & r3a["group"].isin(["PreWave_All", "PW_1_2B", "Clean_FlatBase"])]
          [["epoch","node","group","n_all","all_zt%","n_buy","buy_zt%","dew_avg80%","dew_ex300_pp","raw_wr%","raw_plr","bl7%","nav80x","ex300_ratio"]].to_string(index=False))
    print("\n=== 3(b) POST ABN PATHS (ZT_Near12_First & ZT_Near12_CleanReg) ===")
    print(r3b[r3b["cohort"].isin(["ZT_Near12_First","ZT_Near12_CleanReg","ZT_Trig10_le0"]) & r3b["epoch"].isin(["ALL_21_26","Y2025","Y2026"]) & r3b["split"].isin(["ALL_Types","PreWave_All","Clean_FlatBase"])].to_string(index=False))
    print("\n=== 3(c) SLIDEOUT vs STILLIN (ZT_Near12_CleanReg, C1_T1Tail & C2_T2Open & C3_D1_3Shrink) ===")
    print(r3c[(r3c["pool"]=="ZT_Near12_CleanReg") & r3c["epoch"].isin(["ALL_21_26","P2_25_26","Y2026"]) & r3c["split"].isin(["SlideOut_le3d","StillIn_ge4d","SlideOut_StrongRel8","PreWave_All","Clean_FlatBase"])]
          [["setup","epoch","split","n_raw","raw_wr%","raw_avg80%","dew_avg80%","dew_ex300_pp","raw_plr","bl7%","nav80x","c300x","ex300_ratio"]].to_string(index=False))


if __name__ == "__main__":
    main()
