#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_f020_l1_counterfactual.py — F020 20cm:L1 POS_+3/+6/+9 vs Uniform Threshold Lowering (67/65/61)."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _a3_common as ac  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import _w4a_builder as wb  # noqa: E402


def _run_suite(mode: str, l1: pd.DataFrame, sc0: np.ndarray, km: np.ndarray, pack: dict, lu20: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    fine_thrs = sorted({72.0, 70.0, 68.0, 67.0, 66.0, 65.0, 64.0, 61.0, 60.0} | {round(60.0 + 0.25 * i, 2) for i in range(49)})
    sw_rows, pk_thr = [], {}
    for thr in fine_thrs:
        r, pk = ac.eval_l1_with_thr(f"UNI_THR_{thr:.2f}", l1, sc0, km, pack, thr=thr)
        sw_rows.append(r); pk_thr[thr] = pk
    df_fine = pd.DataFrame(sw_rows)
    pk_b = pk_thr[70.0]; bk = set(zip(pk_b["dt"], pk_b["c6"]))

    hit = np.array([lu20.get((str(d)[:10], str(c).zfill(6)), {}).get("mkt_ldr_fail_t1", 0.0) >= 1.0 for d, c in zip(l1["dt"], l1["c6"])], bool)
    comp = []
    for thr in [70.0, 68.0, 67.0, 65.0, 64.0, 61.0]:
        r = df_fine[df_fine["thr"] == thr].iloc[0].to_dict()
        vk = set(zip(pk_thr[thr]["dt"], pk_thr[thr]["c6"]))
        r["mode"] = mode; r["drop_n"] = len(bk - vk); r["add_n"] = len(vk - bk)
        r["uni_match_thr"] = thr; r["uni_5y"] = r["nav80_5y"]; r["uni_26"] = r["oos26_nav80"]; r["ratio_vs_uni5y"] = 1.0; r["ratio_vs_uni26"] = 1.0
        comp.append(r)
    for w in (3.0, 6.0, 9.0):
        r, pk = ac.eval_l1_with_thr(f"F020:POS_+{int(w)}", l1, sc0 + np.where(hit, w, 0.0), km, pack, thr=70.0)
        vk = set(zip(pk["dt"], pk["c6"]))
        mr = df_fine.loc[(df_fine["n_trades"] - r["n_trades"]).abs().idxmin()]
        r.update({
            "mode": mode, "drop_n": len(bk - vk), "add_n": len(vk - bk),
            "uni_match_thr": mr["thr"], "uni_5y": mr["nav80_5y"], "uni_26": mr["oos26_nav80"],
            "ratio_vs_uni5y": round(r["nav80_5y"] / max(mr["nav80_5y"], 1e-6), 3),
            "ratio_vs_uni26": round(r["oos26_nav80"] / max(mr["oos26_nav80"], 1e-6), 3),
        })
        comp.append(r)
        adds = pk[pk.apply(lambda x: (x["dt"], x["c6"]) in (vk - bk), axis=1)]
        print(f"  [{mode}] F020 POS_+{int(w)}: n={r['n_trades']} add={len(adds)} avg={adds['net_ret'].mean()*100:.2f}% wr={(adds['net_ret']>0).mean()*100:.1f}% | 26_add={(adds['dt']>='2026-01-01').sum()} avg26={adds.loc[adds['dt']>='2026-01-01','net_ret'].mean()*100 if (adds['dt']>='2026-01-01').any() else np.nan:.2f}%")
    return df_fine, pd.DataFrame(comp)


def main() -> None:
    pack = pickle.load(open(ac.W2B_DIR / "_cache_w2b.pkl", "rb"))
    l1 = pack["l1"].copy().reset_index(drop=True)
    tp = set(zip(l1["dt"].astype(str).str[:10], l1["c6"].astype(str).str.zfill(6)))
    _, lus = ac.build_lu_all(["F020"], target_pairs=tp)
    sc0 = l1["old_score_uni"].to_numpy(float)
    km_g23 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)
    tmp = l1.assign(buy_date=l1["dt"].astype(str).str[:10], code6=l1["c6"].astype(str).str.zfill(6), sid="s_20cm_l1_lowopen", score=sc0)
    km_s44 = km_g23 & (l1["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0) & (~h7.build_filter_mask(tmp, wb.W1_RULES, True))

    _, cmp_g23 = _run_suite("G23_RAW", l1, sc0, km_g23, pack, lus["F020"])
    _, cmp_s44 = _run_suite("S44_FILT", l1, sc0, km_s44, pack, lus["F020"])
    out = pd.concat([cmp_g23, cmp_s44], ignore_index=True)
    out.to_csv(CUR / "f020_l1_counterfactual.csv", index=False)
    cols = ["mode", "tag", "n_trades", "add_n", "y21_24_nav80", "y25_nav80", "oos26_nav80", "nav80_5y", "mdd80", "wr80", "bl7%", "uni_match_thr", "uni_5y", "uni_26", "ratio_vs_uni5y", "ratio_vs_uni26"]
    print("\n=== F020 VS UNIFORM L1 THRESHOLD COUNTERFACTUAL ===")
    print(out[cols].to_string(index=False))


if __name__ == "__main__":
    main()
