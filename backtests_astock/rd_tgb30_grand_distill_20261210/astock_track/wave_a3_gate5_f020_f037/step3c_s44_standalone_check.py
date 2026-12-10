#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3c_s44_standalone_check.py — Check standalone legs under TRUE S4.4 (3to4 no-T17, L4 w/ sw2<4+W1, L2 w3a)."""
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
import _w4a_builder as wb  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step1_lo_factor_ablation as s1  # noqa: E402
import step3_q32_l2_abear_and_b2_agri as q32  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL  # noqa: E402


def main() -> None:
    d34 = pickle.load(open(ac.W2A_DIR / "_cache/w2a_3to4_data.pkl", "rb"))
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    pack = pickle.load(open(ac.W2B_DIR / "_cache_w2b.pkl", "rb"))
    w3a = pickle.load(open(wb.MAR / "wave3a_live_parity_and_20cm_drill/_cache_w3a_live_parity.pkl", "rb"))
    w3 = w3a["modes"]["kpl_zsxq_fixed"]["d80"]
    pre_c2 = q32._get_exact_l2_pre_c2_scores(w3)
    w3 = q32._adj_l2_abear(w3, 0.0, 0.0, pre_c2)

    tp = (
        set(zip(d34["df_all"]["dt"].astype(str).str[:10], d34["df_all"]["c6"].astype(str).str.zfill(6)))
        | set(zip(w3["buy_date"].astype(str).str[:10], w3["code6"].astype(str).str.zfill(6)))
        | set(zip(pack["l4"]["dt"].astype(str).str[:10], pack["l4"]["c6"].astype(str).str.zfill(6)))
    )
    _, lus = ac.build_lu_all(["F025", "F029", "F031", "F034", "F037"], target_pairs=tp)

    # 1. TRUE S4.4 3to4 standalone for F037
    df34 = d34["df_all"]
    sc34_43 = df34["base_sc"].to_numpy(float)
    sc34_44 = sc34_43 - df34["f_T17_to_out"].to_numpy(float)
    h37 = np.array([lus["F037"].get((str(d)[:10], str(c).zfill(6)), {}).get("t1_no_inst_hi_px", 0.0) >= 1.0 for d, c in zip(df34["dt"], df34["c6"])])
    r34 = []
    for nm_b, sc_b in [("S43", sc34_43), ("S44_TRUE", sc34_44)]:
        ev0 = s1.eval_3to4_variant(d34, s42, sc_b, 90.0, True)
        r34.append(s1._flatten_ev(nm_b, "00_BASE", ev0))
        for w in (-4.0, -8.0, -12.0, -999.0):
            lbl = "VETO" if w < -900 else str(int(w))
            ev = s1.eval_3to4_variant(d34, s42, sc_b + np.where(h37, w, 0.0), 90.0, True)
            r34.append(s1._flatten_ev(nm_b, f"REV_{lbl}", ev, ev0["_picked"]))
    df_r34 = pd.DataFrame(r34)
    df_r34.to_csv(CUR / "f037_3to4_s43_vs_s44_standalone.csv", index=False)
    print("=== F037 ON 10cm:3to4 (S4.3 VS TRUE S4.4 STANDALONE) ===")
    print(df_r34[["strategy", "variant", "21_24_n", "21_24_nav80", "25_n", "25_nav80", "26_n", "26_nav80", "5Y_nav80", "5Y_mdd80", "drop_n", "add_n"]].to_string(index=False))

    # 2. w3_l2 2025-2026 standalone pre-C2 vs post-C2
    w3_l2 = w3[w3["sid"] == "s_20cm_l2_inst"].copy().reset_index(drop=True)
    w3_l2 = w3_l2[~h7.build_filter_mask(w3_l2, wb.W1_RULES, True)].copy().reset_index(drop=True)
    print("\n=== w3_l2 (2025-2026) STANDALONE C2 TIMING CHECK ===")
    for fid, key, weights in [("F025", "rebound_1b_gap4", (-3,-6,-9,-999)), ("F029", "t2_ho_dump_before_zt", (-3,-6,-9,-999)), ("F034", "t1_yizi_leak_vol", (3,6,9))]:
        hit = np.array([lus[fid].get((str(d)[:10], str(c).zfill(6)), {}).get(key, 0.0) >= 1.0 for d, c in zip(w3_l2["buy_date"], w3_l2["code6"])])
        for timing in ("post_C2", "pre_C2"):
            for w in (0,) + weights:
                sc = w3_l2["score"].to_numpy(float).copy()
                if w != 0:
                    if timing == "post_C2":
                        sc = sc + np.where(hit, float(w), 0.0)
                    else:
                        c2p = w3_l2["c2_yield_pen"].fillna(0.0).to_numpy(float)
                        elig = w3_l2["l2_c2_yield_elig"].eq(True).to_numpy(bool)
                        for idx in np.flatnonzero(hit):
                            if c2p[idx] < 0:
                                sc_pre = sc[idx] - c2p[idx]
                                sc[idx] = max(70.01, sc_pre + w + c2p[idx]) if (sc_pre + w >= 70.0) else (sc_pre + w)
                            else:
                                sc[idx] += w
                sub = w3_l2[sc >= 70.0].copy()
                sub["_sc"] = sc[sc >= 70.0]
                m_c2y = sub["l2_c2_yield_elig"].eq(True) & (sub["c2_yield_pen"] == 0.0)
                if m_c2y.any():
                    sub.loc[m_c2y, "_sc"] = np.maximum(70.01, sub.loc[m_c2y, "_sc"] - 5.0)
                sub["_ls"] = sub["_sc"] + sub["l2_tiebreak_bonus"].fillna(0.0)
                pk = sub.sort_values(["buy_date", "_ls", "tie_amt_bps"], ascending=[True, False, False]).drop_duplicates("buy_date")
                n25 = int((pk["buy_date"] < "2026-01-01").sum()); nav25 = float(np.prod(1.0 + pk.loc[pk["buy_date"] < "2026-01-01", "net_ret"]))
                n26 = int((pk["buy_date"] >= "2026-01-01").sum()); nav26 = float(np.prod(1.0 + pk.loc[pk["buy_date"] >= "2026-01-01", "net_ret"]))
                print(f"  {fid} {timing:7s} w={w:+4d}: 25=({n25},{nav25:.3f}x) 26=({n26},{nav26:.3f}x)")


if __name__ == "__main__":
    main()
