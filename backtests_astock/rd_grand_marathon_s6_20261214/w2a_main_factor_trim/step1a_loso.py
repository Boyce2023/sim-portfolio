#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1a_loso.py — Leave-One-Strategy-Out (LOSO) sensitivity + _strip_luck_forward on S5.0 10 strategies."""
from __future__ import annotations

import time
from typing import Any
import numpy as np
import pandas as pd

import _trim_common as wc  # noqa: E402


def _solo_stats(tdf_base: pd.DataFrame, sid: str) -> dict[str, Any]:
    sub = tdf_base[tdf_base["sid"] == sid] if (tdf_base is not None and not tdf_base.empty) else pd.DataFrame()
    if sub.empty:
        return {"solo_n": 0, "solo_wr%": 0.0, "solo_avg80%": 0.0, "solo_ex1_avg%": 0.0, "solo_med%": 0.0, "solo_bl7%": 0.0, "solo_nav80x": 1.0, "solo_nav120x": 1.0}
    r80 = sub["net_ret"].to_numpy(float)
    r120 = (1.0 + r80) / 0.992 * 0.988 - 1.0
    ex1 = float(np.delete(r80, int(np.argmax(r80))).mean() * 100.0) if (len(r80) > 1 and np.max(r80) > 0) else float(r80.mean() * 100.0)
    return {
        "solo_n": int(len(r80)), "solo_wr%": round(float((r80 > 0).mean() * 100.0), 1),
        "solo_avg80%": round(float(r80.mean() * 100.0), 2), "solo_ex1_avg%": round(ex1, 2),
        "solo_med%": round(float(np.median(r80) * 100.0), 2), "solo_bl7%": round(float((r80 < -0.07).mean() * 100.0), 1),
        "solo_nav80x": round(float(np.prod(1.0 + r80)), 2), "solo_nav120x": round(float(np.prod(1.0 + r120)), 2),
    }


def _strip_luck(env: dict[str, Any], v2: pd.DataFrame, v3: pd.DataFrame, r2: dict[str, Any], r3: dict[str, Any], rk3) -> tuple[dict[str, Any], dict[str, Any]]:
    st, cache = env["st"], env["cache"]
    base = st["ctx"]["base"]
    lk2 = wc.jwe._strip_luck_joint(
        base["assets"], cache["v2_p13"], cache["r2_p13"]["tdf"], v2, r2["tdf"], st["rk2"],
        cache["cal_h"], cache["prev_all"], cache["hs300_map"], base["zdjk_fn"], False, False, cache["mkt_amt_t"], cache["ice_3d_max"], False,
    )
    lk3 = wc.jwe._strip_luck_joint(
        base["assets"], cache["v3_clean"], cache["r3_clean"]["tdf"], v3, r3["tdf"], rk3,
        cache["cal_l"], cache["prev_all"], cache["hs300_map"], base["zdjk_fn"], True, False, cache["mkt_amt_t"], cache["ice_3d_max"], True,
    )
    return lk2, lk3


def main() -> None:
    t0 = time.time()
    env = wc.load_s5_env()
    st, cache = env["st"], env["cache"]
    v2_0, v3_0 = cache["v2_p13"], cache["v3_clean"]

    specs: list[tuple[str, list[str], Any]] = [("00_S5_BASE", [], env["rk_p01"])]
    for sid in wc.MAIN_10_SIDS:
        specs.append((f"DROP_{sid}", [sid], env["rk_p01"]))
    specs.append(("DROP_ALL_20CM", ["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"], env["rk_p01"]))
    specs.append(("OPT_s_5ban_p125", [], env["rk_p125"]))

    rows = []
    for tag, drops, rk3 in specs:
        v2 = v2_0[~v2_0["sid"].isin(drops)].copy() if drops else v2_0.copy()
        v3 = v3_0[~v3_0["sid"].isin(drops)].copy() if drops else v3_0.copy()
        r2, r3 = wc.run_s5_pair(env, v2, v3, rk3=rk3)
        w8 = wc.enrich_w8(st, r2, r3)
        lk2, lk3 = _strip_luck(env, v2, v3, r2, r3, rk3)
        t_all_base = pd.concat([cache["r2_p13"]["tdf"], cache["r3_clean"]["tdf"]], ignore_index=True)
        solo = _solo_stats(t_all_base, drops[0]) if len(drops) == 1 else _solo_stats(pd.DataFrame(), "")

        for per, m in w8.items():
            lk = lk2 if per in ("P1a_21_24Q3", "P1b_24Q4_924", "M2_Hist9S") else (lk3 if per in ("P2_2025", "P3_2026_OOS", "P4_26H2", "M3_Live2Y") else None)
            sc80 = lk["stripCasc_26x"] if (lk and per == "P3_2026_OOS" and np.isfinite(lk["stripCasc_26x"])) else (lk["stripCasc_80x"] if (lk and per in ("M2_Hist9S", "M3_Live2Y")) else np.nan)
            st1_lk = lk["stripTop1_80x"] if (lk and per in ("M2_Hist9S", "M3_Live2Y")) else np.nan
            rows.append({
                "variant": tag, "dropped": ",".join(drops) if drops else "NONE", "period": per,
                "n": m["n"], "wr%": m["wr%"], "avg%": m["avg%"], "exTop1_avg%": m["exTop1_avg%"], "med%": m["median%"],
                "plr": m["plr"], "bl7%": m["bl7%"], "dew_avg%": m["dew_avg%"],
                "nav_80x": m["nav_80x"], "nav_120x": m["nav_120x"], "c300_x": m["c300_x"],
                "geo_ex300_80x": m["geo_ex300_80x"], "arith_ex300_80pp": m["arith_ex300_80pp"],
                "geo_ex300_120x": m["geo_ex300_120x"], "arith_ex300_120pp": m["arith_ex300_120pp"],
                "mdd_80%": m["mdd_80%"], "mdd_120%": m["mdd_120%"], "calmar": m["calmar"], "stripTop1_80x": m["stripTop1_80x"],
                "stripCasc_80x": sc80, "lk_stripTop1_80x": st1_lk,
                "drop_n": lk["drop_n"] if lk else 0, "add_n": lk["add_n"] if lk else 0,
                "swap_n": lk["swap_n"] if lk else 0, "unlock_n": lk["unlock_n"] if lk else 0, "casc_n": lk["casc_n"] if lk else 0,
                **solo,
            })
        print(f"  [{tag:20s}] M2={w8['M2_Hist9S']['nav_80x']:.1f}x(stC={lk2['stripCasc_80x']}) M3={w8['M3_Live2Y']['nav_80x']:.1f}x(stC={lk3['stripCasc_80x']}) 26OOS={w8['P3_2026_OOS']['nav_80x']:.1f}x", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(wc.OUT_DIR / "main_loso_matrix.csv", index=False)
    print(f"[LOSO DONE in {time.time()-t0:.1f}s] rows={len(df)}")


if __name__ == "__main__":
    main()
