#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_2y_astock2_joint.py — 2Y (472d: 2025 IS / 2026 OOS / 2026H2 / Ext26) S6.2 + astock2 joint ablation."""
from __future__ import annotations

import pickle, sys, time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _w6_common import OUT, RD_S62, apply_oh3, load_base_ctx, p3  # noqa: E402
from _w6_eval import _ex_top2_prod  # noqa: E402
from _w6_tr_core import load_aux_packs  # noqa: E402
from _w6_tr_ops import op_3to4_zombies, op_5ban_yizi_le2, op_l4_tox_clean  # noqa: E402
from _w6_tr_ops2 import load_w2_astock2_helper, op_abn12_s4_lt13t  # noqa: E402


def main() -> None:
    t0 = time.time()
    w2h = load_w2_astock2_helper()
    extra = set(w2h["pool_2y"]["code6"].astype(str).str.zfill(6))
    abn_c = set(pickle.load(open(RD_S62 / "w4_hard_gates_10cm_midhigh/_cache/w4_abn12_full_legs.pkl", "rb"))["s4_sim"]["code6"].astype(str).str.zfill(6))
    l4_c = set(pickle.load(open(RD_S62 / "w3_hard_gates_20cm/_cache_w3_20cm_gates.pkl", "rb"))["df_l4"]["code6"].astype(str).str.zfill(6))
    ctx = load_base_ctx(extra | abn_c | l4_c)
    aux = load_aux_packs(ctx)

    cal_l, cal_26 = ctx["cal_l"], ctx["cal_26"]
    pa, hs, zd, mk, sm = ctx["prev_all"], ctx["hs300_map"], ctx["zdjk_fn"], ctx["mkt_amt_t"], ctx["stk_map"]
    hi_l = str(cal_l[-1])

    def _tag(d: pd.DataFrame) -> pd.DataFrame:
        return w2h["tag_fn"](d, pa, w2h["daily_sig"], w2h["l3_info"], w2h["code_to_l3"])

    v3_oh, ve_oh = apply_oh3(ctx["v3_p0"]), apply_oh3(ctx["ve_p0"])
    t2_0, t2e_0 = ctx["t2_abn"], ctx["t2_ext"]
    v3_core = op_5ban_yizi_le2(op_3to4_zombies(v3_oh, aux), aux)
    ve_core = op_5ban_yizi_le2(op_3to4_zombies(ve_oh, aux), aux)
    _, v3_cl4, ve_cl4 = op_l4_tox_clean(ctx["v2_p0"], v3_core, ve_core, aux, ctx)
    t2_s4, t2e_s4 = op_abn12_s4_lt13t(t2_0, t2e_0, aux, ctx)

    bases = [
        ("B1_OH3", _tag(v3_oh), _tag(ve_oh), _tag(t2_0), _tag(t2e_0), "score_fjoint"),
        ("B2_S62_Core", _tag(v3_core), _tag(ve_core), _tag(t2_0), _tag(t2e_0), "score_fjoint"),
        ("B3_Core_L4Tox", _tag(v3_cl4), _tag(ve_cl4), _tag(t2_0), _tag(t2e_0), "score_fjoint"),
        ("B4_Core_L4Tox_AbnS4", _tag(v3_cl4), _tag(ve_cl4), _tag(t2_s4), _tag(t2e_s4), "score_fjoint"),
    ]
    w2_modes = [
        ("00_NoAstock2", None, 0.0, False, ""),
        ("CProt_aiTop2", None, 0.0, True, "ai_top2"),
        ("CProt_consecTop2", None, 0.0, True, "consec_top2_2d"),
        ("CF_aiTop2Tech_p8", "ai_top2_tech", 8.0, False, ""),
        ("CProt_Top2_Plus_CF_p8", "ai_top2_tech", 8.0, True, "ai_top2"),
    ]

    rows: list[dict[str, Any]] = []
    wins = [("M3_2Y", "2025-02-13", hi_l), ("IS_2025", "2025-02-13", "2025-12-31"), ("OOS_2026", "2026-01-01", hi_l), ("2026H2", "2026-07-01", hi_l)]
    for bname, v3b, veb, t2b, t2eb, sc_col in bases:
        rk0 = w2h["mk_rk_fn"](False, "")
        r3_ref = p3.run_s6_forward_mirror(v3b, t2b, sm, rk0, cal_l, pa, hs, 120.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk)
        for mname, sig, pts, p5, rcol in w2_modes:
            v3f = w2h["inj_fn"](v3b, w2h["pool_2y"], sig, pts, sc_col, "2025-02-13", hi_l) if sig else v3b.assign(is_promoted=False)
            vef = w2h["inj_fn"](veb, w2h["pool_2y"], sig, pts, sc_col, "2026-01-05", cal_26[-1]) if sig else veb.assign(is_promoted=False)
            rk = w2h["mk_rk_fn"](p5, rcol)
            r3_80 = p3.run_s6_forward_mirror(v3f, t2b, sm, rk, cal_l, pa, hs, 80.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk)
            r3_120 = p3.run_s6_forward_mirror(v3f, t2b, sm, rk, cal_l, pa, hs, 120.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk)
            re_80 = p3.run_s6_forward_mirror(vef, t2eb, sm, rk, cal_26, pa, hs, 80.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk)
            re_120 = p3.run_s6_forward_mirror(vef, t2eb, sm, rk, cal_26, pa, hs, 120.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk)
            lk = p3.strip_luck_vs_ref(v3b, r3_ref["tdf"], v3f, t2b, r3_120, sm, rk, cal_l, pa, hs, 120.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk, ref_t2_df=t2b) if mname != "00_NoAstock2" else None
            for wn, lo, hi in wins:
                p80 = p3._compute_perf(r3_80["cal"], r3_80["dr"], r3_80["c300"], lo, hi)
                p120 = p3._compute_perf(r3_120["cal"], r3_120["dr"], r3_120["c300"], lo, hi)
                st = r3_120["tdf"][(r3_120["tdf"]["buy_date"] >= lo) & (r3_120["tdf"]["buy_date"] <= hi)]
                rv = st["net_ret"].to_numpy(float) if not st.empty else np.array([])
                casc = p120["nav"] if lk is None else p3._compute_perf(lk["res_casc"]["cal"], lk["res_casc"]["dr"], lk["res_casc"]["c300"], lo, hi)["nav"]
                rows.append({"base": bname, "astock2_mode": mname, "window": wn, "n_tr": len(st), "wr120%": round(float((rv > 0).mean() * 100), 1) if len(rv) else 0.0, "nav_80x": p80["nav"], "nav_120x": p120["nav"], "casc_120x": casc, "exTop2_120x": _ex_top2_prod(rv), "mdd_120%": p120["mdd%"], "calmar120": p120["calmar"], "ex300_120pp": p120["ex300_pp"], "drop_n": lk["drop_n"] if lk else 0, "add_n": lk["add_n"] if lk else 0})
            pe80, pe120 = p3._compute_perf(re_80["cal"], re_80["dr"], re_80["c300"], "2026-01-05", cal_26[-1]), p3._compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], "2026-01-05", cal_26[-1])
            rve = re_120["tdf"]["net_ret"].to_numpy(float) if not re_120["tdf"].empty else np.array([])
            rows.append({"base": bname, "astock2_mode": mname, "window": "Ext26", "n_tr": len(re_120["tdf"]), "wr120%": round(float((rve > 0).mean() * 100), 1) if len(rve) else 0.0, "nav_80x": pe80["nav"], "nav_120x": pe120["nav"], "casc_120x": pe120["nav"], "exTop2_120x": _ex_top2_prod(rve), "mdd_120%": pe120["mdd%"], "calmar120": pe120["calmar"], "ex300_120pp": pe120["ex300_pp"], "drop_n": 0, "add_n": 0})
            m2y = next(r for r in rows if r["base"] == bname and r["astock2_mode"] == mname and r["window"] == "M3_2Y")
            o26 = next(r for r in rows if r["base"] == bname and r["astock2_mode"] == mname and r["window"] == "OOS_2026")
            print(f"[{bname:20s} | {mname:21s}] 2Y={m2y['nav_120x']:9.1f}x(casc={m2y['casc_120x']:9.1f}x) | 2026={o26['nav_120x']:6.1f}x | Ext26={pe120['nav']:6.1f}x", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "w6_s62_2y_astock2_ablation.csv", index=False)
    print(f"[Step 2b DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
