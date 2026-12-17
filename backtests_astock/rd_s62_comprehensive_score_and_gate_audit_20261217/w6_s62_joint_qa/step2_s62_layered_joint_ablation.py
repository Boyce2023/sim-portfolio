#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_s62_layered_joint_ablation.py — Unified S6.2 5Y layered joint ablation across all 8 workers."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _w6_common import OUT, apply_oh3, load_base_ctx  # noqa: E402
from _w6_eval import build_ref, eval_variant  # noqa: E402
from _w6_tr_core import load_aux_packs  # noqa: E402
from _w6_tr_ops import op_3to4_zombies, op_5ban_yizi_le2, op_l2_tox, op_l4_tox_clean, op_s1c_5y  # noqa: E402
from _w6_tr_ops2 import op_abn12_s4_lt13t, op_w1_rule, op_w9_l1_bonus  # noqa: E402


def main() -> None:
    import pickle
    t0 = time.time()
    from _w6_common import RD_S62
    abn_c = set(pickle.load(open(RD_S62 / "w4_hard_gates_10cm_midhigh/_cache/w4_abn12_full_legs.pkl", "rb"))["s4_sim"]["code6"].astype(str).str.zfill(6))
    l4_c = set(pickle.load(open(RD_S62 / "w3_hard_gates_20cm/_cache_w3_20cm_gates.pkl", "rb"))["df_l4"]["code6"].astype(str).str.zfill(6))
    w9_c = set(pd.read_parquet(RD_S62 / "w9_reverse_bonus_factors/_cache/w9_full_pools.parquet", columns=["code6"])["code6"].astype(str).str.zfill(6))
    ctx = load_base_ctx(abn_c | l4_c | w9_c)
    aux = load_aux_packs(ctx)

    v2_p0, v3_p0, ve_p0, t2_0, t2e_0 = ctx["v2_p0"], ctx["v3_p0"], ctx["ve_p0"], ctx["t2_abn"], ctx["t2_ext"]
    v2_oh, v3_oh, ve_oh = apply_oh3(v2_p0), apply_oh3(v3_p0), apply_oh3(ve_p0)
    ref_p0 = build_ref(v2_p0, v3_p0, ve_p0, t2_0, t2e_0, ctx)
    ref_oh = build_ref(v2_oh, v3_oh, ve_oh, t2_0, t2e_0, ctx)

    # Precompute common building blocks on OH3
    v2_s1c = op_s1c_5y(v2_oh, aux)
    v2_z34, v3_z34, ve_z34 = op_3to4_zombies(v2_oh, aux), op_3to4_zombies(v3_oh, aux), op_3to4_zombies(ve_oh, aux)
    v2_core = op_3to4_zombies(v2_s1c, aux)
    v3_core = op_5ban_yizi_le2(v3_z34, aux)
    ve_core = op_5ban_yizi_le2(ve_z34, aux)

    v2_l4t, v3_l4t, ve_l4t = op_l4_tox_clean(v2_oh, v3_oh, ve_oh, aux, ctx)
    v2_core_l4t, v3_core_l4t, ve_core_l4t = op_l4_tox_clean(v2_core, v3_core, ve_core, aux, ctx)
    t2_s4, t2e_s4 = op_abn12_s4_lt13t(t2_0, t2e_0, aux, ctx)
    v2_dp2, v3_dp2, ve_dp2 = op_w9_l1_bonus(v2_oh, v3_oh, ve_oh, aux, ctx, "dp2_flip", 3.0)
    v2_ztp, v3_ztp, ve_ztp = op_w9_l1_bonus(v2_oh, v3_oh, ve_oh, aux, ctx, "pre20zt_pb", 5.0)

    specs = [
        ("L0_P0_S61_Base", "L0_Base", "Active S6.1 baseline", v2_p0, v3_p0, ve_p0, t2_0, t2e_0),
        ("L1_S61_OH3", "L1_OH3", "W4 approved OH3 F_Joint", v2_oh, v3_oh, ve_oh, t2_0, t2e_0),
        ("L2_OH3_Plus_S1c5Y", "L2_Parity", "OH3 + 1to2 S1c unified 5Y >=1.3T", v2_s1c, v3_oh, ve_oh, t2_0, t2e_0),
        ("L2_OH3_Plus_3to4Zombies", "L2_Parity", "OH3 + 3to4 drop 4 zombies (T09/15/18/21)", v2_z34, v3_z34, ve_z34, t2_0, t2e_0),
        ("L2_OH3_Plus_5banYizi2", "L2_Parity", "OH3 + 5ban yizi<=2 parity", v2_oh, op_5ban_yizi_le2(v3_oh, aux), op_5ban_yizi_le2(ve_oh, aux), t2_0, t2e_0),
        ("L3_W1_3to4_zt20eq1_m6", "L3_W1", "OH3 + W1 3to4 zt20==1 -6", op_w1_rule(v2_oh, "3to4_zt20eq1", -6.0), op_w1_rule(v3_oh, "3to4_zt20eq1", -6.0), op_w1_rule(ve_oh, "3to4_zt20eq1", -6.0), t2_0, t2e_0),
        ("L3_W1_2to3_shallow_m8", "L3_W1", "OH3 + W1 2to3 ret20>=20&dd20>-10 -8", op_w1_rule(v2_oh, "2to3_shallow_slow", -8.0), op_w1_rule(v3_oh, "2to3_shallow_slow", -8.0), op_w1_rule(ve_oh, "2to3_shallow_slow", -8.0), t2_0, t2e_0),
        ("L3_W1_L1_stepup_m6", "L3_W1", "OH3 + W1 L1 stepup20>5% -6", op_w1_rule(v2_oh, "L1_stepup20_gt5", -6.0), op_w1_rule(v3_oh, "L1_stepup20_gt5", -6.0), op_w1_rule(ve_oh, "L1_stepup20_gt5", -6.0), t2_0, t2e_0),
        ("L3_W1_1to2_nozt15_m35", "L3_W1", "OH3 + W1 1to2 zt20==0&ret20>=15 -35", op_w1_rule(v2_oh, "1to2_nozt15", -35.0), op_w1_rule(v3_oh, "1to2_nozt15", -35.0), op_w1_rule(ve_oh, "1to2_nozt15", -35.0), t2_0, t2e_0),
        ("L3_Gates_L4_ToxClean", "L3_Gates", "OH3 + W3 L4 TOX_TRUE_EVIL clean", v2_l4t, v3_l4t, ve_l4t, t2_0, t2e_0),
        ("L3_Gates_L2_ToxAOnly", "L3_Gates", "OH3 + W5 L2 veto A_True_Toxic only", op_l2_tox(v2_oh, aux, False), op_l2_tox(v3_oh, aux, False), op_l2_tox(ve_oh, aux, False), t2_0, t2e_0),
        ("L3_Gates_L2_ToxAPlusD", "L3_Gates", "OH3 + W5 L2 veto A+D (text claim)", op_l2_tox(v2_oh, aux, True), op_l2_tox(v3_oh, aux, True), op_l2_tox(ve_oh, aux, True), t2_0, t2e_0),
        ("L3_Gates_Abn12_S4All", "L3_Gates", "OH3 + W4 abn12 S4_Pure<1.3T", v2_oh, v3_oh, ve_oh, t2_s4, t2e_s4),
        ("L3_Gates_4to5_DropLt13T", "L3_Gates", "OH3 + W5 4to5 veto <1.3T", v2_oh[~((v2_oh["sid"] == "s_4to5") & (v2_oh["mkt_t1_T"] < 1.3))], v3_oh[~((v3_oh["sid"] == "s_4to5") & (v3_oh["mkt_t1_T"] < 1.3))], ve_oh[~((ve_oh["sid"] == "s_4to5") & (ve_oh["mkt_t1_T"] < 1.3))], t2_0, t2e_0),
        ("L3_Gates_L2_DropLt13T", "L3_Gates", "OH3 + W5 L2 veto <1.3T", v2_oh[~((v2_oh["sid"] == "s_20cm_l2_inst") & (v2_oh["mkt_t1_T"] < 1.3))], v3_oh[~((v3_oh["sid"] == "s_20cm_l2_inst") & (v3_oh["mkt_t1_T"] < 1.3))], ve_oh[~((ve_oh["sid"] == "s_20cm_l2_inst") & (ve_oh["mkt_t1_T"] < 1.3))], t2_0, t2e_0),
        ("L3_W9_L1_dP2_flip_p3", "L3_W9", "OH3 + W9 L1 dP2_siph<0 flip +3", v2_dp2, v3_dp2, ve_dp2, t2_0, t2e_0),
        ("L3_W9_L1_pre20zt_pb_p5", "L3_W9", "OH3 + W9 L1 pre20zt+pb +5", v2_ztp, v3_ztp, ve_ztp, t2_0, t2e_0),
        ("L4_S62_Core_5Y", "L4_Core", "S62 Core: OH3 + S1c5Y + 3to4Z + 5banYizi<=2", v2_core, v3_core, ve_core, t2_0, t2e_0),
        ("L5_S62_Core_Plus_L4Tox", "L5_Joint", "S62 Core + W3 L4 TOX_TRUE_EVIL", v2_core_l4t, v3_core_l4t, ve_core_l4t, t2_0, t2e_0),
        ("L5_S62_Core_Plus_L4Tox_AbnS4", "L5_Joint", "S62 Core + L4Tox + abn12 S4<1.3T", v2_core_l4t, v3_core_l4t, ve_core_l4t, t2_s4, t2e_s4),
        ("L5_S62_Pragmatic_Max", "L5_Joint", "Core + L4Tox + AbnS4 + 3to4(zt20=1:-6) + 2to3(sh:-8)", op_w1_rule(op_w1_rule(v2_core_l4t, "3to4_zt20eq1", -6.0), "2to3_shallow_slow", -8.0), op_w1_rule(op_w1_rule(v3_core_l4t, "3to4_zt20eq1", -6.0), "2to3_shallow_slow", -8.0), op_w1_rule(op_w1_rule(ve_core_l4t, "3to4_zt20eq1", -6.0), "2to3_shallow_slow", -8.0), t2_s4, t2e_s4),
    ]

    all_rows, all_diffs = [], []
    for tag, layer, desc, v2, v3, ve, t2, t2e in specs:
        rows, diffs = eval_variant(tag, layer, desc, v2, v3, ve, t2, t2e, ref_p0, ref_oh, ctx)
        all_rows.extend(rows)
        all_diffs.extend(diffs)
        m2 = next(r for r in rows if r["window"] == "M2_IS")
        m3 = next(r for r in rows if r["window"] == "M3_OOS")
        ex = next(r for r in rows if r["window"] == "Ext26")
        print(f"[{tag:28s}] M2={m2['nav_120x']:9.1f}x(casc={m2['casc_120x']:9.1f}x,mdd={m2['mdd_120%']}%) | M3={m3['nav_120x']:9.1f}x(casc={m3['casc_120x']:9.1f}x,mdd={m3['mdd_120%']}%) | Ext26={ex['nav_120x']:6.1f}x", flush=True)

    pd.DataFrame(all_rows).to_csv(OUT / "w6_s62_layered_ablation.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(OUT / "w6_s62_trade_diffs.csv", index=False)
    print(f"[Step 2 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
