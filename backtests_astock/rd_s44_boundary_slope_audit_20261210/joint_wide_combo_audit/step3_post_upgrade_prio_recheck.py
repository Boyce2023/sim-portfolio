#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_post_upgrade_prio_recheck.py — Post-upgrade cross-strategy & intra-20cm priority recheck."""
from __future__ import annotations

import json, time
import pandas as pd
import _jw_assembler as jwa, _jw_common as jwc, _jw_eval as jwe


def _cases(pm_h: dict[str, float], pm_l: dict[str, float], sp0: dict[str, float]) -> list[tuple[str, dict, dict, dict, bool]]:
    def _p(ov: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
        return ({**pm_h, **{k: v for k, v in ov.items() if k in pm_h}}, {**pm_l, **ov})
    def _sp(a: int, b: int, c: int) -> dict[str, float]:
        return {"s_20cm_l4_v11": float(a), "s_20cm_l2_inst": float(b), "s_20cm_l1_lowopen": float(c)}
    r20_all = lambda x: {"s_20cm_l4_v11": x, "s_20cm_l2_inst": x + 0.05 if x < 10 else x, "s_20cm_l1_lowopen": x + 0.10 if x < 10 else x}
    return [
        ("00_S44_Default_Prio", pm_h, pm_l, sp0, True),
        ("P20_L2_gt_L4_gt_L1", pm_h, pm_l, _sp(2, 1, 3), True),
        ("P20_L4_gt_L1_gt_L2", pm_h, pm_l, _sp(1, 3, 2), True),
        ("P20_L1_gt_L4_gt_L2", pm_h, pm_l, _sp(2, 3, 1), True),
        ("P20_L2_gt_L1_gt_L4", pm_h, pm_l, _sp(3, 1, 2), True),
        ("P20_L1_gt_L2_gt_L4", pm_h, pm_l, _sp(3, 2, 1), True),
        ("P20_EqualPrio_ByScore", pm_h, pm_l, _sp(1, 1, 1), True),
        ("SW_SH_gt_S34", *_p({"s_high": 1.0, "s_3to4": 2.0}), sp0, True),
        ("SW_S45_gt_S23", *_p({"s_4to5": 3.5}), sp0, True),
        ("SW_S12_gt_S45", *_p({"s_1to2": 4.3}), sp0, True),
        ("SW_S12_gt_S23", *_p({"s_1to2": 3.5}), sp0, True),
        ("SW_S23_gt_SH", *_p({"s_2to3": 1.5}), sp0, True),
        ("SW_S12_gt_S34", *_p({"s_1to2": 0.8}), sp0, True),
        ("SW_20cm_gt_FG", *_p(r20_all(11.0)), sp0, True),
        ("SW_20cm_gt_Phase1_A935", *_p(r20_all(9.0)), sp0, True),
        ("SW_20cm_gt_S12", *_p(r20_all(4.8)), sp0, True),
        ("SW_20cm_TopAfterTier0", *_p(r20_all(0.5)), sp0, True),
        ("SW_FG_gt_Phase1_A935", *_p({"s_fangong": 9.0}), sp0, True),
        ("SW_S5ban_After_S34", *_p({"s_5ban": 1.5}), sp0, True),
        ("SW_Duli20_After_20cm", *_p({"s_duli_20cm": 13.5}), sp0, True),
        ("SW_PureFlatPrio_NoPhase", pm_h, pm_l, sp0, False),
    ]


def main() -> None:
    t0 = time.time()
    sp = json.loads((jwc.JW_DIR / "core_wide_split.json").read_text(encoding="utf-8"))
    base = jwa.load_joint_base()
    core_m, wide_p = set(sp["core_main"]), set(sp["clean_wide_pool"])
    v2_c, v3_c = jwa.assemble_joint_dfs(base, core_m, wide_p, k_cap=1)
    v2_n, v3_n = jwa.assemble_joint_dfs(base, core_m, set())

    rows, diffs, ref_t = [], [], None
    for pool_lbl, v2, v3, cands in [
        ("ArchC_Final", v2_c, v3_c, _cases(base["pm_h"], base["pm_l"], base["sp_h"])),
        ("Core8_NarrowOnly", v2_n, v3_n, _cases(base["pm_h"], base["pm_l"], base["sp_h"])[:14]),
    ]:
        for tg, p2, p3, spx, ph in cands:
            r, _, ctx = jwe.eval_joint_portfolio(f"{pool_lbl}__{tg}", base, base["assets"], v2, v3, "arch_a", p2, p3, spx, spx, ph)
            rows.append({"pool": pool_lbl, "prio_tag": tg, **r})
            t2, t3 = ctx["r2"]["tdf"], ctx["r3"]["tdf"]
            k2 = {(x.buy_date, x.sid, x.code6): (x.name, float(x.net_ret)) for x in t2.itertuples(index=False)}
            k3 = {(x.buy_date, x.sid, x.code6): (x.name, float(x.net_ret)) for x in t3.itertuples(index=False)}
            if tg == "00_S44_Default_Prio":
                ref_t = (k2, k3)
            elif ref_t is not None:
                for ep, rk, ck in [("M2", ref_t[0], k2), ("M3", ref_t[1], k3)]:
                    for k in sorted(set(rk) - set(ck)):
                        diffs.append({"pool": pool_lbl, "prio_tag": tg, "epoch": ep, "side": "LOST_VS_S44", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": rk[k][0], "ret80%": round(rk[k][1] * 100, 2)})
                    for k in sorted(set(ck) - set(rk)):
                        diffs.append({"pool": pool_lbl, "prio_tag": tg, "epoch": ep, "side": "GAINED_VS_S44", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ck[k][0], "ret80%": round(ck[k][1] * 100, 2)})

    pd.DataFrame(rows).to_csv(jwc.JW_DIR / "post_upgrade_prio_recheck.csv", index=False)
    pd.DataFrame(diffs).to_csv(jwc.JW_DIR / "post_upgrade_prio_diffs.csv", index=False)
    print(f"[Step3 Prio DONE in {time.time()-t0:.1f}s] rows={len(rows)}, diffs={len(diffs)}")


if __name__ == "__main__":
    main()
