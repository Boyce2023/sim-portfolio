#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_nopromote_vs_reorder.py — Compare Traditional Reorder vs Strict No-Promote across all Group 1 + 2 specs."""
from __future__ import annotations

import json, pickle, sys, time
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
ERA_INJ = SIM / "backtests_astock/rd_era_divergence_2025_2026_20261214/injector"
for _p in (ERA_INJ, CUR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd
from _era_engines import ALL_STRATS, load_all_engines
from _s5_common import OUT_DIR, RELAY_G5, build_full_hub, eg5
from _s5_specs import build_all_candidate_specs
from _s5_single import eval_single_candidate
from _s5_portfolio import eval_portfolio_variant, prepare_portfolio_state

if str(RELAY_G5) not in sys.path:
    sys.path.insert(0, str(RELAY_G5))
if str(RELAY_G5.parent) not in sys.path:
    sys.path.insert(0, str(RELAY_G5.parent))
import _relay_exit_builder as reb  # noqa: E402
import _relay_mtm_lib as rmtm  # noqa: E402


def main() -> None:
    t0 = time.time()
    st = prepare_portfolio_state(eg5.init_era_gate5())
    hub, _ = build_full_hub(st)
    engines, _ = load_all_engines(ALL_STRATS)
    # Also ensure hub covers single-engine keys (2021-01..2021-11)
    for eng in engines.values():
        hub._buy_keys.update(zip(eng.dts_buy.tolist(), eng.c6s.tolist()))
        hub._sig_keys.update(zip(eng.dts_sig.tolist(), eng.c6s.tolist()))
    hub._sfc_df = None
    hub._auth_df = None
    hub._cache.clear()

    pkg = pickle.load(open(SIM / "backtests_astock/rd_cross_ladder_relay_20261214/_cache/relay_master.pkl", "rb"))
    tox_lu = reb.load_strict_tox_lookup()
    strict_df = reb.make_strict_truedef_fn(tox_lu)
    ov_maps = {
        "ov_s1c": reb.build_exit_override_map(pkg, "1to2", {"mode": "cut_0935_weak", "cond_fn": strict_df}),
        "ov_s2c": reb.build_exit_override_map(pkg, "1to2", {"mode": "tight_1030_vwap", "cond_fn": strict_df}),
    }
    all_codes = set(st["b2"]["code6"].astype(str).str.zfill(6)) | set(st["b3"]["code6"].astype(str).str.zfill(6))
    for eng in engines.values():
        all_codes.update(eng.c6s.tolist())
    sfc_map = rmtm.load_sfc_daily_map(all_codes)

    specs = build_all_candidate_specs(hub, st)
    print(f"[STEP2 INIT in {time.time()-t0:.1f}s] specs={len(specs)} ov_s1c={len(ov_maps['ov_s1c'])} ov_s2c={len(ov_maps['ov_s2c'])}", flush=True)

    # 1. Baseline single-strategy & portfolio records
    base_port = eval_portfolio_variant(st, hub, "00_BASE", [], "ALL_TIME", "NO_PROMOTE", tox_lu, ov_maps, sfc_map)
    single_base = {}
    for sname, eng in engines.items():
        # Reuse summarize directly via dummy NO_PROMOTE with zero delta
        from _s5_single import _summarize_single_df
        single_base[sname] = _summarize_single_df(eng.base_pk, eng.base_dr80, eng.base_pk, eng.dt_col, eng.c6_col, eng.ret_col, eng.cal_arr)

    records: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []

    for idx, sp in enumerate(specs, 1):
        cid, strat = sp["cid"], sp["strategy"]
        eng = engines[strat]
        tracks = ["ALL_TIME", "AMT_13T"] if sp["group"] != "EMERGING" else ["ALL_TIME", "AMT_13T", "AMT_17T"]

        single_res: dict[str, Any] = {}
        port_res: dict[str, Any] = {}
        for trk in tracks:
            s_re = eval_single_candidate(sp, eng, hub, trk, "REORDER", st["ctx"]["base"], tox_lu, ov_maps.get(sp["col"]), sfc_map)
            s_np = eval_single_candidate(sp, eng, hub, trk, "NO_PROMOTE", st["ctx"]["base"], tox_lu, ov_maps.get(sp["col"]), sfc_map)
            single_res[f"{trk}__REORDER"] = s_re
            single_res[f"{trk}__NO_PROMOTE"] = s_np

            p_np = eval_portfolio_variant(st, hub, f"{cid}_{trk}_NP", [sp], trk, "NO_PROMOTE", tox_lu, ov_maps, sfc_map)
            port_res[f"{trk}__NO_PROMOTE"] = p_np
            if trk in ("ALL_TIME", "AMT_13T"):
                p_re = eval_portfolio_variant(st, hub, f"{cid}_{trk}_RE", [sp], trk, "REORDER", tox_lu, ov_maps, sfc_map)
                port_res[f"{trk}__REORDER"] = p_re

            for mname, pres in [(md, port_res[f"{trk}__{md}"]) for md in (("NO_PROMOTE", "REORDER") if f"{trk}__REORDER" in port_res else ("NO_PROMOTE",))]:
                m3 = pres["w8"]["M3_Live2Y"]
                y3 = pres["w8"]["Y3_24_26"]
                p3 = pres["w8"]["P3_2026_OOS"]
                p4 = pres["w8"]["P4_26H2"]
                p1a = pres["w8"]["P1a_21_24Q3"]
                sres = single_res[f"{trk}__{mname}"]
                flat_rows.append({
                    "cid": cid, "group": sp["group"], "strategy": strat, "track": trk, "mode": mname,
                    "label": sp["label"],
                    # Single strategy metrics
                    "s_Y3_80x": sres["Y3"]["nav_80x"], "s_Y3_wr": sres["Y3"]["wr%"], "s_Y3_ex1dew": sres["Y3"]["exTop1_dew%"], "s_Y3_med": sres["Y3"]["median%"],
                    "s_M3_80x": sres["M3"]["nav_80x"], "s_M3_wr": sres["M3"]["wr%"], "s_M3_ex1dew": sres["M3"]["exTop1_dew%"], "s_M3_med": sres["M3"]["median%"],
                    "s_M3_dn": sres["M3"]["drop_n"], "s_M3_dmean": sres["M3"]["drop_mean%"], "s_M3_dlr": sres["M3"]["drop_loss_ratio"],
                    # Portfolio metrics
                    "P1a_80x": p1a["nav_80x"],
                    "Y3_80x": y3["nav_80x"], "Y3_wr": y3["wr%"], "Y3_dew": y3["dew_avg%"], "Y3_ex1dew": y3["exTop1_dew%"], "Y3_med": y3["median%"],
                    "Y3_stC": pres["stCasc_80x"]["Y3_24_26"], "Y3_dn": pres["marg"]["Y3"]["drop_n"], "Y3_dmean": pres["marg"]["Y3"]["drop_mean%"], "Y3_dlr": pres["marg"]["Y3"]["drop_loss_ratio"],
                    "M3_80x": m3["nav_80x"], "M3_120x": m3["nav_120x"], "M3_wr": m3["wr%"], "M3_dew": m3["dew_avg%"], "M3_ex1dew": m3["exTop1_dew%"], "M3_med": m3["median%"],
                    "M3_mdd": m3["mdd_80%"], "M3_stC": pres["stCasc_80x"]["M3_Live2Y"], "M3_st1": pres["stTop1_marg_80x"]["M3"],
                    "M3_dn": pres["marg"]["M3"]["drop_n"], "M3_an": pres["marg"]["M3"]["add_n"], "M3_casc": pres["casc_n"]["M3"],
                    "M3_dmean": pres["marg"]["M3"]["drop_mean%"], "M3_dlr": pres["marg"]["M3"]["drop_loss_ratio"],
                    "P3_26_80x": p3["nav_80x"], "P3_26_wr": p3["wr%"], "P3_26_ex1dew": p3["exTop1_dew%"], "P3_26_med": p3["median%"], "P3_26_stC": pres["stCasc_80x"]["P3_2026_OOS"],
                    "P4_26H2_80x": p4["nav_80x"], "P4_26H2_wr": p4["wr%"], "P4_26H2_ex1dew": p4["exTop1_dew%"], "P4_26H2_med": p4["median%"],
                    "f_251219": pres["forensic_251219"],
                })

        records.append({"spec": sp, "single": single_res, "portfolio": port_res})
        # Print concise comparison for AMT_13T REORDER vs NO_PROMOTE
        pr = port_res.get("AMT_13T__REORDER")
        pn = port_res.get("AMT_13T__NO_PROMOTE")
        if pr and pn:
            print(
                f"[{idx:02d}/{len(specs)}] {cid:28s} | "
                f"RE: M3={pr['w8']['M3_Live2Y']['nav_80x']:8.1f}x(stC:{pr['stCasc_80x']['M3_Live2Y']:8.1f}|WR:{pr['w8']['M3_Live2Y']['wr%']:4.1f}%|1219:{pr['forensic_251219']}) | "
                f"NP: M3={pn['w8']['M3_Live2Y']['nav_80x']:8.1f}x(stC:{pn['stCasc_80x']['M3_Live2Y']:8.1f}|WR:{pn['w8']['M3_Live2Y']['wr%']:4.1f}%|ex1D:{pn['w8']['M3_Live2Y']['exTop1_dew%']:+.2f}%|dlr:{pn['marg']['M3']['drop_loss_ratio']}|1219:{pn['forensic_251219']})",
                flush=True,
            )

    (OUT_DIR / "step2_nopromote_vs_reorder.json").write_text(
        json.dumps(
            {"base_port": base_port, "single_base": single_base, "records": records},
            ensure_ascii=False, indent=2,
            default=lambda o: int(o) if hasattr(o, "item") and isinstance(o.item(), int) else (float(o) if hasattr(o, "item") else str(o)),
        ),
        encoding="utf-8",
    )
    pd.DataFrame(flat_rows).to_csv(OUT_DIR / "step2_nopromote_vs_reorder.csv", index=False)
    print(f"[STEP2 DONE in {time.time()-t0:.1f}s] rows={len(flat_rows)}", flush=True)


if __name__ == "__main__":
    main()
