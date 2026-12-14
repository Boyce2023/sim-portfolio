#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_wide_k1_decay_check.py — S4.5+F061 Arch C k=1 20 wide-band rules decay & drag check."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _wide_k1_lib as wkl  # noqa: E402
import _jw_assembler as jwa  # noqa: E402

SIM = wkl.SIM
OUT_JSON = HERE / "wide_k1_decay_check.json"
OUT_CSV = HERE / "wide_k1_rule_summary.csv"


def _apply_f061_base(base: dict[str, Any], m_map: dict[tuple[str, str], float]) -> dict[str, Any]:
    """Return shallow base copy with F061 pre-filtered on L4 raw pools before dedup."""
    b2 = dict(base)
    for k in ("d21_80", "d25_80"):
        b2[k] = wkl.apply_f061_l4(base[k], base["prev_all"], m_map)
    return b2


def _diff_keys(base_tdf: pd.DataFrame, var_tdf: pd.DataFrame) -> dict[str, Any]:
    bk = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)): (str(r.name), float(r.net_ret))
          for r in base_tdf.itertuples(index=False)} if not base_tdf.empty else {}
    vk = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)): (str(r.name), float(r.net_ret), bool(getattr(r, "is_wide", False)), str(getattr(r, "wide_tags", "")))
          for r in var_tdf.itertuples(index=False)} if not var_tdf.empty else {}
    dr = sorted(set(bk) - set(vk))
    ad = sorted(set(vk) - set(bk))
    return {
        "drop_n": len(dr), "add_n": len(ad),
        "drops": [{"buy_date": k[0], "sid": k[1], "code6": k[2], "name": bk[k][0], "ret80%": round(bk[k][1] * 100, 2)} for k in dr],
        "adds": [{"buy_date": k[0], "sid": k[1], "code6": k[2], "name": vk[k][0], "ret80%": round(vk[k][1] * 100, 2), "is_wide": vk[k][2], "wide_tags": vk[k][3]} for k in ad],
    }


def _extract_picked_wide(sim: dict[str, Any]) -> pd.DataFrame:
    t5 = sim["t5"]
    if t5.empty or "is_wide" not in t5.columns:
        return pd.DataFrame()
    return t5[t5["is_wide"].fillna(False)].copy().reset_index(drop=True)


def _hs300_period_mult(sim: dict[str, Any]) -> dict[str, float]:
    cal5 = np.array(sim["cal5"], dtype=str)
    c5 = sim["c5"]
    out: dict[str, float] = {}
    for wname, lo, hi in wkl.WINDOWS:
        m = (cal5 >= lo) & (cal5 <= hi)
        out[wname] = round(float(np.prod(1.0 + c5[m])), 4) if m.any() else 1.0
    return out


def _eval_rule_slice(df: pd.DataFrame, rule_id: str, hs300_map: dict[str, float], hs_mult: dict[str, float]) -> dict[str, Any]:
    if df.empty:
        sub = df
    else:
        tags = df["wide_tags"].fillna("").astype(str).str.split("|")
        sub = df[tags.apply(lambda xs: rule_id in xs)].copy()
    res: dict[str, Any] = {}
    for wname, lo, hi in wkl.WINDOWS:
        st = wkl.summarize_trades(sub, hs300_map, lo, hi)
        st["period_hs300_x"] = hs_mult[wname]
        st["excess_vs_hs300_x"] = round(st["nav80x"] / hs_mult[wname], 4) if st["n"] else None
        res[wname] = st
    return res


def main() -> None:
    t0 = time.time()
    rules = json.loads((SIM / "data/s45_wide_band_rules.json").read_text(encoding="utf-8"))
    main_flags = {x["id"] for x in rules["list1_direct_main_upgrades"]}
    wide_items = rules["list2_wide_fallback_pool_k1"]
    wide_ids = [x["id"] for x in wide_items]
    wide_set = set(wide_ids)

    raw_base = jwa.load_joint_base()
    m_map = wkl.load_margin_map()
    base = _apply_f061_base(raw_base, m_map)
    hs300_map = base["raw_pit"]["hs300_map"]

    v2_n, v3_n = jwa.assemble_joint_dfs(base, main_flags, set(), sh_cb_mode="CB_thresh5_preW1", use_pack_fg=True)
    sim_n = wkl.run_joint_sim(base, v2_n, v3_n)
    win_n = wkl.eval_sim_windows(sim_n)
    hs_mult = _hs300_period_mult(sim_n)

    v2_w, v3_w = jwa.assemble_joint_dfs(
        base, main_flags, wide_set, sh_cb_mode="CB_thresh5_preW1", use_pack_fg=True, k_cap=1, k_col="k_wide",
    )
    sim_w = wkl.run_joint_sim(base, v2_w, v3_w)
    win_w = wkl.eval_sim_windows(sim_w)

    v2_all, v3_all = jwa.assemble_joint_dfs(
        base, main_flags, wide_set, sh_cb_mode="CB_thresh5_preW1", use_pack_fg=True, k_cap=None, k_col="k_wide",
    )
    all_wtags = set()
    for _df in (v2_all, v3_all):
        for s in _df.loc[_df["is_wide"].fillna(False), "wide_tags"].fillna("").astype(str):
            all_wtags.update(t for t in s.split("|") if t)

    def _tag_nar(vdf: pd.DataFrame) -> pd.DataFrame:
        trig = vdf[~vdf["is_untrig"].fillna(False)].copy()
        nar_dts = set(trig.loc[~trig["is_wide"].fillna(False), "buy_date"].astype(str).str[:10])
        w_df = trig[trig["is_wide"].fillna(False)].copy()
        w_df["has_nar_same_day"] = w_df["buy_date"].astype(str).str[:10].isin(nar_dts)
        return w_df

    wall = pd.concat([_tag_nar(v2_w), _tag_nar(v3_w)], ignore_index=True)
    wpool = wall[~wall["has_nar_same_day"]].copy().reset_index(drop=True)
    wpicked = _extract_picked_wide(sim_w)
    comb_all = {wn: wkl.summarize_trades(wall, hs300_map, lo, hi) for wn, lo, hi in wkl.WINDOWS}
    comb_pool = {wn: wkl.summarize_trades(wpool, hs300_map, lo, hi) for wn, lo, hi in wkl.WINDOWS}
    comb_pick = {wn: wkl.summarize_trades(wpicked, hs300_map, lo, hi) for wn, lo, hi in wkl.WINDOWS}
    for wn in comb_pool:
        comb_all[wn]["period_hs300_x"] = hs_mult[wn]
        comb_pool[wn]["period_hs300_x"] = hs_mult[wn]
        comb_pick[wn]["period_hs300_x"] = hs_mult[wn]

    diffs_m2 = _diff_keys(sim_n["r2"]["tdf"], sim_w["r2"]["tdf"])
    diffs_m3 = _diff_keys(sim_n["r3"]["tdf"], sim_w["r3"]["tdf"])

    loo_map: dict[str, Any] = {}
    for wid in wide_ids:
        if wid not in all_wtags:
            loo_map[wid] = {"skipped_zero_raw_hits": True, "windows": win_w, "drop_n": 0, "add_n": 0}
            continue
        v2_l, v3_l = jwa.assemble_joint_dfs(
            base, main_flags, wide_set - {wid}, sh_cb_mode="CB_thresh5_preW1", use_pack_fg=True, k_cap=1, k_col="k_wide",
        )
        sim_l = wkl.run_joint_sim(base, v2_l, v3_l)
        win_l = wkl.eval_sim_windows(sim_l)
        dm2 = _diff_keys(sim_w["r2"]["tdf"], sim_l["r2"]["tdf"])
        dm3 = _diff_keys(sim_w["r3"]["tdf"], sim_l["r3"]["tdf"])
        loo_map[wid] = {
            "skipped_zero_raw_hits": False,
            "windows": win_l,
            "delta_vs_wide20": {
                wn: {
                    "d_nav80x": round(win_w[wn]["nav_80x"] - win_l[wn]["nav_80x"], 2),
                    "d_geoEx300_x": round(win_w[wn].get("geo_ex300_x", 0.0) - win_l[wn].get("geo_ex300_x", 0.0), 2),
                    "d_mdd_pp": round(win_w[wn].get("mdd%", 0.0) - win_l[wn].get("mdd%", 0.0), 2),
                }
                for wn in win_w
            },
            "diff_m2": dm2, "diff_m3": dm3,
        }
    per_rule = []
    for item in wide_items:
        wid = item["id"]
        all_m = _eval_rule_slice(wall, wid, hs300_map, hs_mult)
        pool_m = _eval_rule_slice(wpool, wid, hs300_map, hs_mult)
        pick_m = _eval_rule_slice(wpicked, wid, hs300_map, hs_mult)
        per_rule.append({
            "id": wid, "sid": item["sid"], "narrow": item["narrow"], "wide": item["wide"],
            "all_k1_pool": all_m, "zero_narrow_pool": pool_m, "joint_picked": pick_m, "loo": loo_map[wid],
        })

    def _df_records(df: pd.DataFrame) -> list[dict[str, Any]]:
        cols = [c for c in ("buy_date", "exit_date", "sid", "tier", "code6", "name", "score", "net_ret", "k_wide", "wide_tags", "has_nar_same_day") if c in df.columns]
        out = df[cols].copy()
        if "net_ret" in out.columns:
            out["ret80%"] = (out["net_ret"].astype(float) * 100.0).round(2)
        return out.to_dict(orient="records")

    payload = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "rules_file": "sim-portfolio/data/s45_wide_band_rules.json",
            "main_flags": sorted(main_flags),
            "wide_20_ids": wide_ids,
            "cal_h_range": [str(base["cal_h"][0]), str(base["cal_h"][-1]), len(base["cal_h"])],
            "cal_l_range": [str(base["cal_l"][0]), str(base["cal_l"][-1]), len(base["cal_l"])],
            "cache_cutoff": str(base["cal_l"][-1]),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "joint_narrow_baseline": win_n,
        "joint_wide_k1_active20": win_w,
        "joint_diffs_wide_vs_narrow": {"M2": diffs_m2, "M3": diffs_m3},
        "combined_wide_all_k1_pool": comb_all,
        "combined_wide_zero_narrow_pool": comb_pool,
        "combined_wide_joint_picked": comb_pick,
        "wide_joint_picked_trades": _df_records(wpicked),
        "wide_all_k1_trades_5y": _df_records(wall.sort_values("buy_date")),
        "per_rule": per_rule,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    csv_rows = []
    for r in per_rule:
        row: dict[str, Any] = {"id": r["id"], "sid": r["sid"], "narrow": r["narrow"], "wide": r["wide"]}
        for wn in ("P1_Old", "P2_2025", "P3_1Y", "P4_Recent", "P4_Aug", "P0_5Y"):
            am, pm, km = r["all_k1_pool"][wn], r["zero_narrow_pool"][wn], r["joint_picked"][wn]
            row.update({f"all_{wn}_n": am["n"], f"all_{wn}_wr": am["wr%"], f"all_{wn}_avg": am["avg80%"], f"all_{wn}_bl7": am["bl7%"], f"all_{wn}_nav": am["nav80x"]})
            row.update({f"pool_{wn}_n": pm["n"], f"pool_{wn}_wr": pm["wr%"], f"pool_{wn}_avg": pm["avg80%"], f"pool_{wn}_bl7": pm["bl7%"], f"pool_{wn}_nav": pm["nav80x"]})
            row.update({f"pick_{wn}_n": km["n"], f"pick_{wn}_wr": km["wr%"], f"pick_{wn}_avg": km["avg80%"], f"pick_{wn}_bl7": km["bl7%"], f"pick_{wn}_nav": km["nav80x"]})
            dv = r["loo"].get("delta_vs_wide20", {}).get(wn, {})
            row[f"loo_{wn}_dNav"] = dv.get("d_nav80x", 0.0)
        csv_rows.append(row)
    pd.DataFrame(csv_rows).to_csv(OUT_CSV, index=False)

    print(f"[DONE {payload['meta']['elapsed_s']}s] Wide k=1 Joint vs Narrow:")
    for wn in ("P1_Old", "P2_2025", "P3_1Y", "P3_26YTD", "P4_Recent", "P4_Aug", "P0_5Y"):
        mn, mw = win_n[wn], win_w[wn]
        ca, cp, ck = comb_all[wn], comb_pool[wn], comb_pick[wn]
        print(f"  {wn:9s} | Nar {mn['n']:3d} {mn['nav_80x']:10.2f}x WR={mn.get('wr%')}% | +WideK1 {mw['n']:3d} {mw['nav_80x']:10.2f}x (wideN={mw['wide_n']}, ex300={mw.get('geo_ex300_x')}) | AllK1 n={ca['n']} WR={ca['wr%']}% avg={ca['avg80%']}% bl7={ca['bl7%']}% | ZeroNar n={cp['n']} WR={cp['wr%']}% avg={cp['avg80%']}% | Pick n={ck['n']} WR={ck['wr%']}% avg={ck['avg80%']}%")


if __name__ == "__main__":
    main()
