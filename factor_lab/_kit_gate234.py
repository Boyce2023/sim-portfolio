#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_kit_gate234.py — Gate 2+3 Scorecard Injection & Plateau Judge (10cm Wave2A + 20cm Wave2B) + Gate 4 Orthogonality."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from _kit_core import W2A_DIR, W2B_DIR


def judge_ladder_gate23(
    df_strat: pd.DataFrame,
    c21: str,
    c25: str,
    c26: str,
    c5y: str,
    cmdd: str,
    cdrop: str | None = None,
    cadd: str | None = None,
) -> dict[str, Any]:
    """Automatic Gate 2 + Gate 3 verdict: 3-era non-degradation + monotonic plateau + anti-bidirectional noise."""
    base = df_strat.iloc[0]
    b21, b25, b26, b5y, bmdd = float(base[c21]), float(base[c25]), float(base[c26]), float(base[c5y]), float(base[cmdd])
    pass_rows, pos_wins, rev_wins = [], [], []
    step_oos: dict[str, list[tuple[str, float, bool]]] = {"POS": [], "REV": []}

    for rd in df_strat.iloc[1:].to_dict("records"):
        vname = str(rd.get("variant") or rd.get("scheme") or "")
        side = "REV" if vname.startswith("REV_") else ("POS" if vname.startswith("POS_") else "ALT")
        v21, v25, v26, v5y, vmdd = float(rd[c21]), float(rd[c25]), float(rd[c26]), float(rd[c5y]), float(rd[cmdd])
        n_chg = int(rd.get(cdrop, 0) or 0) + int(rd.get(cadd, 0) or 0) if (cdrop and cadd) else 99
        era3_ok = (v21 >= b21 * 0.98) and (v25 >= b25 * 0.98) and (v26 >= b26 * 0.98)
        gain_ok = (v5y >= b5y * 1.08) or ((abs(vmdd) <= abs(bmdd) - 1.5) and (v5y >= b5y * 0.98))
        active_ok = (n_chg >= 5) or (v26 > b26 * 1.02)
        ok = era3_ok and gain_ok and active_ok
        if side in step_oos:
            step_oos[side].append((vname, v26, ok))
        if ok:
            pass_rows.append(vname)
            (pos_wins if side == "POS" else rev_wins).append(vname)

    flags: list[str] = []
    if pos_wins and rev_wins:
        flags.append("双向同涨疑似单槽运气噪音(POS与REV均触发提升)")
    # Foldback check: within a side, an earlier lighter step lost >3% OOS while a heavier step gained
    for side, seq in step_oos.items():
        if any(x[2] for x in seq):
            first_pass_i = next(i for i, x in enumerate(seq) if x[2])
            if any(seq[j][1] < b26 * 0.97 for j in range(first_pass_i)):
                flags.append(f"{side}阶梯存在折返(轻档2026 OOS下跌>3%而重档反弹)")
            if sum(1 for x in seq if x[2]) < 2:
                flags.append(f"{side}高原宽度不足2档(孤点风险)")
    passed = (len(pass_rows) >= 2) and (len(flags) == 0)
    return {
        "pass": passed,
        "passing_variants": pass_rows,
        "flags": flags,
        "base": {"21_24": round(b21, 2), "2025": round(b25, 2), "2026_oos": round(b26, 2), "5Y": round(b5y, 2), "mdd": round(bmdd, 2)},
    }


def _attach_lu(df: pd.DataFrame, dt_col: str, lu: dict[tuple[str, str], dict[str, Any]], key: str, default: float = np.nan) -> np.ndarray:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    return np.array([lu.get((d, c), {}).get(key, default) for d, c in zip(bds, c6s)], dtype=float)


def run_gate23_10cm(
    lu: dict[tuple[str, str], dict[str, Any]],
    make_deltas_10cm: Callable[[str, pd.DataFrame, str, dict[tuple[str, str], dict[str, Any]]], list[tuple[str, np.ndarray]]],
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Gate 2+3 on exact Wave 2A 10cm scorecards: 1to2, 2to3, 3to4, 4to5."""
    if str(W2A_DIR) not in sys.path:
        sys.path.insert(0, str(W2A_DIR))
    import step1_lo_factor_ablation as s1
    from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL

    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(s1.REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(s1.spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030).get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080).get("1to2", [])}
    df_d18 = s1.load_daily_ashare("2018-01-01", "2026-12-03")
    rows, verdicts = [], {}

    # 1. 1to2
    d12 = pickle.load(open(W2A_DIR / "_cache/w2a_1to2_data.pkl", "rb"))
    hf, tf = d12["df_h"], d12["df_tf"]
    sc_h0, sp_h0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
    nt3_h0 = sc_h0 - hf["f_v18_t3"].to_numpy(float)
    sc_t0, sp_t0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
    nt3_t0 = sc_t0 - tf["f_v18_t3"].to_numpy(float)
    ev0 = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0, sp_h0, nt3_h0, sc_t0, sp_t0, nt3_t0)
    r12 = [s1._flatten_ev("1to2", "00_BASE", ev0)]
    dh_list = make_deltas_10cm("1to2", hf, "d2_dt", lu)
    dt_map = dict(make_deltas_10cm("1to2", tf, "dt", lu))
    for nm, dh in dh_list:
        dt_ = dt_map[nm]
        ev = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0 + dh, sp_h0, nt3_h0 + dh, sc_t0 + dt_, sp_t0, nt3_t0 + dt_)
        r12.append(s1._flatten_ev("1to2", nm, ev, ev0["_picked"]))
    rows.extend(r12)
    verdicts["1to2"] = judge_ladder_gate23(pd.DataFrame(r12), "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80", "drop_n", "add_n")

    # 2. 2to3
    d23 = pickle.load(open(W2A_DIR / "_cache/w2a_2to3_data.pkl", "rb"))
    h2, t2 = d23["df_h"], d23["df_tf"]
    s2h0, s2t0 = h2["base_sc"].to_numpy(float), t2["base_sc"].to_numpy(float)
    ev20 = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0, s2t0)
    r23 = [s1._flatten_ev("2to3", "00_BASE", ev20)]
    d2h_list = make_deltas_10cm("2to3", h2, "dt", lu)
    d2t_map = dict(make_deltas_10cm("2to3", t2, "dt", lu))
    for nm, dh in d2h_list:
        ev = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0 + dh, s2t0 + d2t_map[nm])
        r23.append(s1._flatten_ev("2to3", nm, ev, ev20["_picked"]))
    rows.extend(r23)
    verdicts["2to3"] = judge_ladder_gate23(pd.DataFrame(r23), "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80", "drop_n", "add_n")

    # 3. 3to4 & 4. 4to5
    for sname, fn, eval_fn in [("3to4", "w2a_3to4_data.pkl", s1.eval_3to4_variant), ("4to5", "w2a_4to5_data.pkl", s1.eval_4to5_variant)]:
        ds = pickle.load(open(W2A_DIR / "_cache" / fn, "rb"))
        dfs = ds["df_all"]
        sc0 = dfs["base_sc"].to_numpy(float)
        evb = eval_fn(ds, s42, sc0)
        rs = [s1._flatten_ev(sname, "00_BASE", evb)]
        for nm, dlt in make_deltas_10cm(sname, dfs, "dt", lu):
            ev = eval_fn(ds, s42, sc0 + dlt)
            rs.append(s1._flatten_ev(sname, nm, ev, evb["_picked"]))
        rows.extend(rs)
        verdicts[sname] = judge_ladder_gate23(pd.DataFrame(rs), "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80", "drop_n", "add_n")

    res = pd.DataFrame(rows)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        res.to_csv(out_dir / "gate23_10cm.csv", index=False)
    return res, verdicts


def run_gate23_20cm(
    lu: dict[tuple[str, str], dict[str, Any]],
    make_deltas_20cm: Callable[[str, pd.DataFrame, dict[tuple[str, str], dict[str, Any]]], list[tuple[str, np.ndarray]]],
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Gate 2+3 on exact Wave 2B 20cm scorecards: L4, L2 (with exact Live C2), L1."""
    if str(W2B_DIR) not in sys.path:
        sys.path.insert(0, str(W2B_DIR))
    import step2_wave1_4clues_audit as s2

    pack = pickle.load(open(W2B_DIR / "_cache_w2b.pkl", "rb"))
    rows, verdicts = [], {}
    legs = []
    l4 = pack["l4"].copy().reset_index(drop=True)
    legs.append(("L4", l4, l4["old_score_uni"].to_numpy(float), (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)))
    l2 = pack["l2"].copy().reset_index(drop=True)
    f_same, hn, br = l2["fund_same_chg"].fillna(0.0).to_numpy(float), l2["hn_chg_pct"].fillna(0.0).to_numpy(float), l2["brok_orgs90"].fillna(0.0).to_numpy(float)
    sc2_0 = l2["old_score_uni"].to_numpy(float)
    sc2 = np.where((hn >= 10.0) | (br >= 2.0), np.where(sc2_0 >= 70.0, np.maximum(70.01, sc2_0 - 5.0), sc2_0 - 5.0), sc2_0)
    legs.append(("L2_C2", l2, sc2, f_same < 8.0))
    l1 = pack["l1"].copy().reset_index(drop=True)
    km1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)
    legs.append(("L1", l1, l1["old_score_uni"].to_numpy(float), km1))

    for leg_nm, df_l, sc0, km in legs:
        rl = [s2._eval_5y_leg(leg_nm, "00_BASE", df_l, sc0, km, pack)]
        for nm, dlt in make_deltas_20cm(leg_nm, df_l, lu):
            rl.append(s2._eval_5y_leg(leg_nm, nm, df_l, sc0 + dlt, km, pack))
        rows.extend(rl)
        verdicts[leg_nm] = judge_ladder_gate23(pd.DataFrame(rl), "Y21_24_nav80x", "Y2025_nav80x", "OOS_2026_nav80x", "FULL_5Y_nav80x", "FULL_5Y_mdd80%")

    res = pd.DataFrame(rows)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        res.to_csv(out_dir / "gate23_20cm.csv", index=False)
    return res, verdicts


def run_gate4_orthogonality(
    lu: dict[tuple[str, str], dict[str, Any]],
    factor_key: str,
    event_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Gate 4: Pearson correlation & Jaccard overlap against all existing atomic factors in W2A scorecards."""
    rows = []
    for sname, fn, df_key, dt_col in [
        ("1to2", "w2a_1to2_data.pkl", "df_h", "d2_dt"),
        ("2to3", "w2a_2to3_data.pkl", "df_h", "dt"),
        ("3to4", "w2a_3to4_data.pkl", "df_all", "dt"),
        ("4to5", "w2a_4to5_data.pkl", "df_all", "dt"),
    ]:
        d = pickle.load(open(W2A_DIR / "_cache" / fn, "rb"))
        df = d[df_key]
        fv = _attach_lu(df, dt_col, lu, factor_key)
        f_bin = event_fn(fv) if event_fn is not None else (np.isfinite(fv) & (fv != 0))
        for col in d.get("atom_cols", []):
            av = df[col].fillna(0.0).to_numpy(float)
            m = np.isfinite(fv) & np.isfinite(av)
            if m.sum() < 20 or np.std(fv[m]) < 1e-12 or np.std(av[m]) < 1e-12:
                continue
            corr = float(np.corrcoef(fv[m], av[m])[0, 1])
            a_bin = (av[m] != 0)
            fb = f_bin[m].astype(bool)
            inter = int((fb & a_bin).sum())
            union = int((fb | a_bin).sum())
            jacc = inter / union if union > 0 else 0.0
            rows.append({
                "strategy": sname, "atom_col": col, "corr": round(corr, 4),
                "abs_corr": round(abs(corr), 4), "jaccard": round(jacc, 4),
                "flag_dup": bool(abs(corr) >= 0.60 or jacc >= 0.70),
            })
    res = pd.DataFrame(rows).sort_values("abs_corr", ascending=False) if rows else pd.DataFrame()
    if out_dir is not None and not res.empty:
        out_dir.mkdir(parents=True, exist_ok=True)
        res.to_csv(out_dir / "gate4_ortho.csv", index=False)
    dups = res[res["flag_dup"]].to_dict("records") if not res.empty else []
    max_c = float(res["abs_corr"].max()) if not res.empty else 0.0
    return res, {"gate": "Gate4_Orthogonality", "pass": len(dups) == 0, "max_abs_corr": round(max_c, 4), "dups": dups[:10]}
