#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_q38_joint_ablation.py — Q3.8 W1+W2A+W2B+W2C Joint Merge, LOFO Ablation, Chain-Luck Strip & 21-24 Check."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w3c_lib as w3c  # noqa: E402
import _w3c_q38_builder as q38b  # noqa: E402
import _ice_lib as il  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402


ALPHA_FULL_CFG: dict[str, bool] = {
    "u1_abn": True, "u2_vetol4": True,
    "u3a_34": True, "u3b_45": True,
    "u4_b1_250": True, "u4_b2_c1k": True,
    "u4_prio421": True, "u4_sw2": True, "u4_w2dt": True, "u4_688": True,
    "u4_firstord": False,
    "u5_abn12": True, "u6_5ban_lt22": True,
}
P421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}


def _run_cfg(assets: dict[str, Any], comp: dict[str, Any], scope: str, cfg: dict[str, bool], lo: str, hi: str) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame, Any]:
    d30, pmap = q38b.apply_cfg_to_dfs(comp, cfg, scope, "030")
    d80, _ = q38b.apply_cfg_to_dfs(comp, cfg, scope, "080")
    sub_p = P421 if cfg.get("u4_prio421", False) else None
    rk = s2b.make_custom_rank_key(pmap, "s4_default", sub_p)
    r30, r80 = s2b.run_9strat_slot_sim(assets, d30, d80, rk, lo_dt=lo, hi_dt=hi)
    return r30, r80, d30, d80, rk


def _strip_upgrade_luck(
    assets: dict[str, Any], d30_a: pd.DataFrame, d80_a: pd.DataFrame, rk_a: Any,
    tdf_alpha: pd.DataFrame, tdf_ref: pd.DataFrame, lo: str, hi: str,
) -> dict[str, Any]:
    """Compare ALPHA vs ALPHA_minus_Uk: separate same-day/direct ADDs vs pure-bridge cascade ADDs and re-simulate stripped."""
    ak = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in tdf_alpha.itertuples(index=False)}
    bk = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in tdf_ref.itertuples(index=False)}
    # Note: dr = in ref (minus_Uk) but dropped by Uk; ad = added in ALPHA due to Uk
    dr = sorted(set(bk) - set(ak))
    ad = sorted(set(ak) - set(bk))
    dr_dts = {k[0] for k in dr}
    same_dt_adds = [k for k in ad if k[0] in dr_dts]
    # Note: for U5 (s_abn12), direct s_abn12 fills on empty days ARE direct signal unlocks, not slot cascades!
    bridge_adds = [k for k in ad if (k[0] not in dr_dts) and (k[1] != "s_abn12")]

    out: dict[str, Any] = {
        "alpha_drops_n": len(dr), "alpha_adds_n": len(ad),
        "same_dt_adds_n": len(same_dt_adds), "bridge_adds_n": len(bridge_adds),
        "bridge_desc": ";".join(f"{k[0]}_{k[1]}_{ak[k][0]}({ak[k][1]:+.1f}%)" for k in sorted(bridge_adds, key=lambda x: ak[x][1], reverse=True)[:4]),
        "alpha_stripTop1_2Y": np.nan, "alpha_stripBridge_2Y": np.nan,
    }
    pos_adds = [k for k in sorted(ad, key=lambda x: ak[x][1], reverse=True) if ak[k][1] > 0]
    for tag, blk_list in [("alpha_stripTop1_2Y", pos_adds[:1]), ("alpha_stripBridge_2Y", bridge_adds)]:
        if not blk_list:
            out[tag] = round(float(np.prod(1.0 + tdf_alpha["net_ret"].to_numpy(float))), 2)
            continue
        bset = {(k[0], k[1], k[2]) for k in blk_list}
        m3 = pd.Series(list(zip(d30_a["buy_date"].astype(str), d30_a["sid"].astype(str), d30_a["code6"].astype(str)))).isin(bset).to_numpy(bool)
        m8 = pd.Series(list(zip(d80_a["buy_date"].astype(str), d80_a["sid"].astype(str), d80_a["code6"].astype(str)))).isin(bset).to_numpy(bool)
        _, rs80 = s2b.run_9strat_slot_sim(assets, d30_a[~m3], d80_a[~m8], rk_a, lo_dt=lo, hi_dt=hi)
        out[tag] = w1c.calc_nav_metrics(rs80["dr"], rs80["c300"], rs80["tdf"], rs80["cal"], lo, hi)["nav_x"]
    return out, dr, ad, bk, ak


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    comp = q38b.load_all_components(assets, dm)
    print(f"[Q3.8] Loaded components in {time.time()-t0:.1f}s", flush=True)

    # Define baseline & LOFO specs
    def _cfg(**kw: bool) -> dict[str, bool]:
        return {**ALPHA_FULL_CFG, **kw}

    anchor_specs: list[tuple[str, dict[str, bool]]] = [
        ("00_PKL_BASE_S43", {k: False for k in ALPHA_FULL_CFG}),
        ("01_TRUE_LIVE_B1Only", {**{k: False for k in ALPHA_FULL_CFG}, "u4_b1_250": True}),
        ("02_TRUE_LIVE_SyncFull", {**{k: False for k in ALPHA_FULL_CFG}, "u4_b1_250": True, "u4_b2_c1k": True}),
        ("03_W1_BASE(U1+U2)", {**{k: False for k in ALPHA_FULL_CFG}, "u1_abn": True, "u2_vetol4": True}),
        ("04_ALPHA_B1ONLY(NoB2C1K)", _cfg(u4_b2_c1k=False)),
        ("05_ALPHA_FULL(+FirstOrd4)", _cfg(u4_firstord=True)),
        ("10_CANDIDATE_S44_ALPHA", _cfg()),
    ]
    lofo_specs: list[tuple[str, dict[str, bool]]] = [
        ("LOFO_m_U1_AbnA1to4", _cfg(u1_abn=False)),
        ("LOFO_m_U2_VetoL4Ice3", _cfg(u2_vetol4=False)),
        ("LOFO_m_U3_W2A_All", _cfg(u3a_34=False, u3b_45=False)),
        ("LOFO_m_U3a_3to4_DropT17", _cfg(u3a_34=False)),
        ("LOFO_m_U3b_4to5_HalfQ", _cfg(u3b_45=False)),
        ("LOFO_m_U4_ALL_20cm", _cfg(u4_b1_250=False, u4_b2_c1k=False, u4_prio421=False, u4_sw2=False, u4_w2dt=False, u4_688=False)),
        ("LOFO_m_U4_Align_B1_250", _cfg(u4_b1_250=False)),
        ("LOFO_m_U4_Align_B2_C1K", _cfg(u4_b2_c1k=False)),
        ("LOFO_m_U4_PureNew_4items", _cfg(u4_prio421=False, u4_sw2=False, u4_w2dt=False, u4_688=False)),
        ("LOFO_m_U4_New_Prio421", _cfg(u4_prio421=False)),
        ("LOFO_m_U4_New_sw2ge4", _cfg(u4_sw2=False)),
        ("LOFO_m_U4_New_L1_W2DT", _cfg(u4_w2dt=False)),
        ("LOFO_m_U4_New_L1_688", _cfg(u4_688=False)),
        ("LOFO_m_U5_Abn12_P14", _cfg(u5_abn12=False)),
    ]

    res_rows, diff_rows = [], []
    # 1) Main 2025-2026 Two Tracks: 9-Strat+Abn12 and +Tier0_SZ
    for scope in ("S44_9Strat", "S44_WithTier0_SZ", "S44_WithTier0_FY26"):
        specs = anchor_specs + lofo_specs + ([("LOFO_m_U6_5ban_Lt22T", _cfg(u6_5ban_lt22=False))] if "Tier0" in scope else [])
        if scope == "S44_WithTier0_FY26":
            specs = [
                ("00_PKL_BASE_S43", anchor_specs[0][1]), ("01_TRUE_LIVE_B1Only", anchor_specs[1][1]),
                ("03_W1_BASE(U1+U2)", anchor_specs[3][1]), ("04_ALPHA_B1ONLY(NoB2C1K)", anchor_specs[4][1]),
                ("10_CANDIDATE_S44_ALPHA", _cfg()),
                ("LOFO_m_U1_AbnA1to4", _cfg(u1_abn=False)), ("LOFO_m_U2_VetoL4Ice3", _cfg(u2_vetol4=False)),
                ("LOFO_m_U3_W2A_All", _cfg(u3a_34=False, u3b_45=False)), ("LOFO_m_U4_ALL_20cm", lofo_specs[5][1]),
                ("LOFO_m_U5_Abn12_P14", _cfg(u5_abn12=False)), ("LOFO_m_U6_5ban_Lt22T", _cfg(u6_5ban_lt22=False)),
            ]
        alpha_pack = None
        for tag, cfg in specs:
            r30, r80, d30, d80, rk = _run_cfg(assets, comp, scope, cfg, "2025-01-02", "2026-12-03")
            extra: dict[str, Any] = {}
            if tag == "10_CANDIDATE_S44_ALPHA":
                alpha_pack = (r80["tdf"], d30, d80, rk)
            elif alpha_pack is not None and tag.startswith("LOFO_"):
                t_a, da30, da80, rka = alpha_pack
                lk, dr, ad, bk, ak = _strip_upgrade_luck(assets, da30, da80, rka, t_a, r80["tdf"], "2025-01-02", "2026-12-03")
                extra.update(lk)
                for k in dr:
                    diff_rows.append({"scope": scope, "scheme": tag, "rel": "ALPHA_DROPS_vs_LOFO", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": bk[k][0], "ret80%": bk[k][1]})
                for k in ad:
                    diff_rows.append({"scope": scope, "scheme": tag, "rel": "ALPHA_ADDS_vs_LOFO", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ak[k][0], "ret80%": ak[k][1]})
            res_rows.append(w3c.eval_d15_s43(r30, r80, scope, tag, extra))

    # 2) Historical 2021-2024 Verification (Legacy 6+Abn12 AND Full 9-Strat+Abn12)
    cal_2124 = [d for d in assets["ra_full"]["cal_5y"] if "2021-11-16" <= d <= "2024-12-31"]
    assets_2124 = {**assets, "cal_full": cal_2124}
    hist_rows = []
    for scope in ("IS21_24_LEGACY6", "IS21_24_FULL9"):
        h_specs = anchor_specs + [s for s in lofo_specs if (scope == "IS21_24_FULL9" or "U4_" not in s[0] and "U2_" not in s[0])]
        a_tdf = None
        for tag, cfg in h_specs:
            r30, r80, _, _, _ = _run_cfg(assets_2124, comp, scope, cfg, "2021-11-16", "2024-12-31")
            m80 = w1c.calc_nav_metrics(r80["dr"], r80["c300"], r80["tdf"], r80["cal"], "2021-11-16", "2024-12-31")
            m30 = w1c.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], "2021-11-16", "2024-12-31")
            if tag == "10_CANDIDATE_S44_ALPHA":
                a_tdf = r80["tdf"]
            dr_n, ad_n = 0, 0
            if a_tdf is not None and tag.startswith("LOFO_"):
                ak = {(r.buy_date, r.sid, r.code6) for r in a_tdf.itertuples(index=False)}
                bk = {(r.buy_date, r.sid, r.code6) for r in r80["tdf"].itertuples(index=False)}
                dr_n, ad_n = len(bk - ak), len(ak - bk)
            hist_rows.append({
                "scope": scope, "scheme": tag, "n": m80["n"], "nav80x": m80["nav_x"], "nav30x": m30["nav_x"],
                "c300x": m80["c300_x"], "ex300x": m80["ex300_x"], "ex3_80x": m80["ex3_x"],
                "mdd80%": m80["mdd%"], "cal80": m80["calmar"], "wr80%": m80["wr%"],
                "alpha_drops": dr_n, "alpha_adds": ad_n,
            })

    # 3) Also test B1Only ALPHA LOFO for U4_Align_B2_C1K cleanly & strip check on s_3to4__ZTRide93 (Q3.7)
    pd.DataFrame(res_rows).to_csv(w3c.OUT_DIR / "q38_s44_joint_and_lofo.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(w3c.OUT_DIR / "q38_lofo_trade_diffs.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(w3c.OUT_DIR / "q38_2021_2024_verification.csv", index=False)
    print(f"[Q3.8 DONE in {time.time()-t0:.1f}s] s44_rows={len(res_rows)}, hist_rows={len(hist_rows)}", flush=True)


if __name__ == "__main__":
    main()
