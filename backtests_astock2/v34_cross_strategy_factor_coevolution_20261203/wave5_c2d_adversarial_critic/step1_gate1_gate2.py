#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_gate1_gate2.py — Independent Audit of Death Gate 1 (W5_T2_HARV_ONLY) & Death Gate 2 (Pure De-Mining)."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

CRITIC_DIR = Path(__file__).resolve().parent
if str(CRITIC_DIR) not in sys.path:
    sys.path.insert(0, str(CRITIC_DIR))

import _critic_common as cc  # noqa: E402
import w5_sim_engine as sim_e  # noqa: E402
import w5_r8_r9_synthesis_and_lock as r89  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402


def calc_hold_to_expiry_ret(hub: dict[str, Any], ent_t: int, m: int, hb: int, px_in: float, rt_bps: float = 30.0) -> tuple[float, int, str]:
    c_buy, c_sell = w3e.calc_fee_rates(rt_bps, fee_mode="fusion")
    T = hub["T"]
    ex_t = min(ent_t + hb, T - 1)
    while ex_t < T - 1 and not (hub["ht"][ex_t, m] and hub["sellable_open_v3"][ex_t, m] and np.isfinite(hub["ao"][ex_t, m]) and hub["ao"][ex_t, m] > 0):
        ex_t += 1
    if ex_t >= T - 1 and not (hub["ht"][ex_t, m] and hub["sellable_open_v3"][ex_t, m] and np.isfinite(hub["ao"][ex_t, m]) and hub["ao"][ex_t, m] > 0):
        px_ex = float(hub["ac_ff"][ex_t, m])
    else:
        px_ex = float(hub["ao"][ex_t, m])
    ret = (px_ex * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0
    return ret, ex_t, str(hub["dates"][ex_t])


def paired_isolation_full(base_trades: pd.DataFrame, hub: dict[str, Any], slim_ctx: dict[str, Any], pk_thr: float = 0.15, dd_thr: float = 0.06, age_min: int = 4) -> dict[str, Any]:
    """Strict locked-entry paired exit isolation across IS, VAL, VAL_EX924, VAULT, and FULL (zero slot domino)."""
    c_buy, c_sell = w3e.calc_fee_rates(30.0, fee_mode="fusion")
    T = hub["T"]
    rows = []
    for r in base_trades.itertuples(index=False):
        ed = str(r.entry_date)
        ent_t = int(r.ent_t)
        m = int(hub["t2m"][str(r.ticker)])
        fam = str(r.strat)
        hb = cc.HOLDS0[fam]
        px_in = float(r.entry_adj_px)
        # Counterfactual fixed hold exit
        br, ex_t_b, ex_d_b = calc_hold_to_expiry_ret(hub, ent_t, m, hb, px_in)
        # Parameterized W5_T2_HARV_ONLY exit
        last_ac = px_in
        pk_close = 0.0
        ex_t_n = ex_t_b
        trig_d = None
        for td in range(ent_t, min(ent_t + hb + 10, T - 1)):
            ht_t = bool(hub["ht"][td, m])
            cur_ac = float(hub["ac_ff"][td, m]) if (ht_t and np.isfinite(hub["ac_ff"][td, m]) and hub["ac_ff"][td, m] > 0) else last_ac
            last_ac = cur_ac
            cr = cur_ac / px_in - 1.0
            pk_close = max(pk_close, cr)
            is_zt = bool(hub["is_zt"][td, m])
            age = td - ent_t + 1
            ac5 = hub["ac_ff"][max(0, td - 4) : td + 1, m]
            ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
            below_ma5 = cur_ac < ma5 * 0.998
            st = cc.query_daily_t2_state(slim_ctx, str(hub["dates"][td]), str(hub["codes"][m])[:6])
            if (not is_zt) and st is not None and age >= age_min and pk_close >= pk_thr and cr < pk_close - dd_thr and below_ma5 and (st["brk"] > 0.5 or st["deg_q1_q34"] > 0.5):
                tx = td + 1
                while tx < T - 1 and not (hub["ht"][tx, m] and hub["sellable_open_v3"][tx, m] and np.isfinite(hub["ao"][tx, m]) and hub["ao"][tx, m] > 0):
                    tx += 1
                ex_t_n = tx
                trig_d = str(hub["dates"][td])
                break
            if age >= hb:
                break
        if ex_t_n == ex_t_b:
            nr = br
        else:
            px_ex = float(hub["ao"][ex_t_n, m]) if np.isfinite(hub["ao"][ex_t_n, m]) and hub["ao"][ex_t_n, m] > 0 else float(hub["ac_ff"][ex_t_n, m])
            nr = (px_ex * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0
        if str(r.exit_reason) == "HOLDING_OPEN_EOD":
            br = float(r.ret)
            nr = float(r.ret)
            trig_d = None
        rows.append({
            "entry_date": ed, "strat": fam, "code": str(r.code), "name": str(r.name),
            "base_ret": br, "new_ret": nr, "changed": (trig_d is not None and ex_t_n != ex_t_b),
            "trig_date": trig_d, "diff_pp": round((nr - br) * 100.0, 2),
        })
    df = pd.DataFrame(rows)

    def _ratio(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n": 0, "trig": 0, "base_mult": 1.0, "new_mult": 1.0, "ratio": 1.0}
        bm = float(np.prod(1.0 + sub["base_ret"].to_numpy()))
        nm = float(np.prod(1.0 + sub["new_ret"].to_numpy()))
        return {"n": int(len(sub)), "trig": int(sub["changed"].sum()), "base_mult": round(bm, 4), "new_mult": round(nm, 4), "ratio": round(nm / max(bm, 1e-9), 4)}

    is_s = df[df["entry_date"] <= cc.IS_HI]
    val_raw_s = df[(df["entry_date"] >= cc.VAL_LO) & (df["entry_date"] <= cc.VAL_HI)]
    val_ex_s = val_raw_s[~((val_raw_s["entry_date"] >= "2024-09-24") & (val_raw_s["entry_date"] <= "2024-10-10"))]
    vlt_s = df[df["entry_date"] >= cc.VLT_LO]
    return {
        "IS": _ratio(is_s), "VAL_RAW": _ratio(val_raw_s), "VAL_EX924": _ratio(val_ex_s),
        "VAULT": _ratio(vlt_s), "FULL": _ratio(df),
        "changed_trades": df[df["changed"]].to_dict("records"),
    }


def _dd_attribution(res: dict[str, Any]) -> dict[str, Any]:
    dates = res["dates"]
    nav = np.cumprod(1.0 + res["daily_ret"])
    pk = np.maximum.accumulate(np.insert(nav, 0, 1.0))[:-1]
    dd = nav / np.maximum(pk, 1e-12) - 1.0
    t_idx = int(np.argmin(dd))
    p_idx = int(np.argmax(nav[: t_idx + 1])) if t_idx > 0 else 0
    p_d, t_d = str(dates[p_idx]), str(dates[t_idx])
    tr = res["trades"]
    ov = tr[(tr["exit_date"] >= p_d) & (tr["entry_date"] <= t_d)] if not tr.empty else pd.DataFrame()
    return {
        "mult": round(float(nav[-1]), 4),
        "mdd_pct": round(float(dd[t_idx]) * 100.0, 2),
        "peak_date": p_d, "trough_date": t_d,
        "peak_nav": round(float(nav[p_idx]), 4), "trough_nav": round(float(nav[t_idx]), 4),
        "trades_in_dd": [
            {"strat": str(r.strat), "code": str(r.code), "name": str(r.name), "entry": str(r.entry_date), "exit": str(r.exit_date), "ret_pct": float(r.ret_pct), "exit_reason": str(r.exit_reason)}
            for r in ov.itertuples(index=False)
        ],
        "all_trades": [
            {"strat": str(r.strat), "code": str(r.code), "name": str(r.name), "entry": str(r.entry_date), "exit": str(r.exit_date), "ret_pct": float(r.ret_pct), "exit_reason": str(r.exit_reason)}
            for r in tr.itertuples(index=False)
        ],
    }


def diff_trade_lists(tr_a: pd.DataFrame, tr_b: pd.DataFrame, name_a: str, name_b: str) -> list[dict[str, Any]]:
    """Find every divergence between two full 6Y trade tables aligned by index/keys."""
    diffs = []
    n_max = max(len(tr_a), len(tr_b))
    i, j = 0, 0
    # Simple exact set + sequence align by (entry_date, ticker, strat)
    keys_a = [(str(r.entry_date), str(r.code), str(r.strat), str(r.exit_date), float(r.ret_pct), str(r.exit_reason)) for r in tr_a.itertuples(index=False)]
    keys_b = [(str(r.entry_date), str(r.code), str(r.strat), str(r.exit_date), float(r.ret_pct), str(r.exit_reason)) for r in tr_b.itertuples(index=False)]
    set_a = {(k[0], k[1], k[2]): k for k in keys_a}
    set_b = {(k[0], k[1], k[2]): k for k in keys_b}
    all_ent = sorted(set(set_a.keys()) | set(set_b.keys()))
    for ek in all_ent:
        ka = set_a.get(ek)
        kb = set_b.get(ek)
        if ka != kb:
            diffs.append({"entry_key": f"{ek[0]}|{ek[1]}|{ek[2]}", name_a: ka, name_b: kb})
    return diffs


def decompose_demine_intercepts(dfs: dict[str, pd.DataFrame], hub: dict[str, Any], tags: dict[tuple[int, int], bool], sc_p1: dict[str, np.ndarray], sc_c2: dict[str, np.ndarray]) -> dict[str, Any]:
    """Check pure de-mining delta <= 0 strictly and inspect every S3 / S4 row dropped below threshold."""
    specs = r89.get_wave5_term_specs()
    out: dict[str, Any] = {}
    for fam, spec_name, thr in [("S3", "S3_DM_PureSafe4", 118.0), ("S4", "S4_DM_Poison", 118.0)]:
        df = dfs[fam]
        delta = sc_c2[fam] - sc_p1[fam]
        finite_m = np.isfinite(delta)
        max_delta = float(np.max(delta[finite_m])) if finite_m.any() else 0.0
        min_delta = float(np.min(delta[finite_m])) if finite_m.any() else 0.0
        assert max_delta <= 1e-12, f"{fam} delta > 0 violation: {max_delta}"

        m_orig = np.isfinite(sc_p1[fam]) & (sc_p1[fam] >= thr)
        if fam == "S4" and "orig_pass_gate" in df.columns:
            m_orig &= df["orig_pass_gate"].to_numpy(bool)
        m_new = np.isfinite(sc_c2[fam]) & (sc_c2[fam] >= thr)
        if fam == "S4" and "orig_pass_gate" in df.columns:
            m_new &= df["orig_pass_gate"].to_numpy(bool)

        dropped = m_orig & (~m_new)
        lifted = (~m_orig) & m_new
        assert int(lifted.sum()) == 0, f"{fam} lifted junk above threshold!"

        # Check term breakdown on dropped rows
        terms = specs[spec_name]["terms"]
        dropped_rows = []
        for idx in np.flatnonzero(dropped):
            r = df.iloc[idx]
            t_brk = {}
            for t in terms:
                v = float(t["w"]) * float(harn.eval_term(df.iloc[[idx]], t)[0])
                t_brk[t["col"]] = round(min(0.0, v), 3)
            ds = str(r["date"])[:10]
            ts = hub["d2i"].get(ds, -1)
            m = hub["t2m"].get(str(r["ticker"]), -1)
            tagged = bool(tags.get((ts, m), False)) if (ts >= 0 and m >= 0) else False
            ret_h = None
            if ts >= 0 and m >= 0 and ts + 1 < hub["T"] and bool(r["buyable_next"]):
                px_in = float(hub["ao"][ts + 1, m])
                if np.isfinite(px_in) and px_in > 0:
                    rh, _, _ = calc_hold_to_expiry_ret(hub, ts + 1, m, cc.HOLDS0[fam], px_in)
                    ret_h = round(rh * 100.0, 2)
            dropped_rows.append({
                "date": ds, "ticker": str(r["ticker"]), "name": str(r["name"]),
                "buyable_next": bool(r["buyable_next"]), "tagged": tagged,
                "sc_before": round(float(sc_p1[fam][idx]), 3),
                "sc_after": round(float(sc_c2[fam][idx]), 3),
                "delta": round(float(delta[idx]), 3),
                "cf_hold_ret_pct": ret_h,
                "terms": t_brk,
            })
        out[fam] = {
            "max_delta": max_delta, "min_delta": round(min_delta, 4),
            "orig_ge_thr": int(m_orig.sum()), "new_ge_thr": int(m_new.sum()),
            "n_dropped": int(dropped.sum()), "n_lifted": int(lifted.sum()),
            "n_dropped_buyable_untagged": sum(1 for x in dropped_rows if x["buyable_next"] and not x["tagged"]),
            "dropped_buyable_sample": [x for x in dropped_rows if x["buyable_next"] and not x["tagged"]][:40],
        }
    return out


def main() -> None:
    t0 = time.time()
    hub, siphon, dfs, tags, slim_ctx = cc.load_critic_env("full")

    # 1. Static fwd_* & yfinance grep across Wave 5 scripts
    fwd_cols = ["fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d", "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d"]
    static_hits = {"fwd_hits": {}, "yfinance_hits": []}
    for py_p in sorted(cc.W5_DIR.glob("*.py")):
        txt = py_p.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"(^|\n)\s*(import\s+yfinance|from\s+yfinance\b)", txt):
            static_hits["yfinance_hits"].append(py_p.name)
        hits = [f"L{idx}: {ln.strip()}" for idx, ln in enumerate(txt.splitlines(), 1) if any(fc in ln for fc in fwd_cols)]
        if hits:
            static_hits["fwd_hits"][py_p.name] = hits

    # 2. Compute scores and verify exact Wave 5 parity
    sc_p1 = cc.compute_scores(dfs, use_s3_ps4=False, use_s4_dm=False)
    sc_c1 = cc.compute_scores(dfs, use_s3_ps4=True, use_s4_dm=False)
    sc_c2 = cc.compute_scores(dfs, use_s3_ps4=True, use_s4_dm=True)

    q_p1 = cc.build_queues(dfs, hub, sc_p1)
    q_c1 = cc.build_queues(dfs, hub, sc_c1)
    q_c2 = cc.build_queues(dfs, hub, sc_c2)

    r_p1 = cc.run_param_harv_sim(hub, siphon, q_p1, tags, slim_ctx, use_harv=False)
    r_c1 = cc.run_param_harv_sim(hub, siphon, q_c1, tags, slim_ctx, use_harv=False)
    r_c2 = cc.run_param_harv_sim(hub, siphon, q_c2, tags, slim_ctx, use_harv=False)
    r_p1_h = cc.run_param_harv_sim(hub, siphon, q_p1, tags, slim_ctx, use_harv=True, log_triggers=True)
    r_c2d = cc.run_param_harv_sim(hub, siphon, q_c2, tags, slim_ctx, use_harv=True, log_triggers=True)
    r_c2d_la = cc.run_param_harv_sim(hub, siphon, q_c2, tags, slim_ctx, use_harv=True, require_layer_a_only=True, log_triggers=True)

    # Also cross-check against Wave 5 sim_e.run_w5_sim
    r_c2d_w5 = sim_e.run_w5_sim(hub, siphon, q_c2, tags, None, ("S1", "S2", "S3", "S4"), cc.IS_LO, cc.VLT_HI, 30.0, "fusion", cc.THRS0, {"mode": "FIXED", "holds": cc.HOLDS0}, {"mode": "W5_T2_HARV_ONLY"}, slim_ctx)
    parity_diff = float(np.max(np.abs(r_c2d["daily_ret"] - r_c2d_w5["daily_ret"])))
    assert parity_diff < 1e-12, f"Parity diff {parity_diff}"

    parity = {}
    for nm, res in [("P1", r_p1), ("C1", r_c1), ("C2", r_c2), ("P1_HarvOnly", r_p1_h), ("C2d_C2_HarvOnly", r_c2d), ("C2d_LayerA_Only", r_c2d_la)]:
        mf = w3e.slice_7metrics(res, cc.IS_LO, cc.VLT_HI)
        mi = w3e.slice_7metrics(res, cc.IS_LO, cc.IS_HI)
        mv = w3e.slice_7metrics(res, cc.VAL_LO, cc.VAL_HI, exclude_924=True)
        mvr = w3e.slice_7metrics(res, cc.VAL_LO, cc.VAL_HI, exclude_924=False)
        mvlt = w3e.slice_7metrics(res, cc.VLT_LO, cc.VLT_HI)
        tr = res["trades"]
        same_day_t = int((tr["ent_t"].to_numpy()[1:] <= tr["ex_t"].to_numpy()[:-1]).sum()) if len(tr) > 1 else 0
        same_day_d = int((tr["entry_date"].to_numpy()[1:] <= tr["exit_date"].to_numpy()[:-1]).sum()) if len(tr) > 1 else 0
        parity[nm] = {
            "full": mf["mult"], "ex3": mf["ex3_mult"], "mdd": mf["mdd_pct"], "calmar": mf["calmar"], "n": mf["n"],
            "is": mi["mult"], "val_ex924": mv["mult"], "val_raw": mvr["mult"], "vault_cont": mvlt["mult"],
            "same_day_t": same_day_t, "same_day_d": same_day_d,
        }

    # 3. Death Gate 1: Full trigger table + counterfactual hold-to-expiry
    def _enrich_triggers(res: dict[str, Any]) -> list[dict[str, Any]]:
        tr_df = res["trades"]
        out = []
        for lg in res["trigger_logs"]:
            row_tr = tr_df[(tr_df["entry_date"] == lg["entry_date"]) & (tr_df["ticker"] == lg["ticker"])].iloc[0]
            cf_ret, cf_ex_t, cf_ex_date = calc_hold_to_expiry_ret(hub, lg["ent_t"], lg["m"], lg["hb"], lg["px_in"])
            harv_ret_pct = float(row_tr["ret_pct"])
            cf_ret_pct = round(cf_ret * 100.0, 2)
            deferred_days = int(row_tr["ex_t"]) - int(lg["trig_t"]) - 1
            split = "IS" if lg["entry_date"] <= cc.IS_HI else ("VAL" if lg["entry_date"] <= cc.VAL_HI else "VAULT")
            out.append({
                "split": split, "strat": lg["strat"], "code": lg["code"], "name": lg["name"],
                "entry_date": lg["entry_date"], "trig_date": lg["trig_date"], "exit_date": str(row_tr["exit_date"]),
                "cf_exit_date": cf_ex_date, "hold_days": int(row_tr["hold_days"]), "hb": lg["hb"],
                "deferred_days": deferred_days, "pk_close_pct": lg["pk_close_pct"], "cr_pct": lg["cr_pct"],
                "dd_from_pk_pp": lg["dd_from_pk_pp"], "brk": lg["brk"], "deg_q1_q34": lg["deg_q1_q34"], "qc": lg["qc"],
                "harv_ret_pct": harv_ret_pct, "cf_hold_ret_pct": cf_ret_pct, "net_diff_pp": round(harv_ret_pct - cf_ret_pct, 2),
            })
        return out

    c2d_triggers = _enrich_triggers(r_c2d)
    p1h_triggers = _enrich_triggers(r_p1_h)

    # 4. Paired exit isolation on P1 and on C2 across IS / VAL / VAULT / FULL
    paired_p1 = paired_isolation_full(r_p1["trades"], hub, slim_ctx)
    paired_c2 = paired_isolation_full(r_c2["trades"], hub, slim_ctx)

    # 5. Full trade diffs: C2 vs C2d, P1 vs C1, C1 vs C2
    diff_c2_c2d = diff_trade_lists(r_c2["trades"], r_c2d["trades"], "C2", "C2d")
    diff_p1_c1 = diff_trade_lists(r_p1["trades"], r_c1["trades"], "P1", "C1")
    diff_c1_c2 = diff_trade_lists(r_c1["trades"], r_c2["trades"], "C1", "C2")

    # 6. 2025-07-15 anchor MDD attribution (P1 vs C2 vs C2d)
    anc_0715 = {}
    for nm, q_u, uh in [("P1", q_p1, False), ("C2", q_c2, False), ("C2d", q_c2, True)]:
        ra = cc.run_param_harv_sim(hub, siphon, q_u, tags, slim_ctx, start_date="2025-07-15", end_date=cc.VLT_HI, use_harv=uh, log_triggers=True)
        anc_0715[nm] = {**_dd_attribution(ra), "n_harv_triggers": len(ra["trigger_logs"]), "harv_triggers": ra["trigger_logs"]}

    # 7. Death Gate 2: De-mining interception breakdown
    demine_audit = decompose_demine_intercepts(dfs, hub, tags, sc_p1, sc_c2)

    out_payload = {
        "static_checks": static_hits,
        "w5_engine_parity_diff": parity_diff,
        "parity": parity,
        "gate1_c2d_triggers": c2d_triggers,
        "gate1_p1h_triggers": p1h_triggers,
        "gate1_paired_on_P1": paired_p1,
        "gate1_paired_on_C2": paired_c2,
        "gate1_diff_C2_vs_C2d": diff_c2_c2d,
        "gate1_anchor_0715_dd_attr": anc_0715,
        "gate2_diff_P1_vs_C1": diff_p1_c1,
        "gate2_diff_C1_vs_C2": diff_c1_c2,
        "gate2_demine_intercepts": demine_audit,
        "rss_mb": cc.rss_mb(),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (cc.CRITIC_DIR / "_tmp_g1_g2.json").write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Gate 1 & 2 Complete] parity_diff={parity_diff:.2e} | C2d={parity['C2d_C2_HarvOnly']['full']}x | C2d_LayerA={parity['C2d_LayerA_Only']['full']}x | trig(IS/VAL/VLT)={sum(1 for x in c2d_triggers if x['split']=='IS')}/{sum(1 for x in c2d_triggers if x['split']=='VAL')}/{sum(1 for x in c2d_triggers if x['split']=='VAULT')} | RSS={cc.rss_mb()} MB")
    assert cc.rss_mb() <= 1800.0


if __name__ == "__main__":
    main()
