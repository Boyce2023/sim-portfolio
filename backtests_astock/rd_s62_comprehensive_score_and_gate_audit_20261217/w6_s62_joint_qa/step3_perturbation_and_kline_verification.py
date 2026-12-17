#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_perturbation_and_kline_verification.py — ±25% Perturbations on S6.2 Core + 24 raw K-line spot-checks."""
from __future__ import annotations

import json, pickle, sqlite3, sys, time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _w6_common import OUT, RD_S62, SIM, _adj, apply_oh3, load_base_ctx, p3  # noqa: E402
from _w6_eval import build_ref, eval_variant  # noqa: E402
from _w6_kline_cases import CASES_24  # noqa: E402
from _w6_tr_core import load_aux_packs  # noqa: E402
from _w6_tr_ops import op_3to4_zombies, op_5ban_yizi_le2, op_s1c_5y  # noqa: E402
from _w6_tr_ops2 import op_w1_rule, op_w9_l1_bonus  # noqa: E402


def run_perturbations(ctx: dict[str, Any], aux: dict[str, Any]) -> pd.DataFrame:
    v2_oh, v3_oh, ve_oh = apply_oh3(ctx["v2_p0"]), apply_oh3(ctx["v3_p0"]), apply_oh3(ctx["ve_p0"])
    v2_core = op_3to4_zombies(op_s1c_5y(v2_oh, aux), aux)
    v3_core = op_5ban_yizi_le2(op_3to4_zombies(v3_oh, aux), aux)
    ve_core = op_5ban_yizi_le2(op_3to4_zombies(ve_oh, aux), aux)
    t2_0, t2e_0 = ctx["t2_abn"], ctx["t2_ext"]
    ref_p0 = build_ref(ctx["v2_p0"], ctx["v3_p0"], ctx["ve_p0"], t2_0, t2e_0, ctx)
    ref_core = build_ref(v2_core, v3_core, ve_core, t2_0, t2e_0, ctx)

    s4 = aux["abn_d"]["s4_sim"].copy()
    for c in ("t1_mkt_t", "open_ret", "net_ret_080"):
        s4[c] = pd.to_numeric(s4[c], errors="coerce")
    have_t2 = set(zip(t2_0["buy_date"].astype(str).str[:10], t2_0["code6"].astype(str).str.zfill(6)))

    def _t2_thr(thr_t: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        ms4 = s4["open_ret"].between(-0.075, 0.045) & (s4["t1_mkt_t"] >= thr_t) & (s4["t1_mkt_t"] < 1.3)
        if not ms4.any():
            return t2_0, t2e_0
        add = p3.prepare_tier2_candidates(s4.loc[ms4], "Abn_1s", ctx["prev_all"], ctx["mkt_amt_t"], ctx["ice_3d_max"], min_amt_t=0.0, sub_prio=0.0)
        add = add[~add.apply(lambda r: (str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) in have_t2, axis=1)]
        return pd.concat([t2_0, add], ignore_index=True), pd.concat([t2e_0, add], ignore_index=True)

    tests: list[tuple[str, str, Any, Any, Any, Any, Any]] = [
        ("BASE_CORE", "Base", v2_core, v3_core, ve_core, t2_0, t2e_0),
        ("W1_3to4_zt20eq1_m4.5", "W1_3to4", op_w1_rule(v2_core, "3to4_zt20eq1", -4.5), op_w1_rule(v3_core, "3to4_zt20eq1", -4.5), op_w1_rule(ve_core, "3to4_zt20eq1", -4.5), t2_0, t2e_0),
        ("W1_3to4_zt20eq1_m6.0", "W1_3to4", op_w1_rule(v2_core, "3to4_zt20eq1", -6.0), op_w1_rule(v3_core, "3to4_zt20eq1", -6.0), op_w1_rule(ve_core, "3to4_zt20eq1", -6.0), t2_0, t2e_0),
        ("W1_3to4_zt20eq1_m7.5", "W1_3to4", op_w1_rule(v2_core, "3to4_zt20eq1", -7.5), op_w1_rule(v3_core, "3to4_zt20eq1", -7.5), op_w1_rule(ve_core, "3to4_zt20eq1", -7.5), t2_0, t2e_0),
        ("W1_3to4_zt20eq1_m10", "W1_3to4", op_w1_rule(v2_core, "3to4_zt20eq1", -10.0), op_w1_rule(v3_core, "3to4_zt20eq1", -10.0), op_w1_rule(ve_core, "3to4_zt20eq1", -10.0), t2_0, t2e_0),
        ("W1_2to3_sh_m6.0", "W1_2to3", op_w1_rule(v2_core, "2to3_shallow_slow", -6.0), op_w1_rule(v3_core, "2to3_shallow_slow", -6.0), op_w1_rule(ve_core, "2to3_shallow_slow", -6.0), t2_0, t2e_0),
        ("W1_2to3_sh_m8.0", "W1_2to3", op_w1_rule(v2_core, "2to3_shallow_slow", -8.0), op_w1_rule(v3_core, "2to3_shallow_slow", -8.0), op_w1_rule(ve_core, "2to3_shallow_slow", -8.0), t2_0, t2e_0),
        ("W1_2to3_sh_m10.0", "W1_2to3", op_w1_rule(v2_core, "2to3_shallow_slow", -10.0), op_w1_rule(v3_core, "2to3_shallow_slow", -10.0), op_w1_rule(ve_core, "2to3_shallow_slow", -10.0), t2_0, t2e_0),
        ("W1_L1_stepup_m4.5", "W1_L1", op_w1_rule(v2_core, "L1_stepup20_gt5", -4.5), op_w1_rule(v3_core, "L1_stepup20_gt5", -4.5), op_w1_rule(ve_core, "L1_stepup20_gt5", -4.5), t2_0, t2e_0),
        ("W1_L1_stepup_m6.0", "W1_L1", op_w1_rule(v2_core, "L1_stepup20_gt5", -6.0), op_w1_rule(v3_core, "L1_stepup20_gt5", -6.0), op_w1_rule(ve_core, "L1_stepup20_gt5", -6.0), t2_0, t2e_0),
        ("W1_L1_stepup_m7.5", "W1_L1", op_w1_rule(v2_core, "L1_stepup20_gt5", -7.5), op_w1_rule(v3_core, "L1_stepup20_gt5", -7.5), op_w1_rule(ve_core, "L1_stepup20_gt5", -7.5), t2_0, t2e_0),
        ("W4_AbnS4_0.75T", "W4_AbnS4", v2_core, v3_core, ve_core, *_t2_thr(0.75)),
        ("W4_AbnS4_1.00T", "W4_AbnS4", v2_core, v3_core, ve_core, *_t2_thr(1.00)),
        ("W4_AbnS4_1.25T", "W4_AbnS4", v2_core, v3_core, ve_core, *_t2_thr(1.25)),
        ("W9_L1_dP2_p2.25", "W9_dP2", *op_w9_l1_bonus(v2_core, v3_core, ve_core, aux, ctx, "dp2_flip", 2.25), t2_0, t2e_0),
        ("W9_L1_dP2_p3.00", "W9_dP2", *op_w9_l1_bonus(v2_core, v3_core, ve_core, aux, ctx, "dp2_flip", 3.00), t2_0, t2e_0),
        ("W9_L1_dP2_p3.75", "W9_dP2", *op_w9_l1_bonus(v2_core, v3_core, ve_core, aux, ctx, "dp2_flip", 3.75), t2_0, t2e_0),
    ]
    rows = []
    for tag, grp, v2, v3, ve, t2, t2e in tests:
        r, _ = eval_variant(tag, grp, tag, v2, v3, ve, t2, t2e, ref_p0, ref_core, ctx)
        rows.extend(r)
        m2 = next(x for x in r if x["window"] == "M2_IS")
        m3 = next(x for x in r if x["window"] == "M3_OOS")
        print(f"[PERT {tag:22s}] M2={m2['nav_120x']:9.1f}x(casc={m2['casc_120x']:9.1f}x) | M3={m3['nav_120x']:9.1f}x(casc={m3['casc_120x']:9.1f}x)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "w6_perturbation_audit.csv", index=False)
    return df


def run_kline_24_audit() -> pd.DataFrame:
    SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
    w1f = pd.read_parquet(RD_S62 / "w1_prezt_bad_pattern_penalties/w1_prezt_features.parquet")
    w1f["buy_date"] = w1f["buy_date"].astype(str).str[:10]
    w1f["code6"] = w1f["code6"].astype(str).str.zfill(6)
    w1_lu = {(str(r.strategy_id), r.buy_date, r.code6): r._asdict() for r in w1f.itertuples(index=False)}

    codes = sorted({c for _, _, _, c, _, _ in CASES_24})
    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "name", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "open_ret", "is_zt", "is_yizi", "streak", "margin_elig", "tox_90d"],
        filters=[("code6", "in", codes)],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    sys.path.insert(0, str(RD_S62 / "w5_hard_gates_10cm_low_global"))
    import _w5_global_tox as gtox  # noqa: E402
    by_c6 = {c: g.reset_index(drop=True) for c, g in sfc.groupby("code6", sort=False)}
    sig_pairs = []
    for _, _, bd, c6, _, _ in CASES_24:
        g = by_c6.get(c6)
        if g is not None:
            d2i = {d: i for i, d in enumerate(g["date"])}
            if bd in d2i and d2i[bd] > 0:
                sig_pairs.append((str(g.iloc[d2i[bd] - 1]["date"]), c6))
    notices = gtox.query_notices_pit(sig_pairs)

    sys.path.insert(0, str(RD_S62 / "w2_astock2_scoring_system"))
    from _w2_common import build_daily_track_signals, tag_stock_resonance  # noqa: E402
    _, daily_sig, l3_info, code_to_l3 = build_daily_track_signals()

    import re
    re_exc_fix = re.compile(r"(?:不减持|承诺不减持|终止减持|减持.*(?:完成|结果|完毕)|实施完毕|提前终止减持)")
    out = []
    for wk, sid, bd, c6, note, mkind in CASES_24:
        g = by_c6[c6]
        d2i = {d: i for i, d in enumerate(g["date"])}
        b_idx = d2i[bd]
        rb, rs = g.iloc[b_idx], g.iloc[b_idx - 1]
        sd = str(rs["date"])
        raw_op = float(rb["open"] / rb["pre_close"] - 1.0)
        op_err = abs(raw_op - float(rb["open_ret"])) if pd.notna(rb["open_ret"]) else 0.0

        # Compute pre-ZT ws_date (streak==1 start or sig_date) ret_pre20 / zt_cnt_pre20
        ws_idx = b_idx - 1
        while ws_idx > 0 and bool(g.iloc[ws_idx]["is_zt"]):
            ws_idx -= 1
        win20 = g.iloc[max(0, ws_idx - 19) : ws_idx + 1]
        pre_base = g.iloc[max(0, ws_idx - 20)]
        qf_ws = float(g.iloc[ws_idx]["qfq_factor"] or 1.0)
        qf_p = float(pre_base["qfq_factor"] or 1.0)
        ret20_calc = (float(g.iloc[ws_idx]["close"]) / qf_ws) / (float(pre_base["close"]) / qf_p) - 1.0
        zt20_calc = int(win20["is_zt"].fillna(False).sum())

        w1r = w1_lu.get((sid, bd, c6), {})
        w1_err = abs(ret20_calc - float(w1r["ret_pre20"])) if ("ret_pre20" in w1r and pd.notna(w1r["ret_pre20"])) else np.nan

        lo90 = (pd.Timestamp(sd) - pd.Timedelta(days=90)).strftime("%Y-%m-%d 00:00:00")
        h90 = [t for p, t in notices.get(c6, ()) if lo90 <= p <= f"{sd} 23:59:59"]
        is_evil = any(
            (gtox.RE_TRUE_JIANCHI.search(t) and not re_exc_fix.search(t))
            or gtox.RE_TRUE_LIAN.search(t) or gtox.RE_TRUE_TUISHI.search(t)
            or (gtox.RE_TRUE_WENXUN.search(t) and not gtox.RE_WENXUN_EXC.search(t))
            for t in h90
        )
        rd_tag = tag_stock_resonance(c6, sd, daily_sig, l3_info, code_to_l3) if mkind == "rd076" else {}
        out.append({
            "worker": wk, "sid": sid, "buy_date": bd, "sig_date": sd, "code6": c6, "name": str(rb["name"]),
            "role_note": note, "raw_open_ret%": round(raw_op * 100, 3), "sfc_open_err": round(op_err, 8),
            "ws_date_calc": str(g.iloc[ws_idx]["date"]), "ret_pre20_calc%": round(ret20_calc * 100, 2),
            "zt_cnt_pre20_calc": zt20_calc, "w1_ret20_err": round(float(w1_err), 8) if pd.notna(w1_err) else np.nan,
            "raw_margin_elig": bool(rs["margin_elig"]) if pd.notna(rs["margin_elig"]) else False,
            "raw_tox_90d": bool(rs["tox_90d"]) if pd.notna(rs["tox_90d"]) else False,
            "true_evil_notice": is_evil, "rd076_ai_rank": rd_tag.get("ai_rank", np.nan),
            "notice_sample": "; ".join(h90[:2])[:90],
        })
    df_k = pd.DataFrame(out)
    df_k.to_csv(OUT / "w6_kline_24cases_spotcheck.csv", index=False)
    print(f"[KLINE 24/24] max_open_err={df_k['sfc_open_err'].max():.2e}, max_w1_ret20_err={df_k['w1_ret20_err'].max():.2e}")
    return df_k


if __name__ == "__main__":
    t0 = time.time()
    abn_c = set(pickle.load(open(RD_S62 / "w4_hard_gates_10cm_midhigh/_cache/w4_abn12_full_legs.pkl", "rb"))["s4_sim"]["code6"].astype(str).str.zfill(6))
    w9_c = set(pd.read_parquet(RD_S62 / "w9_reverse_bonus_factors/_cache/w9_full_pools.parquet", columns=["code6"])["code6"].astype(str).str.zfill(6))
    ctx = load_base_ctx(abn_c | w9_c)
    aux = load_aux_packs(ctx)
    run_perturbations(ctx, aux)
    run_kline_24_audit()
    print(f"[Step 3 DONE in {time.time()-t0:.1f}s]")
