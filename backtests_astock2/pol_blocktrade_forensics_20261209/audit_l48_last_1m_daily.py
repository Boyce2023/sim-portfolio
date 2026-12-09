#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Audit exact live L4.8 (S5_HNVETO_NOBT) vs L4.7 daily passed candidates over the last 1 month (2026-11-09..2026-12-08)."""
from __future__ import annotations
import os, sys, json, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PROD = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
OV_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207"
OUT = ROOT / "sim-portfolio/backtests_astock2/pol_blocktrade_forensics_20261209"
OV_TMP = OUT / "_ov_1m_cache"
OV_TMP.mkdir(parents=True, exist_ok=True)
for p in (str(PROD), str(OV_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import l41_live_engine as l41
import l46_rules as l46
import l48_attention_rules as l48
import build_zsxq_pit_theme_map as bmap
import zsxq_theme_lib as ztl


def build_all_pit_overlays_one_pass(eval_dates: list[str], k_thr: int = 3, min_share: float = 0.15) -> dict[str, Path]:
    need = [d for d in eval_dates if not (OV_TMP / f"ov_{d.replace('-', '')}.parquet").exists()]
    if not need:
        return {d: OV_TMP / f"ov_{d.replace('-', '')}.parquet" for d in eval_dates}
    rx_items = list(ztl.build_concept_regex_map().items())
    cal_ext = bmap.load_extended_calendar()
    alias_map = ztl.load_stock_name_aliases()
    cols = ["topic_hash", "date", "parsed_time", "category", "is_empty_or_ad", "is_recap", "is_cluster_head", "pit_listed_tickers", "n_pit_tickers", "full_clean_text", "stripped_text"]
    df = pd.read_parquet(bmap.CLEAN_ZSXQ_PQ, columns=cols).merge(
        pd.read_parquet(bmap.EVENTS_PIT_PQ, columns=["topic_hash", "neg_debunk"]), on="topic_hash", how="left"
    )
    m = (
        df["category"].isin(bmap.QUAL_CATS) & (df["n_pit_tickers"] >= 1) & (df["n_pit_tickers"] <= 6)
        & (~df["is_empty_or_ad"].fillna(False)) & (~df["is_recap"].fillna(False))
        & df["is_cluster_head"].fillna(False) & (~df["neg_debunk"].fillna(False))
    )
    df = df.loc[m].copy()
    df = df[~df["stripped_text"].astype(str).str.slice(0, 80).str.contains(bmap.RE_EXTRA_RECAP, na=False)].copy()
    df["activation_date"] = bmap.compute_strict_activation_dates(df["date"].astype(str).tolist(), df["parsed_time"].astype(str).tolist(), cal_ext)
    max_d = max(eval_dates)
    df = df[df["activation_date"] <= max_d].sort_values(["activation_date", "parsed_time", "topic_hash"], kind="mergesort").reset_index(drop=True)

    fam_cnts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # [cnt, n1_cnt]
    stk_tot: dict[str, int] = defaultdict(int)
    dates_s = sorted(eval_dates)
    d_ptr = 0

    def emit(as_of: str) -> None:
        p = OV_TMP / f"ov_{as_of.replace('-', '')}.parquet"
        if p.exists():
            return
        by_c: dict[str, list[tuple[int, int, int, str, float]]] = defaultdict(list)
        for (c6, fid), (cnt, n1c) in fam_cnts.items():
            if cnt < k_thr:
                continue
            sh = cnt / max(stk_tot[c6], 1)
            if sh < min_share and n1c < 2:
                continue
            by_c[c6].append((cnt, n1c, -ztl.FAM_TO_IDX[fid], fid, round(sh, 4)))
        recs = []
        for c6, arr in by_c.items():
            arr.sort(reverse=True)
            cnt, _, _, fid, sh = arr[0]
            recs.append({"code6": c6, "as_of_date": as_of, "fam_id": fid, "fam_cnt": cnt, "fam_share": sh})
        pd.DataFrame(recs).to_parquet(p, index=False)

    for txt, full_txt, ntk, tks_s, act_d in zip(
        df["stripped_text"].astype(str), df["full_clean_text"].astype(str),
        df["n_pit_tickers"].to_numpy(np.int32), df["pit_listed_tickers"].astype(str),
        df["activation_date"].astype(str),
    ):
        while d_ptr < len(dates_s) and act_d > dates_s[d_ptr]:
            emit(dates_s[d_ptr])
            d_ptr += 1
        tks = ztl.order_tickers_by_mention([x.strip().zfill(6) for x in tks_s.split(",") if x.strip()], full_txt, txt, alias_map)
        for c6 in tks:
            stk_tot[c6] += 1
        t_clean = bmap.RE_EMOJI.sub(" ", bmap.RE_DISC.sub("", txt))
        short_or_single = (ntk == 1) or (len(t_clean) <= 250)
        matched = [tid for tid, rx in rx_items if (m1 := rx.search(t_clean)) is not None and (short_or_single or m1.start() < 220 or rx.search(t_clean, m1.end()) is not None)]
        if not matched:
            continue
        is_n1 = 1 if len(tks) == 1 else 0
        for c6 in tks:
            for fid in dict.fromkeys(ztl.SUB_TO_FAM[s] for s in matched):
                st = fam_cnts[(c6, fid)]
                st[0] += 1
                st[1] += is_n1
    while d_ptr < len(dates_s):
        emit(dates_s[d_ptr])
        d_ptr += 1
    return {d: OV_TMP / f"ov_{d.replace('-', '')}.parquet" for d in eval_dates}


def main() -> None:
    t0 = time.time()
    all_dates = sorted(
        pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet", columns=["trade_date"])["trade_date"]
        .astype(str).str[:10].unique().tolist()
    )
    eval_dates = [d for d in all_dates if "2026-11-09" <= d <= "2026-12-08"]
    print(f"[1M Audit] {len(eval_dates)} trading days: {eval_dates[0]} .. {eval_dates[-1]}", flush=True)

    ov_map = build_all_pit_overlays_one_pass(eval_dates)
    print(f"[1M Audit] Built {len(ov_map)} strict-PIT overlays in {time.time()-t0:.1f}s", flush=True)

    qmt09 = {}
    qmt_p = ROOT / "sim-portfolio/qmt/qmt_bridge/full_market_0925_20261209.json"
    if qmt_p.exists():
        raw = json.loads(qmt_p.read_text(encoding="utf-8"))
        for k, v in (raw.get("quotes") or raw.get("data") or raw).items():
            if isinstance(v, dict) and v.get("open") and v.get("pre_close"):
                c6 = "".join(ch for ch in str(k) if ch.isdigit())[-6:].zfill(6)
                op, pc = float(v["open"]), float(v["pre_close"])
                if op > 0 and pc > 0:
                    qmt09[c6] = (op, (op / pc - 1.0) * 100.0)

    env = l41.build_l41_env(as_of_date="2026-12-08", eval_dates=eval_dates, warmup_cal_days=580, allow_live_fetch=False)
    aux = l46.build_l46_aux_ctx(env, "2026-12-08")
    l48_ctx = l48.build_l48_ctx("2026-12-08")
    dates_env = [str(d)[:10] for d in env["cal"]]
    d2i = env["d2i"]
    c2j = env["c2j"]
    O, H, L, C = env["ao"], env["ah"], env["al"], env["ac_ff"]
    PAC, YIZI = env["pac"], env["is_yizi"]

    def next_day_info(d: str, c6: str) -> tuple[str, float | None, bool | None, float | None, float | None]:
        ti = d2i[d]
        j = c2j.get(c6)
        if d == "2026-12-08":
            if c6 in qmt09:
                _, gp = qmt09[c6]
                return ("2026-12-09", round(gp, 2), (-2.0 <= gp <= 4.5), None, None)
            return ("2026-12-09", None, None, None, None)
        t1 = ti + 1
        if t1 >= len(dates_env) or j is None:
            return ("", None, None, None, None)
        d1 = dates_env[t1]
        pc, op, cl1 = float(PAC[t1, j]), float(O[t1, j]), float(C[t1, j])
        if not (np.isfinite(pc) and pc > 0 and np.isfinite(op) and op > 0):
            return (d1, None, None, None, None)
        gp = (op / pc - 1.0) * 100.0
        is_yiz = bool(YIZI[t1, j])
        ok = (-2.0 <= gp <= 4.5) and (not is_yiz)
        t5 = min(t1 + 4, len(dates_env) - 1)
        c5 = float(C[t5, j])
        ret1 = round((cl1 / op - 1.0) * 100.0, 2) if (np.isfinite(cl1) and cl1 > 0) else None
        ret5 = round((c5 / op - 1.0) * 100.0, 2) if (np.isfinite(c5) and c5 > 0) else None
        return (d1, round(gp, 2), ok, ret1, ret5)

    rows = []
    for d in eval_dates:
        r48 = l41.score_day(env, d, apply_t1_open_filter=False, aux=aux, overlay_pq=ov_map[d], l48_ctx=l48_ctx)
        r47 = l41.score_day(env, d, apply_t1_open_filter=False, aux=aux, overlay_pq=ov_map[d], apply_l48=False)
        p48, p47 = r48["passed"], r47["passed"]
        t48_1 = f"{p48[0]['code']} {p48[0]['name']}({p48[0]['branch']} {p48[0]['score']:.1f})" if p48 else "空仓"
        t47_1 = f"{p47[0]['code']} {p47[0]['name']}({p47[0]['branch']} {p47[0]['score']:.1f})" if p47 else "空仓"
        chg = "变" if ((p48[0]["code"] if p48 else "") != (p47[0]["code"] if p47 else "")) else "同"
        veto_s = ";".join(f"{v['code']}{v['name']}:{v['reason']}" for v in (r48.get("l48_meta") or {}).get("vetoed", []))

        top3, picked_s, p_ret1, p_ret5 = [], "空仓/无甜区", None, None
        for idx_k, it in enumerate(p48[:10], 1):
            d1, gp, ok, r1, r5 = next_day_info(d, it["code"])
            gp_s = f"{gp:+.1f}%" if gp is not None else "NA"
            ok_s = "甜" if ok else ("外" if ok is False else "?")
            if idx_k <= 3:
                dl = float(it.get("l48_delta", 0.0))
                dl_s = f"{dl:+.1f}" if abs(dl) >= 0.05 else "0"
                top3.append(f"#{idx_k} {it['code']}{it['name']}({it['branch']} {it['score']:.1f},Δ{dl_s},{gp_s}{ok_s})")
            if picked_s == "空仓/无甜区" and ok:
                picked_s = f"#{idx_k} {it['code']} {it['name']}({it['branch']},{gp_s})"
                p_ret1, p_ret5 = r1, r5

        non_star = next((it for it in p48 if not str(it["code"]).startswith(("688", "689"))), None)
        ns_s = f"{non_star['code']} {non_star['name']}({non_star['score']:.1f})" if non_star else "无"
        br_cnt = {}
        for it in p48:
            br_cnt[it["branch"]] = br_cnt.get(it["branch"], 0) + 1
        br_s = "/".join(f"{k}:{v}" for k, v in br_cnt.items()) if br_cnt else "0"
        d1_disp = next_day_info(d, p48[0]["code"])[0] if p48 else ""
        rows.append({
            "signal_date": d, "buy_date": d1_disp, "n_l48": len(p48), "n_l47": len(p47), "branches": br_s,
            "top1_l48": t48_1, "top1_l47": t47_1, "top1_chg": chg, "non_star1": ns_s,
            "sweet_pick": picked_s, "pick_ret1d": p_ret1, "pick_ret5d": p_ret5,
            "vetoed": veto_s, "cons_rot_veto": bool(r48.get("cons_rot_veto", False)),
            "top3_detail": " | ".join(top3) if top3 else "无过线",
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT / "l48_last_1m_daily_passed.csv", index=False)
    print(out_df[["signal_date", "n_l48", "n_l47", "top1_chg", "top1_l48", "sweet_pick", "pick_ret5d", "vetoed"]].to_string(index=False))
    print("\n=== TOP3 DETAIL ===")
    for r in rows:
        cv = " [消费ROT拦截]" if r["cons_rot_veto"] else ""
        print(f"{r['signal_date']} ({r['n_l48']:2d}只,{r['branches']:<14}) | {r['top3_detail']}{cv}")
    print(f"\n[DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
