#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w5_global_tox.py — Cross-strategy & full-market SFC tox_90d / notice_bad subtype audit."""
from __future__ import annotations

import os, pickle, re, sqlite3, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches/backtests_astock")
OUT_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w5_hard_gates_10cm_low_global"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _w5_common as w5c  # noqa: E402

RE_TRUE_JIANCHI = re.compile(r"(?:减持计划|股东减持|减持股份|减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持)")
RE_JIANCHI_EXC = re.compile(r"(?:不减持|承诺不减持|终止减持|减持.*完成|减持.*结果|提前终止减持)")
RE_TRUE_LIAN = re.compile(r"(?:立案调查|收到立案|立案告知书|违法违规|行政处罚)")
RE_TRUE_TUISHI = re.compile(r"(?:退市风险|终止上市)")
RE_TRUE_WENXUN = re.compile(r"(?:监管工作函|监管函|关注函|问询函|警示函|停牌核查|重点监控)")
RE_WENXUN_EXC = re.compile(r"(?:回复|回函|撤销|取消|解除|核查意见|风险评估报告|事前认可函)")
RE_TRUE_CLARIFY = re.compile(r"(?:澄清|辟谣|不存在|不涉及|未筹划|未发现|无应披露)")
RE_FXTS = re.compile(r"(?:股票交易风险提示|股票交易异常波动|异常波动|风险提示|敬请广大投资者注意)")
RE_IMPAIR_LOSS = re.compile(r"(?:资产减值|商誉减值|信用减值|计提减值|计提资产减值|业绩预亏|业绩预减|业绩预告|略减|预计.*亏损|亏损)")
RE_LAWSUIT_PLG = re.compile(r"(?:诉讼|仲裁|质押|冻结)")


def query_notices_pit(pairs: list[tuple[str, str]]) -> dict[str, list[tuple[str, str]]]:
    """Query CNINFO SQLite (?mode=ro) + pit_reg_tox parquet for (sig_date/buy_date, code6)."""
    codes = sorted({str(c).zfill(6) for _, c in pairs if c})
    if not codes:
        return {}
    min_d = (pd.Timestamp(min(str(d)[:10] for d, _ in pairs)) - pd.Timedelta(days=95)).strftime("%Y-%m-%d")
    max_ts = f"{max(str(d)[:10] for d, _ in pairs)} 23:59:59"
    notices: dict[str, list[tuple[str, str]]] = {}
    seen: set[tuple[str, str, str]] = set()
    con = sqlite3.connect(f"file:{SIM / 'data/cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    try:
        for i in range(0, len(codes), 400):
            ch = codes[i : i + 400]
            ph = ",".join("?" * len(ch))
            q = (
                f"SELECT sec_code, pub_datetime_cst, title FROM notices "
                f"WHERE sec_code IN ({ph}) AND pub_datetime_cst >= ? AND pub_datetime_cst <= ? "
                f"AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市%' OR title LIKE '%终止上市%' "
                f"OR title LIKE '%违规%' OR title LIKE '%处罚%' OR title LIKE '%函%' OR title LIKE '%风险%' "
                f"OR title LIKE '%减值%' OR title LIKE '%预告%' OR title LIKE '%预亏%' OR title LIKE '%预减%' "
                f"OR title LIKE '%略减%' OR title LIKE '%亏损%' OR title LIKE '%诉讼%' OR title LIKE '%质押%' OR title LIKE '%冻结%' OR title LIKE '%澄清%' OR title LIKE '%波动%')"
            )
            for sc, pub, ttl in con.execute(q, (*ch, min_d, max_ts)):
                c6, p, t = str(sc).zfill(6), str(pub)[:19], str(ttl or "")
                k = (c6, p[:10], t[:45])
                if k not in seen:
                    seen.add(k)
                    notices.setdefault(c6, []).append((p, t))
    finally:
        con.close()
    rt = pq.read_table(
        SIM / "data/pit_reg_tox_notices_5y_complete.parquet",
        columns=["sec_code", "pub_datetime_cst", "title"],
        filters=[("sec_code", "in", codes), ("pub_datetime_cst", ">=", min_d), ("pub_datetime_cst", "<=", max_ts)],
    ).to_pandas()
    for r in rt.itertuples(index=False):
        c6, p, t = str(r.sec_code).zfill(6), str(r.pub_datetime_cst)[:19], str(r.title or "")
        k = (c6, p[:10], t[:45])
        if k not in seen:
            seen.add(k)
            notices.setdefault(c6, []).append((p, t))
    return notices


def classify_90d_notices(pairs: list[tuple[str, str]], notices: dict[str, list[tuple[str, str]]]) -> pd.DataFrame:
    """Classify each (ref_dt, code6) in 90d window into strict mutually-exclusive buckets."""
    rows = []
    for dt_s, c6_s in sorted({(str(d)[:10], str(c).zfill(6)) for d, c in pairs if d and c}):
        lo90 = (pd.Timestamp(dt_s) - pd.Timedelta(days=90)).strftime("%Y-%m-%d 00:00:00")
        lo4 = (pd.Timestamp(dt_s) - pd.Timedelta(days=4)).strftime("%Y-%m-%d 00:00:00")
        hi = f"{dt_s} 23:59:59"
        h90 = [t for p, t in notices.get(c6_s, ()) if lo90 <= p <= hi]
        h4 = [t for p, t in notices.get(c6_s, ()) if lo4 <= p <= hi]
        jc = any(RE_TRUE_JIANCHI.search(t) and (not RE_JIANCHI_EXC.search(t)) for t in h90)
        la = any(RE_TRUE_LIAN.search(t) for t in h90)
        ts = any(RE_TRUE_TUISHI.search(t) for t in h90)
        wx = any(RE_TRUE_WENXUN.search(t) and (not RE_WENXUN_EXC.search(t)) for t in h90)
        cl = any(RE_TRUE_CLARIFY.search(t) for t in h4)
        fx = any(RE_FXTS.search(t) for t in h90)
        imp = any(RE_IMPAIR_LOSS.search(t) for t in h90)
        lp = any(RE_LAWSUIT_PLG.search(t) for t in h90)
        is_evil = jc or la or ts or wx or cl
        if is_evil:
            bucket = "A_True_Toxic"
        elif imp:
            bucket = "C_Impair_PreLoss_Only"
        elif lp:
            bucket = "D_Lawsuit_Pledge_Only"
        elif fx:
            bucket = "B_FXTS_Only"
        else:
            bucket = "E_Other_NoEvil"
        rows.append({
            "ref_dt": dt_s, "code6": c6_s, "bucket": bucket,
            "hit_jc": jc, "hit_la": la, "hit_ts": ts, "hit_wx": wx, "hit_cl": cl,
            "hit_fx": fx, "hit_imp": imp, "hit_lp": lp,
            "sample_title": "; ".join(h90[:2])[:140],
        })
    return pd.DataFrame(rows)


def eval_tox_buckets(df: pd.DataFrame, dt_col: str, ret_col: str, strat: str) -> list[dict[str, Any]]:
    out = []
    for bkt in ["ALL_TOX", "A_True_Toxic", "B_FXTS_Only", "C_Impair_PreLoss_Only", "D_Lawsuit_Pledge_Only", "CD_Acct_Lawsuit", "NON_EVIL_ALL"]:
        if bkt == "ALL_TOX":
            sub = df
        elif bkt == "CD_Acct_Lawsuit":
            sub = df[df["bucket"].isin(["C_Impair_PreLoss_Only", "D_Lawsuit_Pledge_Only"])]
        elif bkt == "NON_EVIL_ALL":
            sub = df[df["bucket"] != "A_True_Toxic"]
        else:
            sub = df[df["bucket"] == bkt]
        for wn, lo, hi in w5c.WINDOWS_5Y:
            w = sub[(sub[dt_col] >= lo) & (sub[dt_col] <= hi)] if not sub.empty else pd.DataFrame()
            st = w5c.summarize_trades(w[ret_col].to_numpy(float) if not w.empty else np.array([]))
            out.append({"strategy": strat, "tox_bucket": bkt, "window": wn, **st})
    return out


def run_global_tox_audit(ctx: dict[str, Any]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Dissect tox_90d / notice_bad across all 10cm + 20cm strategies + mother pools + S6.1."""
    prev_all = ctx["prev_all"]
    sfc = pq.read_table(SIM / "data/feature_store/stock_flow_chip_pit.parquet",
                        columns=["date", "code6", "tox_90d"], filters=[("date", ">=", "2021-10-01")]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]; sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    tox_set = set(zip(sfc.loc[sfc["tox_90d"] == 1, "date"], sfc.loc[sfc["tox_90d"] == 1, "code6"]))

    # 1. Gather tox-blocked pools across strategies
    p12_d = pickle.load(open(QUAR / "rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_1to2.pkl", "rb"))
    h12 = p12_d["df_h"]
    # For 1to2, simulate/pull ret from h_cache or 2d forward ret via inv12; easier: use h_cache + s9b or mother_pools ret_2d_80
    mp = pq.read_table(SIM / "backtests_astock/rd_abnormal_timeline_all11_20261209/mother_pools_with_abn.parquet").to_pandas()
    mp["dt"] = mp["buy_date"].astype(str).str[:10]; mp["sd"] = mp["sig_date"].astype(str).str[:10]
    mp["c6"] = mp["code6"].astype(str).str.zfill(6)
    mp["is_tox"] = [(r.sd, r.c6) in tox_set for r in mp.itertuples(index=False)]
    mp_tox = mp[mp["is_tox"]].copy()

    # 2to3 tox_90d in core window (952 rows)
    r23 = pq.read_table(SIM / "backtests_astock/clean_2to3_v10_20261117/data_pit/clean_2to3_5y.parquet").to_pandas()
    t23 = r23[r23["buyable_open"] & (~r23["prev_is_yizi"]) & r23["has_tox_90d"] & r23["open_pct"].between(-0.065, 0.025) & (r23["plate_sz"] < 15)].copy()
    t23["dt"] = t23["buy_date"].astype(str).str[:10]; t23["sd"] = t23["sig_date"].astype(str).str[:10]; t23["c6"] = t23["code"].astype(str).str.zfill(6)
    t23["ret"] = t23["ret_opn_f30"].fillna(t23["ret_opn_cc"]).astype(float) - 0.0080

    # 3to4, 4to5, shigh, 20cm_l2
    p34 = pickle.load(open(SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_3to4_data.pkl", "rb"))["df_all"]
    p34 = p34[(p34["base_sc"] >= 90.0) & p34["net_ret_080"].notna()].copy()
    p34["dt"] = p34["dt"].astype(str).str[:10]; p34["sd"] = p34["sig_date"].astype(str).str[:10]; p34["c6"] = p34["c6"].astype(str).str.zfill(6)
    p34_tox = p34[[(r.sd, r.c6) in tox_set for r in p34.itertuples(index=False)]].copy()

    p45 = pickle.load(open(SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_4to5_data.pkl", "rb"))["df_all"]
    p45 = p45[(p45["base_sc"] >= 114.0) & p45["net_ret_080"].notna()].copy()
    p45["dt"] = p45["dt"].astype(str).str[:10]; p45["sd"] = [prev_all.get(d, "") for d in p45["dt"]]; p45["c6"] = p45["c6"].astype(str).str.zfill(6)
    p45_tox = p45[[(r.sd, r.c6) in tox_set for r in p45.itertuples(index=False)]].copy()

    psh = pickle.load(open(SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_shigh.pkl", "rb"))["df_all"]
    psh["dt"] = psh["buy_date"].astype(str).str[:10]; psh["sd"] = psh["d1"].astype(str).str[:10]; psh["c6"] = psh["code"].astype(str).str.zfill(6)
    psh_tox = psh[(psh["score_v231"] >= 65.0) & psh["net_ret_080"].notna() & (psh["tox"].astype(bool) | [((r.sd, r.c6) in tox_set) for r in psh.itertuples(index=False)])].copy()

    w2b = pickle.load(open(QUAR / "rd_s44_marathon_20261209/wave2b_20cm_ablation_merge/_cache_w2b.pkl", "rb"))
    l2 = w2b["l2"].copy()
    l2["dt"] = l2["dt"].astype(str).str[:10]; l2["sd"] = l2["sig_date"].astype(str).str[:10]; l2["c6"] = l2["c6"].astype(str).str.zfill(6)
    l2_tox = l2[(l2["new_score_uni_full"] >= 70.0) & l2["ret_use"].notna() & l2["tox_pre"].fillna(False).astype(bool)].copy()

    # Query CNINFO once for all pairs
    all_pairs = (
        list(zip(mp_tox["sd"], mp_tox["c6"])) + list(zip(t23["sd"], t23["c6"]))
        + list(zip(p34_tox["sd"], p34_tox["c6"])) + list(zip(p45_tox["sd"], p45_tox["c6"]))
        + list(zip(psh_tox["sd"], psh_tox["c6"])) + list(zip(l2_tox["sd"], l2_tox["c6"]))
    )
    notices = query_notices_pit(all_pairs)
    cls_df = classify_90d_notices(all_pairs, notices)

    rows = []
    for sname, df_s, rcol in [
        ("s_2to3_core_tox", t23, "ret"), ("s_3to4_tox", p34_tox, "net_ret_080"),
        ("s_4to5_tox", p45_tox, "net_ret_080"), ("s_high_tox", psh_tox, "net_ret_080"),
        ("s_20cm_l2_tox", l2_tox, "ret_use"), ("MOTHER_ALL_tox", mp_tox, "ret_2d_80"),
        ("MOTHER_10cm_2b_tox", mp_tox[mp_tox["pool_10cm_2b"]], "ret_2d_80"),
        ("MOTHER_20cm_zt_tox", mp_tox[mp_tox["pool_20cm_zt"]], "ret_2d_80"),
    ]:
        m = df_s.merge(cls_df, left_on=["sd", "c6"], right_on=["ref_dt", "code6"], how="left")
        m["bucket"] = m["bucket"].fillna("E_Other_NoEvil")
        rows.extend(eval_tox_buckets(m, "dt", rcol, sname))

    # S6.1 test on 20cm_l2: veto ALL tox vs veto ONLY True_Toxic (keep C_Impair_PreLoss)
    s61_rows = []
    l2_cls = l2_tox.merge(cls_df, left_on=["sd", "c6"], right_on=["ref_dt", "code6"], how="left")
    evil_l2_keys = set(zip(l2_cls.loc[l2_cls["bucket"] == "A_True_Toxic", "dt"], l2_cls.loc[l2_cls["bucket"] == "A_True_Toxic", "c6"]))
    all_l2_tox_keys = set(zip(l2_tox["dt"], l2_tox["c6"]))
    for bk in ("P0", "F_Joint"):
        v2b = ctx["v2_p0"] if bk == "P0" else ctx["v2_fj"]
        v3b = ctx["v3_p0"] if bk == "P0" else ctx["v3_fj"]
        veb = ctx["ve_p0"] if bk == "P0" else ctx["ve_fj"]
        rb, _ = w5c_s61_eval_helper(ctx, bk, v2b, v3b, veb)
        bmap = {r["window"]: (r["nav_120x"], r["casc_120x"]) for r in rb}
        for vname, kset in [("TOX_L2_veto_all", all_l2_tox_keys), ("TOX_L2_veto_true_evil_only", evil_l2_keys)]:
            def _flt(d):
                bad = (d["strategy"] == "20cm_l2_inst") & [((str(r.buy_date)[:10], str(r.code6).zfill(6)) in kset) for r in d.itertuples(index=False)]
                return d[~bad].copy()
            rn, tn = w5c_s61_eval_helper(ctx, bk, _flt(v2b), _flt(v3b), _flt(veb), vname)
            tmap = {x["epoch"]: x for x in tn}
            for r in rn:
                bn, bc = bmap[r["window"]]
                ep = "M2" if r["window"] == "M2_IS" else ("Ext26" if r["window"] == "Ext26" else "M3")
                tr = tmap.get(ep, {})
                s61_rows.append({**r, "group": "tox_l2", "d_nav_120x": round(r["nav_120x"] / bn, 4), "d_casc_120x": round(r["casc_120x"] / bc, 4),
                                 "drop_n": tr.get("drop_n", 0), "add_n": tr.get("add_n", 0), "dropped": tr.get("dropped", ""), "added": tr.get("added", "")})
    return pd.DataFrame(rows), s61_rows


def w5c_s61_eval_helper(ctx, bk, v2, v3, ve, name="00_BASE"):
    import _w5_s61 as s61
    return s61.eval_s61_one(ctx, name, bk, v2, v3, ve)
