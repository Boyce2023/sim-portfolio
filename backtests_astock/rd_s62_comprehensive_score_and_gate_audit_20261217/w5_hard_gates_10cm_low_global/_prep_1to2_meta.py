#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_prep_1to2_meta.py — Cache SFC physical eligibility & notice_bad breakdown for 1to2."""
from __future__ import annotations

import os, pickle, re, sqlite3, sys
from pathlib import Path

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
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RE_TRUE_TOX = re.compile(
    r"(?:减持计划|股东减持|减持股份|减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持"
    r"|立案调查|收到立案|立案告知书|违法违规|行政处罚|退市风险|终止上市"
    r"|问询函|监管函|关注函|警示函|停牌核查|监管工作函|重点监控"
    r"|不存在|不涉及|未筹划|未发现|无应披露|澄清|辟谣)"
)
RE_TRUE_EXC = re.compile(r"(?:回复|回函|撤销|取消|解除|核查意见|风险评估报告|事前认可函)")
RE_IMP_LOSS = re.compile(r"(?:资产减值|商誉减值|信用减值|计提减值|计提资产减值|业绩预亏|业绩预减|业绩预告.*(?:亏|减)|略减|预计.*亏损|亏损)")
RE_LAWSUIT = re.compile(r"(?:诉讼|仲裁)")
RE_PLEDGE = re.compile(r"(?:质押|冻结)")
RE_FXTS = re.compile(r"(?:股票交易风险提示|股票交易异常波动|异常波动|敬请广大投资者注意|风险提示|占比极小)")


def build_notice_subtypes(pairs: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Classify (dt_str, d2_dt, c6) notice_bad hits strictly PIT (< d2_dt 09:25:00)."""
    codes = sorted({c6 for _, _, c6 in pairs})
    min_d = (pd.Timestamp(min(d2 for _, d2, _ in pairs)) - pd.Timedelta(days=95)).strftime("%Y-%m-%d")
    max_ts = f"{max(d2 for _, d2, _ in pairs)} 09:25:00"
    notices: dict[str, list[tuple[str, str]]] = {}
    seen: set[tuple[str, str, str]] = set()
    con = sqlite3.connect(f"file:{SIM / 'data/cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    try:
        for i in range(0, len(codes), 400):
            ch = codes[i : i + 400]
            ph = ",".join("?" * len(ch))
            q = (
                f"SELECT sec_code, pub_datetime_cst, title FROM notices "
                f"WHERE sec_code IN ({ph}) AND pub_datetime_cst >= ? AND pub_datetime_cst <= ?"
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


def classify_pairs(df_sub: pd.DataFrame, dt_col: str, notices: dict[str, list[tuple[str, str]]]) -> pd.DataFrame:
    rows = []
    for r in df_sub.itertuples(index=False):
        d2, c6 = str(getattr(r, dt_col))[:10], str(r.c6).zfill(6)
        lo90 = (pd.Timestamp(d2) - pd.Timedelta(days=90)).strftime("%Y-%m-%d 00:00:00")
        lo4 = (pd.Timestamp(d2) - pd.Timedelta(days=4)).strftime("%Y-%m-%d 00:00:00")
        hi = f"{d2} 09:25:00"
        hits90 = [t for p, t in notices.get(c6, ()) if lo90 <= p < hi]
        hits4 = [t for p, t in notices.get(c6, ()) if lo4 <= p < hi]
        # True toxic: 90d TOX_20_PAT (excl 预亏) or 4d 减持/立案/退市/违规/问询/监管/警示/澄清否定
        c_true = any(
            (RE_TRUE_TOX.search(t) and (not RE_TRUE_EXC.search(t)) and (not re.search(r"不减持|终止减持", t))) for t in hits4
        ) or any(
            (re.search(r"(?:减持计划|股东减持|减持股份|立案调查|收到立案|立案告知书|退市风险|违法违规|行政处罚)", t)
             and (not re.search(r"不减持|终止减持", t))) for t in hits90
        )
        c_imp = any(RE_IMP_LOSS.search(t) for t in hits90)
        c_law = any(RE_LAWSUIT.search(t) for t in hits90)
        c_plg = any(RE_PLEDGE.search(t) for t in hits90)
        c_fx = any(RE_FXTS.search(t) for t in hits90)
        rows.append({
            "d2_dt": d2, "c6": c6,
            "tox_true_evil": bool(c_true),
            "tox_impair_loss": bool(c_imp),
            "tox_lawsuit": bool(c_law),
            "tox_pledge": bool(c_plg),
            "tox_fxts": bool(c_fx),
            "tox_only_accounting": bool((not c_true) and (c_imp or c_law or c_plg)),
            "tox_sample_title": "; ".join((hits4 + hits90)[:2])[:140],
        })
    return pd.DataFrame(rows)


def main() -> None:
    p12 = pickle.load(open(QUAR / "rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_1to2.pkl", "rb"))
    hf, tf = p12["df_h"], p12["df_tf"]
    codes = sorted(set(hf["c6"].astype(str).str.zfill(6)) | set(tf["c6"].astype(str).str.zfill(6)))
    sfc = pq.read_table(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "is_st", "open", "pre_close", "is_yizi", "zt_cnt_20d", "tox_90d", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-10-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)

    d1_cols = ["date", "code6", "is_st", "zt_cnt_20d", "tox_90d", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active"]
    d2_cols = ["date", "code6", "is_st", "is_yizi", "open", "pre_close"]
    m1 = hf[["dt_str", "c6"]].merge(sfc[d1_cols], left_on=["dt_str", "c6"], right_on=["date", "code6"], how="left")
    m2 = hf[["d2_dt", "c6"]].merge(sfc[d2_cols], left_on=["d2_dt", "c6"], right_on=["date", "code6"], how="left")
    # d2_zt_p approx pre_close * 1.10 (10cm); exact check from inv12 price_lookup
    pl = p12["inv12"]["price_lookup"]
    d2_buyable_px = np.zeros(len(hf), dtype=bool)
    for i, (c6, d2) in enumerate(zip(hf["c6"], hf["d2_dt"])):
        v = pl.get((c6, d2))
        if v is not None and v[0] is not None and v[4] is not None:
            d2_buyable_px[i] = (float(v[0]) > 0.0) and (float(v[0]) < float(v[4]) - 0.005)
    dt_g = hf.groupby("d2_dt").agg(bo=("is_buyable_open", "any"), co=("common_ok", "any"), am=("d2_o_pct", "mean"))
    nh_dts = set(dt_g[dt_g["bo"] & (~dt_g["co"]) & (dt_g["am"] < 0)].index)
    pf_dts = set(dt_g[dt_g["bo"] & (~dt_g["co"]) & (dt_g["am"] >= 0)].index)

    nb_h = hf.loc[(hf["f_sp_nbad"] < 0) | (m1["tox_90d"].fillna(0).to_numpy() == 1), ["dt_str", "d2_dt", "c6"]].drop_duplicates(["d2_dt", "c6"])
    m1_t = tf[["sig_date", "c6"]].merge(sfc[d1_cols], left_on=["sig_date", "c6"], right_on=["date", "code6"], how="left")
    m2_t = tf[["dt", "c6"]].merge(sfc[d2_cols], left_on=["dt", "c6"], right_on=["date", "code6"], how="left")
    nb_t = tf.loc[(tf["f_sp_nbad"] < 0) | (m1_t["tox_90d"].fillna(0).to_numpy() == 1), ["sig_date", "dt", "c6"]].drop_duplicates(["dt", "c6"])
    pairs = [(r.dt_str, r.d2_dt, r.c6) for r in nb_h.itertuples(index=False)] + [(r.sig_date, r.dt, r.c6) for r in nb_t.itertuples(index=False)]
    notices = build_notice_subtypes(pairs)
    cls_h = classify_pairs(nb_h, "d2_dt", notices)
    cls_t = classify_pairs(nb_t, "dt", notices)

    d2_px_t = (m2_t["open"].fillna(0).to_numpy(float) > 0.0) & (~m2_t["is_yizi"].astype("boolean").fillna(False).to_numpy(bool))
    out = {
        "d1_is_st": m1["is_st"].astype("boolean").fillna(False).to_numpy(bool),
        "d1_zt20": m1["zt_cnt_20d"].fillna(0).to_numpy(int),
        "d1_tox90_sfc": m1["tox_90d"].fillna(0).to_numpy(int) == 1,
        "d1_reg10_sfc": (m1["reg_risk_10d"].fillna(0).to_numpy() > 0) | (m1["reg_letter_10d"].fillna(0).to_numpy() > 0),
        "d1_zdjk": m1["zdjk_active"].fillna(0).to_numpy() > 0,
        "d2_is_st": m2["is_st"].astype("boolean").fillna(False).to_numpy(bool),
        "d2_is_yizi": m2["is_yizi"].astype("boolean").fillna(False).to_numpy(bool),
        "d2_buyable_px": d2_buyable_px,
        "d2_close": m2["open"].fillna(0).to_numpy(float),
        "nh_dts": nh_dts,
        "pf_dts": pf_dts,
        "cls_h": cls_h,
        "cls_t": cls_t,
        "d2_is_st_tf": m2_t["is_st"].astype("boolean").fillna(False).to_numpy(bool),
        "d2_is_yizi_tf": m2_t["is_yizi"].astype("boolean").fillna(False).to_numpy(bool),
        "d2_buyable_px_tf": d2_px_t,
        "d1_tox90_sfc_tf": m1_t["tox_90d"].fillna(0).to_numpy(int) == 1,
    }
    pickle.dump(out, open(CACHE_DIR / "w5_1to2_meta_cache.pkl", "wb"))
    print(f"[DONE] nh={len(nh_dts)} pf={len(pf_dts)} cls_h={len(cls_h)} true_evil={int(cls_h['tox_true_evil'].sum())} only_acct={int(cls_h['tox_only_accounting'].sum())} cls_t={len(cls_t)}")


if __name__ == "__main__":
    main()
