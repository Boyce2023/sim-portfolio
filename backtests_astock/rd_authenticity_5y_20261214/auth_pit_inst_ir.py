#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Family C (Broker/Fund/Survey) & Family D (Notices/IR Q&A) strictly PIT builders."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from auth_pit_common import (
    BROKER_PQ,
    FUND_PQ,
    IR_QA_DB,
    NOTICES_DB,
    SURVEY_PQ,
    TOX_NOTICES_PQ,
    get_plate_keywords,
    sqlite_ro,
)

NEG_GUARD_RX = re.compile(r"(未|尚未|暂未|没有|并不|不再|取消|终止|未能|难以|尚不具备|暂不)")
IR_POS_RX = re.compile(
    r"(批量出货|批量供货|批量交付|量产交付|正式量产|规模化供货|大批量生产|商业化放量|"
    r"取得定点|获得定点|已定点|定点通知书|中标通知书|认证通过|通过认证|通过.{0,10}验证|"
    r"进入.{0,12}供应链|大客户导入|正式投产|产能爬坡|通过验收|供货|量产|定点|中标)"
)
IR_NEG_RX = re.compile(
    r"(尚未形成.{0,10}(?:收入|营收|规模)|暂未形成.{0,10}(?:收入|销售)|未形成.{0,10}(?:收入|营收|销售)|"
    r"暂无.{0,6}规模.{0,4}订单|未直接供货|暂未直接|无直接合作|不涉及.{0,10}业务|暂无相关业务|"
    r"暂未涉及|未合作|无业务|尚处起步|尚处于研发|技术储备阶段|距离量产尚需|对.{0,12}(?:业绩|收入)影响较小)"
)
NOT_ABN_RX = re.compile(r"(异常波动|异动|澄清|风险提示)")
NOT_TOX_RX = re.compile(r"(立案|处罚|问询函|关注函|警示函|退市风险|终止上市|违约|诉讼)")


def _cal_days_arr(dates: list[str]) -> np.ndarray:
    return pd.to_datetime(dates).to_numpy("datetime64[D]").astype(np.int64)


def compute_family_c(
    ctx: dict[str, Any], prim_pid: np.ndarray, plates: list[str], cutoff: str
) -> dict[str, np.ndarray]:
    """Compute strictly < date Broker Reports, Fund Holdings, and Institutional Surveys."""
    ext_dates = ctx["ext_dates"]
    T_ext, N, i21 = ctx["T_ext"], ctx["N"], ctx["i21"]
    c2j, st, sj = ctx["c2j"], ctx["st"], ctx["sj"]
    sfc = ctx["sfc"]
    ext_cal = _cal_days_arr(ext_dates)

    # 1) Broker reports (strictly publish_date < date[t], trailing 180 calendar days)
    br = pd.read_parquet(BROKER_PQ, columns=["publish_date", "code", "title", "org_name"])
    br["pdate"] = br["publish_date"].astype(str).str[:10]
    br = br[(br["pdate"] >= "2020-06-01") & (br["pdate"] < cutoff)].copy()
    br["j"] = br["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    br = br[br["j"] >= 0].copy()
    br["pday"] = _cal_days_arr(br["pdate"].tolist())
    br["title"] = br["title"].fillna("").astype(str)
    br["org"] = br["org_name"].fillna("").astype(str)

    plate_kw_map = {pid: get_plate_keywords(p) for pid, p in enumerate(plates)}
    br_cnt_180 = np.zeros((T_ext, N), dtype=np.int16)
    br_org_180 = np.zeros((T_ext, N), dtype=np.int16)
    br_hit_180 = np.zeros((T_ext, N), dtype=np.int8)

    for j_val, grp in br.groupby("j", sort=False):
        j_int = int(j_val)
        grp_s = grp.sort_values("pday")
        pdays = grp_s["pday"].to_numpy(np.int64)
        orgs = grp_s["org"].tolist()
        titles = grp_s["title"].tolist()
        n_r = len(pdays)
        lo, hi = 0, 0
        for t in range(i21, T_ext):
            dt_d = int(ext_cal[t])
            while hi < n_r and pdays[hi] < dt_d:
                hi += 1
            while lo < hi and pdays[lo] < dt_d - 180:
                lo += 1
            if hi <= lo:
                continue
            br_cnt_180[t, j_int] = min(32767, hi - lo)
            br_org_180[t, j_int] = len(set(orgs[lo:hi]))
            pid_v = int(prim_pid[t, j_int])
            if pid_v >= 0:
                kws = plate_kw_map[pid_v]
                if any(kw in ti for ti in titles[lo:hi] for kw in kws):
                    br_hit_180[t, j_int] = 1


    # 2) Fund holdings (strictly pit_avail_date < date[t], built directly from a_fund_holdings_pit)
    fh = pd.read_parquet(FUND_PQ, columns=["code", "report_date", "pit_avail_date", "fund_cnt", "hold_pct_float"])
    fh["pdate"] = fh["pit_avail_date"].astype(str).str[:10]
    fh = fh[fh["pdate"] < cutoff].copy()
    fh["j"] = fh["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    fh = fh[fh["j"] >= 0].copy()
    fh["rdate"] = fh["report_date"].astype(str).str[:10]
    fh = fh.sort_values(["j", "pdate", "rdate"])
    d_arr = np.array(ext_dates, dtype="<U10")

    fund_cnt_mat = np.zeros((T_ext, N), dtype=np.int16)
    fund_pct_mat = np.zeros((T_ext, N), dtype=np.float32)
    for j_val, grp in fh.groupby("j", sort=False):
        j_int = int(j_val)
        tas = np.searchsorted(d_arr, grp["pdate"].to_numpy("<U10"), side="right")
        fc_v = grp["fund_cnt"].fillna(0).to_numpy(np.int32)
        fp_v = grp["hold_pct_float"].fillna(0.0).to_numpy(np.float32)
        # Keep latest report per t_avail
        pts: list[tuple[int, int, float]] = []
        for ta_i, fc_i, fp_i in zip(tas, fc_v, fp_v):
            if ta_i < T_ext:
                if pts and pts[-1][0] == int(ta_i):
                    pts[-1] = (int(ta_i), int(fc_i), float(fp_i))
                else:
                    pts.append((int(ta_i), int(fc_i), float(fp_i)))
        for idx_p, (t0, fc_i, fp_i) in enumerate(pts):
            t1 = pts[idx_p + 1][0] if idx_p + 1 < len(pts) else T_ext
            lo_t = max(i21, t0)
            if lo_t < t1:
                fund_cnt_mat[lo_t:t1, j_int] = min(32767, max(0, fc_i))
                fund_pct_mat[lo_t:t1, j_int] = max(0.0, fp_i)

    # 3) Institutional surveys (strictly pit_avail_date < date[t], trailing 180 calendar days)
    sv = pd.read_parquet(SURVEY_PQ, columns=["code6", "pit_avail_date", "org_cnt"])
    sv["pdate"] = sv["pit_avail_date"].astype(str).str[:10]
    sv = sv[(sv["pdate"] >= "2020-06-01") & (sv["pdate"] < cutoff)].copy()
    sv["j"] = sv["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    sv = sv[sv["j"] >= 0].copy()
    sv["pday"] = _cal_days_arr(sv["pdate"].tolist())
    sv["org_cnt"] = sv["org_cnt"].fillna(0).to_numpy(np.int32)

    sv_cnt_180 = np.zeros((T_ext, N), dtype=np.int16)
    sv_org_180 = np.zeros((T_ext, N), dtype=np.int32)
    for j_val, grp in sv.groupby("j", sort=False):
        j_int = int(j_val)
        grp_s = grp.sort_values("pday")
        pdays = grp_s["pday"].to_numpy(np.int64)
        orgs = grp_s["org_cnt"].to_numpy(np.int32)
        n_r = len(pdays)
        lo, hi = 0, 0
        for t in range(i21, T_ext):
            dt_d = int(ext_cal[t])
            while hi < n_r and pdays[hi] < dt_d:
                hi += 1
            while lo < hi and pdays[lo] < dt_d - 180:
                lo += 1
            if hi > lo:
                sv_cnt_180[t, j_int] = min(32767, hi - lo)
                sv_org_180[t, j_int] = int(orgs[lo:hi].sum())

    return {
        "broker_rpt_cnt_180d": br_cnt_180[st, sj],
        "broker_org_cnt_180d": br_org_180[st, sj],
        "broker_hit_theme_180d": br_hit_180[st, sj],
        "fund_cnt_pit": fund_cnt_mat[st, sj],
        "fund_hold_pct_pit": fund_pct_mat[st, sj],
        "inst_survey_cnt_180d": sv_cnt_180[st, sj],
        "inst_survey_org_180d": sv_org_180[st, sj],
    }


def _pub_dt_to_avail_cal(pub_dt: str) -> int:
    s = str(pub_dt or "").strip()
    d_str = s[:10]
    t_str = s[11:19] if len(s) >= 19 else "00:00:00"
    d_int = int(pd.Timestamp(d_str).to_datetime64().astype("datetime64[D]").astype(np.int64))
    return d_int if t_str <= "09:25:00" else d_int + 1


def compute_family_d(ctx: dict[str, Any], cutoff: str) -> dict[str, np.ndarray]:
    """Compute strictly <= buy_date 09:25:00 cold-water notices & IR Q&A positive/negative verification."""
    ext_dates = ctx["ext_dates"]
    T_ext, N, i21 = ctx["T_ext"], ctx["N"], ctx["i21"]
    c2j, st, sj = ctx["c2j"], ctx["st"], ctx["sj"]
    ext_cal = _cal_days_arr(ext_dates)
    dt_cut = f"{cutoff} 09:25:00"

    # 1) Union of cninfo_notices_5y_pit.db + pit_reg_tox_notices_5y_complete.parquet (dedup by (j, pub_date, title))
    abn_events: list[list[int]] = [[] for _ in range(N)]
    tox_events: list[list[int]] = [[] for _ in range(N)]
    seen_not: set[tuple[int, str, str]] = set()

    def _add_notice(c6_raw: str, pdt: str, title: str) -> None:
        j = c2j.get(str(c6_raw).zfill(6))
        if j is None:
            return
        ti = str(title or "").strip()
        is_abn = bool(NOT_ABN_RX.search(ti))
        is_tox = bool(NOT_TOX_RX.search(ti))
        if not (is_abn or is_tox):
            return
        key = (j, str(pdt)[:10], ti[:60])
        if key in seen_not:
            return
        seen_not.add(key)
        av = _pub_dt_to_avail_cal(pdt)
        if is_abn:
            abn_events[j].append(av)
        if is_tox:
            tox_events[j].append(av)

    con_n = sqlite_ro(NOTICES_DB)
    cur_n = con_n.execute(
        "SELECT sec_code, pub_datetime_cst, title FROM notices WHERE pub_datetime_cst <= ? AND pub_datetime_cst >= '2020-09-01'",
        (dt_cut,),
    )
    while True:
        rows = cur_n.fetchmany(30000)
        if not rows:
            break
        for c6, pdt, ti in rows:
            _add_notice(c6, pdt, ti)
    con_n.close()

    tx = pd.read_parquet(TOX_NOTICES_PQ, columns=["sec_code", "pub_datetime_cst", "title"])
    tx["pdt"] = tx["pub_datetime_cst"].astype(str)
    tx = tx[tx["pdt"] <= dt_cut]
    for r in tx.itertuples(index=False):
        _add_notice(r.sec_code, r.pdt, r.title)
    del tx, seen_not

    def _rolling_ev_count(ev_lists: list[list[int]], win_days: int) -> np.ndarray:
        mat = np.zeros((T_ext, N), dtype=np.int16)
        for j, lst in enumerate(ev_lists):
            if not lst:
                continue
            arr = np.sort(np.array(lst, dtype=np.int64))
            n_r = len(arr)
            lo, hi = 0, 0
            for t in range(i21, T_ext):
                dt_d = int(ext_cal[t])
                while hi < n_r and arr[hi] <= dt_d:
                    hi += 1
                while lo < hi and arr[lo] < dt_d - win_days:
                    lo += 1
                if hi > lo:
                    mat[t, j] = min(32767, hi - lo)
        return mat

    not_abn_90 = _rolling_ev_count(abn_events, 90)
    not_tox_90 = _rolling_ev_count(tox_events, 90)

    # 2) CNINFO IR Q&A full text scan (strictly <= buy_date 09:25:00)
    ir_evs: list[list[tuple[int, float, float]]] = [[] for _ in range(N)]
    con_ir = sqlite_ro(IR_QA_DB)
    cur_ir = con_ir.execute(
        "SELECT sec_code, pub_datetime_cst, title, full_text FROM ir_qa WHERE fetch_status='DONE' AND pub_datetime_cst <= ?",
        (dt_cut,),
    )
    while True:
        rows = cur_ir.fetchmany(2500)
        if not rows:
            break
        for c6, pdt, ti, ft in rows:
            j = c2j.get(str(c6).zfill(6))
            if j is None:
                continue
            txt = f"{ti or ''}\n{ft or ''}"
            pos_sc = 0.0
            neg_sc = 0.0
            for m in IR_POS_RX.finditer(txt):
                ctx_s = txt[max(0, m.start() - 12) : min(len(txt), m.end() + 8)]
                if NEG_GUARD_RX.search(ctx_s):
                    neg_sc += 1.0
                else:
                    pos_sc += 1.0
            neg_hits = IR_NEG_RX.findall(txt)
            if neg_hits:
                neg_sc += float(len(neg_hits))
            if pos_sc > 0.0 or neg_sc > 0.0:
                ir_evs[j].append((_pub_dt_to_avail_cal(pdt), min(pos_sc, 5.0), min(neg_sc, 5.0)))
    con_ir.close()

    ir_pos_180 = np.zeros((T_ext, N), dtype=np.float32)
    ir_neg_180 = np.zeros((T_ext, N), dtype=np.float32)
    ir_neg_90 = np.zeros((T_ext, N), dtype=np.float32)
    for j, lst in enumerate(ir_evs):
        if not lst:
            continue
        lst.sort(key=lambda x: x[0])
        avs = [x[0] for x in lst]
        ps = [x[1] for x in lst]
        ns = [x[2] for x in lst]
        n_r = len(avs)
        lo180 = lo90 = hi = 0
        s_p180 = s_n180 = s_n90 = 0.0
        for t in range(i21, T_ext):
            dt_d = int(ext_cal[t])
            while hi < n_r and avs[hi] <= dt_d:
                s_p180 += ps[hi]
                s_n180 += ns[hi]
                s_n90 += ns[hi]
                hi += 1
            while lo180 < hi and avs[lo180] < dt_d - 180:
                s_p180 -= ps[lo180]
                s_n180 -= ns[lo180]
                lo180 += 1
            while lo90 < hi and avs[lo90] < dt_d - 90:
                s_n90 -= ns[lo90]
                lo90 += 1
            if hi > lo180:
                ir_pos_180[t, j] = max(0.0, s_p180)
                ir_neg_180[t, j] = max(0.0, s_n180)
            if hi > lo90:
                ir_neg_90[t, j] = max(0.0, s_n90)

    return {
        "notice_abn_clarify_90d": not_abn_90[st, sj],
        "notice_toxic_90d": not_tox_90[st, sj],
        "ir_pos_supply_180d": ir_pos_180[st, sj],
        "ir_neg_coldwater_180d": ir_neg_180[st, sj],
        "ir_neg_coldwater_90d": ir_neg_90[st, sj],
        "ir_net_verify_180d": (ir_pos_180[st, sj] - ir_neg_180[st, sj]).astype(np.float32),
    }
