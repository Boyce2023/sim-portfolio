#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
nofin_gov_ks.py
100% pure non-financial hygiene & corporate governance kill-switch (NOFIN_GOV_ONLY).

Strictly zero accounting, ratio, or price-stability rules.
Checks ONLY:
  1. GOV_IS_ST      : is_st == 1 on signal day T
  2. GOV_REG_HARD   : regulatory probe / detention / administrative penalty / delisting risk warning
                      (60 trading days, cleared by explicit revocation/release notices)
  3. GOV_EXEC_CRIT  : sudden departure or detention of chairman/general_manager/legal-rep/actual-ctrl/core-tech
                      excluding routine term-expiry/retirement/internal-transfer (60 trading days)
  4. GOV_RED_CTRL   : major controlling-shareholder / actual-controller reduction plan
                      cleared upon completion/termination notice (120 trading days)

Causal availability:
  Recomputes pub_datetime_cst strictly from cninfo_notices_5y_pit.db (?mode=ro) and
  pit_reg_tox_notices_5y_complete.parquet:
  pub_date (if trading day and time < 09:20:00) -> same trading day; otherwise next trading day.
  Signal at T close uses avail_date <= T; hold check at T-1 uses avail_date <= T-1.
  Note: cninfo_notices_5y_pit.db has 75x denser notice coverage starting 2025+; Monday live check
  reads the latest DB state up to signal time.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
REG_TOX_PARQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"

# Pure non-financial corporate governance regexes
RE_REG_HARD = re.compile(
    r"立案调查|立案告知|被证监会立案|重大违法强制退市|退市风险警示|实施退市风险|终止上市|"
    r"行政处罚事先告知|行政处罚决定|市场禁入|公开谴责|公开认定|责令改正|移送公安|涉嫌犯罪|"
    r"被采取留置|实施留置|立案侦查|刑事强制措施|逮捕|刑事拘留"
)
RE_REG_CLEAR = re.compile(r"撤销退市风险警示|解除留置|立案调查结案|撤回实施退市风险|撤销其他风险警示")

RE_EXEC_ROLE = re.compile(r"董事长|副董事长|总经理|总裁|法定代表人|实际控制人|核心技术人员|董秘")
RE_EXEC_ACT = re.compile(r"辞职|辞任|离职|解聘|罢免|免职|被留置|失联")
RE_EXEC_EXCL = re.compile(r"届满|换届|退休|到龄|工作调动|工作调整|不再兼任|内部职务调整|补选|增补|选举")

RE_RED_PLAN = re.compile(r"减持计划|预披露.{0,8}减持|拟减持|集中竞价减持计划|大宗交易减持计划")
RE_RED_CTRL = re.compile(r"控股股东|实际控制人|第一大股东|一致行动人|董事长|总经理")
RE_RED_DONE = re.compile(r"减持计划.{0,12}(?:完成|届满|实施完毕|终止|提前终止)|未实施减持|终止减持")
RE_RED_EXCL = re.compile(r"承诺不减持|自愿不减持|不减持承诺|增持计划|回购")


def recompute_avail_trade_idx(pub_dt_series: pd.Series, cal_dates: np.ndarray) -> np.ndarray:
    """Strictly causal availability index: pub_date if trading day and < 09:20:00, else next trading day."""
    s = pub_dt_series.astype(str)
    d_str = s.str.slice(0, 10).to_numpy("<U10")
    t_str = np.where(s.str.len() >= 19, s.str.slice(11, 19), "23:59:59")
    T = len(cal_dates)
    idx_left = np.searchsorted(cal_dates, d_str, side="left")
    on_cal = (idx_left < T) & (cal_dates[np.minimum(idx_left, max(T - 1, 0))] == d_str)
    is_pre = on_cal & (t_str < "09:20:00")
    idx_right = np.searchsorted(cal_dates, d_str, side="right")
    ai = np.where(is_pre, idx_left, idx_right).astype(np.int32)
    return ai


def load_governance_notices(cutoff_date: str | None = None) -> pd.DataFrame:
    """Load pure governance notices from SQLite (?mode=ro) and complete regulatory parquet strictly <= cutoff_date."""
    frames = []
    if CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
        try:
            q = "SELECT sec_code, pub_datetime_cst, title, ann_type FROM notices"
            if cutoff_date:
                q += " WHERE substr(pub_datetime_cst, 1, 10) <= ?"
                df_db = pd.read_sql_query(q, con, params=(cutoff_date,))
            else:
                df_db = pd.read_sql_query(q, con)
            frames.append(df_db)
        finally:
            con.close()

    if REG_TOX_PARQ.exists():
        rt = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
        rt["ann_type"] = "REG_TOX"
        if cutoff_date:
            rt = rt[rt["pub_datetime_cst"].astype(str).str.slice(0, 10) <= cutoff_date]
        frames.append(rt)

    if not frames:
        return pd.DataFrame(columns=["code", "pub_datetime_cst", "title", "tag"])

    df = pd.concat(frames, ignore_index=True)
    df["code"] = df["sec_code"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
    df["pub_datetime_cst"] = df["pub_datetime_cst"].astype(str)
    df["title"] = df["title"].astype(str)
    if cutoff_date:
        df = df[df["pub_datetime_cst"].str.slice(0, 10) <= cutoff_date]
    df = df[df["code"].str.len() == 6].drop_duplicates(subset=["code", "pub_datetime_cst", "title"]).reset_index(drop=True)

    titles = df["title"]
    is_reg = titles.str.contains(RE_REG_HARD, na=False) & ~titles.str.contains(RE_REG_CLEAR, na=False)
    is_reg_clr = titles.str.contains(RE_REG_CLEAR, na=False)
    is_exec = (
        titles.str.contains(RE_EXEC_ROLE, na=False)
        & titles.str.contains(RE_EXEC_ACT, na=False)
        & ~titles.str.contains(RE_EXEC_EXCL, na=False)
    )
    is_red = (
        titles.str.contains(RE_RED_PLAN, na=False)
        & titles.str.contains(RE_RED_CTRL, na=False)
        & ~titles.str.contains(RE_RED_DONE, na=False)
        & ~titles.str.contains(RE_RED_EXCL, na=False)
    )
    is_red_clr = titles.str.contains(RE_RED_DONE, na=False)

    keep = is_reg | is_reg_clr | is_exec | is_red | is_red_clr
    sub = df.loc[keep, ["code", "pub_datetime_cst", "title"]].copy()
    tags = np.full(len(sub), "", dtype=object)
    ir = is_reg.loc[keep].to_numpy()
    irc = is_reg_clr.loc[keep].to_numpy()
    ie = is_exec.loc[keep].to_numpy()
    ird = is_red.loc[keep].to_numpy()
    irdc = is_red_clr.loc[keep].to_numpy()

    rows = []
    for code, pdt, ttl, r1, r1c, r2, r3, r3c in zip(
        sub["code"].to_numpy(), sub["pub_datetime_cst"].to_numpy(), sub["title"].to_numpy(),
        ir, irc, ie, ird, irdc
    ):
        if r1:
            rows.append((code, pdt, ttl, "GOV_REG_HARD"))
        if r1c:
            rows.append((code, pdt, ttl, "CLEAR_REG_HARD"))
        if r2:
            rows.append((code, pdt, ttl, "GOV_EXEC_CRIT"))
        if r3:
            rows.append((code, pdt, ttl, "GOV_RED_CTRL"))
        if r3c:
            rows.append((code, pdt, ttl, "CLEAR_RED_CTRL"))
    return pd.DataFrame(rows, columns=["code", "pub_datetime_cst", "title", "tag"])


def build_nofin_gov_mask(
    cal_dates: np.ndarray,
    codes: np.ndarray,
    is_st_mat: np.ndarray,
    cutoff_date: str | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Build dense (T, N) bool array `gov_block` (True = blocked for entry AND exit trigger while held)
    strictly causal <= cutoff_date, plus compact per-stock event map for Monday explanations.
    """
    T, N = len(cal_dates), len(codes)
    code_to_j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    notices = load_governance_notices(cutoff_date=cutoff_date)

    # Active windows: REG_HARD 60d, EXEC_CRIT 60d, RED_CTRL 120d
    reg_mat = np.zeros((T, N), dtype=bool)
    exec_mat = np.zeros((T, N), dtype=bool)
    red_mat = np.zeros((T, N), dtype=bool)
    recent_titles: dict[tuple[int, str], list[tuple[int, str]]] = {}

    if not notices.empty:
        notices["ai"] = recompute_avail_trade_idx(notices["pub_datetime_cst"], cal_dates)
        notices["j"] = notices["code"].map(code_to_j).fillna(-1).astype(np.int32)
        notices = notices[(notices["j"] >= 0) & (notices["ai"] < T)].sort_values(["j", "ai", "pub_datetime_cst"])

        for j, grp in notices.groupby("j", sort=False):
            j_int = int(j)
            reg_end = -1
            exec_end = -1
            red_end = -1
            for r in grp.itertuples(index=False):
                ai = int(r.ai)
                tg = str(r.tag)
                if tg == "GOV_REG_HARD":
                    reg_end = max(reg_end, min(T - 1, ai + 59))
                    reg_mat[ai : reg_end + 1, j_int] = True
                    recent_titles.setdefault((j_int, tg), []).append((ai, str(r.pub_datetime_cst)[:16] + " " + str(r.title)[:60]))
                elif tg == "CLEAR_REG_HARD":
                    if ai <= reg_end:
                        reg_mat[ai : reg_end + 1, j_int] = False
                        reg_end = ai - 1
                elif tg == "GOV_EXEC_CRIT":
                    exec_end = max(exec_end, min(T - 1, ai + 59))
                    exec_mat[ai : exec_end + 1, j_int] = True
                    recent_titles.setdefault((j_int, tg), []).append((ai, str(r.pub_datetime_cst)[:16] + " " + str(r.title)[:60]))
                elif tg == "GOV_RED_CTRL":
                    red_end = max(red_end, min(T - 1, ai + 119))
                    red_mat[ai : red_end + 1, j_int] = True
                    recent_titles.setdefault((j_int, tg), []).append((ai, str(r.pub_datetime_cst)[:16] + " " + str(r.title)[:60]))
                elif tg == "CLEAR_RED_CTRL":
                    if ai <= red_end:
                        red_mat[ai : red_end + 1, j_int] = False
                        red_end = ai - 1

    st_bool = np.asarray(is_st_mat, dtype=bool)
    gov_block = st_bool | reg_mat | exec_mat | red_mat
    meta = {
        "notices_total": int(len(notices)),
        "coverage_note": "cninfo_notices_5y_pit.db has 75x denser notice coverage from 2025 onward; pre-2025 uses reg_tox + sparse notices.",
        "reg_hits_days": int(reg_mat.sum()),
        "exec_hits_days": int(exec_mat.sum()),
        "red_hits_days": int(red_mat.sum()),
        "st_hits_days": int(st_bool.sum()),
        "reg_mat": reg_mat,
        "exec_mat": exec_mat,
        "red_mat": red_mat,
        "recent_titles": recent_titles,
    }
    return gov_block, meta
