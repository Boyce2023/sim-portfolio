import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
XQ_DB = ROOT / "sim-portfolio/data/xueqiu_guba_5y_pit.db"
CM_DB = ROOT / "sim-portfolio/data/astock_community_5y_pit.db"


def load_xueqiu_pit_tables() -> dict:
    """Load xueqiu_posts (historical) + live community xueqiu + crawl_progress."""
    con = sqlite3.connect(f"file:{XQ_DB}?mode=ro", uri=True)
    xq1 = pd.read_sql(
        """
        SELECT post_id, symbol AS c6, created_time_str, query_term, d1_date,
               reply_count, retweet_count, fav_count
        FROM xueqiu_posts
        WHERE created_time_str >= '2020-12-01' AND created_time_str <= '2026-11-13 23:59:59'
        """,
        con,
    )
    cp = pd.read_sql(
        "SELECT task_key, count FROM crawl_progress WHERE source='xueqiu' AND status='OK'",
        con,
    )
    con.close()

    xq1["c6"] = xq1["c6"].astype(str).str.zfill(6)
    xq1["dt"] = xq1["created_time_str"].str.slice(0, 10)
    xq1["hhmm"] = xq1["created_time_str"].str.slice(11, 16)
    xq1 = xq1.drop_duplicates(subset=["post_id"]).copy()

    # Per-symbol capture boundaries for eviction-bias diagnostics
    g_sym = xq1.groupby("c6").agg(
        sym_tot=("post_id", "count"),
        sym_min_dt=("dt", "min"),
        sym_max_dt=("dt", "max"),
    )
    g_qt = xq1.groupby(["c6", "query_term"]).agg(
        qt_n=("post_id", "count"),
        qt_min_dt=("dt", "min"),
    ).reset_index()
    # Mark symbol as page-1 capped if any query_term reached >=18 posts
    sym_cap = g_qt.groupby("c6").agg(
        max_qt_n=("qt_n", "max"),
        any_capped=("qt_n", lambda s: int((s >= 18).any())),
    )
    g_sym = g_sym.join(sym_cap)

    crawled_syms = set(cp["task_key"].astype(str).str.slice(0, 6))

    # Live stream from astock_community_5y_pit.db (2026-11-15+ zero eviction)
    con2 = sqlite3.connect(f"file:{CM_DB}?mode=ro", uri=True)
    xq2 = pd.read_sql(
        """
        SELECT post_id, symbol AS c6, pub_datetime_cst AS created_time_str,
               reply_count, retweet_count, like_count AS fav_count, created_at_iso
        FROM community_posts
        WHERE source='xueqiu' AND pub_datetime_cst >= '2026-11-11'
        """,
        con2,
    )
    con2.close()
    xq2["c6"] = xq2["c6"].astype(str).str.zfill(6)
    xq2["dt"] = xq2["created_time_str"].str.slice(0, 10)
    xq2["hhmm"] = xq2["created_time_str"].str.slice(11, 16)
    xq2 = xq2.drop_duplicates(subset=["post_id"]).copy()

    return {"xq1": xq1, "xq2": xq2, "g_sym": g_sym, "crawled_syms": crawled_syms}


def map_posts_to_trade_day(xq: pd.DataFrame, trade_dates: np.ndarray) -> pd.DataFrame:
    """Map each post to strict PIT signal date S (posts in (S-1 09:25, S 23:59] or (S 00:00, S+1 09:25)).
    Returns two keys:
      - sig_dt_close: posts on [prev_close..S 15:00] (intraday before close S)
      - sig_dt_pre0925: posts strictly before S+1 09:25 (i.e. S 09:25 .. S+1 09:25 -> assigned to S)
    """
    td = np.sort(trade_dates.astype(str))
    dt = xq["dt"].to_numpy(dtype=str)
    hhmm = xq["hhmm"].to_numpy(dtype=str)
    # Assign to the trade date S whose NEXT trade day opens strictly AFTER this post:
    # If post is on trade date d before 09:25 -> belongs to previous trade date S (before d 09:25)!
    # If post is on trade date d >= 09:25, or on non-trading day between S and S+1 -> belongs to S!
    pos = np.searchsorted(td, dt, side="right") - 1  # latest td <= dt
    on_td = (pos >= 0) & (td[np.maximum(pos, 0)] == dt)
    before_open = on_td & (hhmm < "09:25")
    sig_pos = np.where(before_open, pos - 1, pos)
    ok = (sig_pos >= 0) & (sig_pos < len(td))
    out = xq.loc[ok, ["c6", "dt", "hhmm", "reply_count", "retweet_count", "fav_count"]].copy()
    out["sig_dt"] = td[sig_pos[ok]]
    out["in_pre15"] = on_td[ok] & (hhmm[ok] >= "09:25") & (hhmm[ok] <= "15:00")
    out["in_overnight"] = ~out["in_pre15"]
    return out
