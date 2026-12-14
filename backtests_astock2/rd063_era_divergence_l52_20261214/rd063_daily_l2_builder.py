import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
from pathlib import Path
import re
from typing import Any
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
MM_DIR = DATA_DIR / "mainline_master"
FS_DIR = DATA_DIR / "feature_store"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
if str(L50_DIR) not in sys.path:
    sys.path.insert(0, str(L50_DIR))

import l50_px_builder as pb  # noqa: E402

FORBIDDEN_RE = re.compile(r"(?:^|_)(?:pe|pb|ps|pcf|roe|roa|eps|revenue|profit|fund_cnt_qoq|fwd_ew|fwd_oc|fwd_zt)(?:_|$)")


def _assert_clean(df: pd.DataFrame, name: str) -> None:
    if "code6" in df.columns:
        c = df["code6"].astype(str).str.strip()
        assert not c.str.endswith(".BJ").any(), f"BJ leak in {name}"
        assert not c.str.startswith(("4", "8", "92")).any(), f"BJ code6 leak in {name}"
    bad = [col for col in df.columns if FORBIDDEN_RE.search(col.lower())]
    assert not bad, f"Forbidden cols in {name}: {bad}"


def _load_slow_l2_prior(cutoff: str) -> pd.DataFrame:
    """Compute strictly expanding PIT slow L2 leadership prior within each L1 up to as_of_date <= cutoff."""
    w = pd.read_parquet(
        MM_DIR / "mainline_wave_regime_pit.parquet",
        columns=["as_of_date", "level", "l1_id", "track_id", "ret_1m", "ex_ret_vs_l1_1m", "rank_within_l1"],
        filters=[("as_of_date", "<=", cutoff)],
    )
    w["as_of_date"] = w["as_of_date"].astype(str).str[:10]
    w = w[w["as_of_date"] <= cutoff].sort_values(["as_of_date", "track_id"], kind="mergesort")
    w1 = w[w["level"] == "L1"][["as_of_date", "l1_id", "ret_1m"]].rename(columns={"ret_1m": "l1_ret_1m"})
    w2 = w[w["level"] == "L2"].merge(w1, on=["as_of_date", "l1_id"], how="left")
    is_up = (w2["l1_ret_1m"] > 0.0).astype(np.float64)
    is_lead = ((w2["l1_ret_1m"] > 0.0) & (w2["rank_within_l1"] == 1)).astype(np.float64)
    up_ex = np.where(w2["l1_ret_1m"] > 0.0, pd.to_numeric(w2["ex_ret_vs_l1_1m"], errors="coerce").fillna(0.0), 0.0)
    w2["_up"] = is_up
    w2["_ld"] = is_lead
    w2["_ex"] = up_ex
    g = w2.groupby("track_id", sort=False)
    n_up = g["_up"].cumsum().to_numpy(np.float64)
    n_ld = g["_ld"].cumsum().to_numpy(np.float64)
    s_ex = g["_ex"].cumsum().to_numpy(np.float64)
    w2["l2_prior_n_upm"] = n_up.astype(np.float32)
    w2["l2_prior_lead_sh"] = ((n_ld + 0.5) / (n_up + 1.5)).astype(np.float32)
    w2["l2_prior_upm_ex"] = (s_ex / (n_up + 3.0)).astype(np.float32)
    mx = w2.groupby(["as_of_date", "l1_id"])["l2_prior_lead_sh"].transform("max").to_numpy(np.float32)
    w2["l2_prior_is_core"] = ((w2["l2_prior_n_upm"] >= 2.0) & (w2["l2_prior_lead_sh"] >= mx - 1e-6)).astype(np.float32)
    return w2[["as_of_date", "track_id", "l2_prior_n_upm", "l2_prior_lead_sh", "l2_prior_upm_ex", "l2_prior_is_core"]].rename(
        columns={"track_id": "ml1_l2_id"}
    )


def load_pit_membership(cutoff: str) -> pd.DataFrame:
    """Load stock_ml_rank==1 (and rank2 meta + slow L2 prior) from all_a_mainline_pit_5y strictly <= cutoff."""
    cols = [
        "as_of_date", "code6", "l1_id", "l1_name", "l2_id", "l2_name",
        "core_tier", "total_score", "chain_score", "tape_score", "debunk_penalty",
        "dragon_decouple_flag", "pure_tape_discovery_flag", "rank_in_l1", "rank_in_l2",
        "pct_rank_in_l1", "stock_ml_rank", "shift_vs_3m", "shift_vs_1y",
    ]
    pit = pd.read_parquet(MM_DIR / "all_a_mainline_pit_5y.parquet", columns=cols, filters=[("as_of_date", "<=", cutoff)])
    pit["as_of_date"] = pit["as_of_date"].astype(str).str[:10]
    pit["code6"] = pit["code6"].astype(str).str.zfill(6)
    pit = pit[pit["as_of_date"] <= cutoff].copy()
    _assert_clean(pit, "all_a_mainline_pit_5y")

    l2_max = pit.groupby(["as_of_date", "l2_id"])["rank_in_l2"].transform("max").astype(np.float64)
    pit["pct_rank_in_l2"] = (l2_max - pit["rank_in_l2"].astype(np.float64) + 1.0) / np.maximum(l2_max, 1.0)
    pit2 = pit[pit["stock_ml_rank"] == 2][["as_of_date", "code6", "l2_id", "core_tier", "total_score"]].rename(
        columns={"l2_id": "ml2_l2_id", "core_tier": "ml2_core_tier", "total_score": "ml2_total_score"}
    ).drop_duplicates(["as_of_date", "code6"])

    pit1 = pit[pit["stock_ml_rank"] == 1].drop(columns=["stock_ml_rank"]).copy()
    pit1 = pit1.rename(columns={"l1_id": "ml1_l1_id", "l2_id": "ml1_l2_id", "l2_name": "ml1_l2_name"})
    pit1 = pit1.merge(pit2, on=["as_of_date", "code6"], how="left")
    pit1 = pit1.merge(_load_slow_l2_prior(cutoff), on=["as_of_date", "ml1_l2_id"], how="left")
    pit1["has_multi_ml"] = pit1["ml2_l2_id"].notna().astype(np.int8)
    pit1["as_of_dt"] = pd.to_datetime(pit1["as_of_date"])
    return pit1.sort_values(["as_of_dt", "code6"], kind="mergesort").reset_index(drop=True)


def _load_2020_warmup(px: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load 2020-10-01..2020-12-31 causal warmup (ht, ac_ff, amt_yi) aligned to px['t2m']."""
    N = int(px["N"])
    t2j = px["t2m"]
    t_lo, t_hi = pd.Timestamp("2020-10-01"), pd.Timestamp("2020-12-31")
    dts_s: set[str] = set()
    for pq_p in (DATA_DIR / "cn_hk_price_db/a_daily.parquet", DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"):
        if not pq_p.exists():
            continue
        d_col = pd.read_parquet(pq_p, columns=["date"], filters=[("date", ">=", t_lo), ("date", "<=", t_hi)])["date"]
        if not d_col.empty:
            dts_s.update(pd.to_datetime(d_col).dt.strftime("%Y-%m-%d").unique().tolist())
    pre_dts = sorted(dts_s)
    Tp = len(pre_dts)
    pd2i = {d: i for i, d in enumerate(pre_dts)}
    p_ht = np.zeros((Tp, N), dtype=bool)
    p_ac = np.full((Tp, N), np.nan, dtype=np.float32)
    p_amt = np.zeros((Tp, N), dtype=np.float32)
    for pq_p in (DATA_DIR / "cn_hk_price_db/a_daily.parquet", DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"):
        if not pq_p.exists():
            continue
        b = pd.read_parquet(
            pq_p, columns=["date", "ticker", "close", "adj_close", "volume", "amount"],
            filters=[("date", ">=", t_lo), ("date", "<=", t_hi)],
        )
        if b.empty:
            continue
        jj = b["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
        ti = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d").map(pd2i).fillna(-1).to_numpy(np.int32)
        cl = b["close"].to_numpy(np.float32)
        ac = b["adj_close"].to_numpy(np.float32)
        vl = b["volume"].to_numpy(np.float32)
        ac_u = np.where(np.isfinite(ac) & (ac > 0), ac, cl)
        ok = (jj >= 0) & (ti >= 0) & np.isfinite(cl) & (cl > 0) & np.isfinite(vl) & (vl > 0) & np.isfinite(ac_u) & (ac_u > 0)
        if ok.any():
            ti_p, jj_p = ti[ok], jj[ok]
            p_ht[ti_p, jj_p] = True
            p_ac[ti_p, jj_p] = ac_u[ok].astype(np.float32)
            p_amt[ti_p, jj_p] = np.nan_to_num(b["amount"].to_numpy(np.float32)[ok], 0.0) / 1e8
    return p_ht, p_ac, p_amt


def _build_stock_daily_mats(px: dict[str, Any]) -> dict[str, np.ndarray]:
    """Build causal trading-day stock matrices (T, N) for r1, r5, r20, gt_ma20."""
    T, N = int(px["T"]), int(px["N"])
    p_ht, p_ac, _ = _load_2020_warmup(px)
    Tp = len(p_ht)
    ht_all = np.concatenate([p_ht, px["ht"]], axis=0)
    ac_all = np.concatenate([p_ac, px["ac_ff"]], axis=0)
    del p_ht, p_ac

    r1_m = np.full((T, N), np.nan, dtype=np.float32)
    r5_m = np.full((T, N), np.nan, dtype=np.float32)
    r20_m = np.full((T, N), np.nan, dtype=np.float32)
    gt20_m = np.full((T, N), np.nan, dtype=np.float32)

    for j in range(N):
        tr = np.flatnonzero(ht_all[:, j])
        if len(tr) < 2:
            continue
        acs = ac_all[tr, j].astype(np.float64)
        idx = np.arange(len(acs))
        cs = np.concatenate(([0.0], np.cumsum(acs)))
        ma20 = (cs[idx + 1] - cs[np.maximum(0, idx - 19)]) / np.minimum(idx + 1, 20)

        keep = tr >= Tp
        if not keep.any():
            continue
        tk = tr[keep] - Tp
        ki = idx[keep]

        ok1 = ki >= 1
        if ok1.any():
            k1 = ki[ok1]
            r1_m[tk[ok1], j] = (acs[k1] / np.maximum(acs[k1 - 1], 1e-6) - 1.0).astype(np.float32)
        ok5 = ki >= 5
        if ok5.any():
            k5 = ki[ok5]
            r5_m[tk[ok5], j] = (acs[k5] / np.maximum(acs[k5 - 5], 1e-6) - 1.0).astype(np.float32)
        ok20 = ki >= 20
        if ok20.any():
            k20 = ki[ok20]
            r20_m[tk[ok20], j] = (acs[k20] / np.maximum(acs[k20 - 20], 1e-6) - 1.0).astype(np.float32)
        okm = ki >= 19
        if okm.any():
            km = ki[okm]
            gt20_m[tk[okm], j] = (acs[km] > ma20[km]).astype(np.float32)

    del ht_all, ac_all
    gc.collect()
    return {"r1": r1_m, "r5": r5_m, "r20": r20_m, "gt_ma20": gt20_m}


def _group_pct_rank(vals: np.ndarray, grps: np.ndarray) -> np.ndarray:
    """Tie-aware fractional rank in (0, 1) within each integer group (nan -> nan)."""
    out = np.full(len(vals), np.nan, dtype=np.float32)
    ok = np.isfinite(vals) & (grps >= 0)
    if not ok.any():
        return out
    idx = np.flatnonzero(ok)
    v, g = vals[idx].astype(np.float64), grps[idx].astype(np.int32)
    order = np.lexsort((v, g))
    gs, vs = g[order], v[order]
    M = len(order)
    chg_g = np.empty(M, dtype=bool)
    chg_g[0] = True
    chg_g[1:] = gs[1:] != gs[:-1]
    g_starts = np.flatnonzero(chg_g)
    g_ends = np.concatenate((g_starts[1:], [M]))
    g_id_per = np.cumsum(chg_g) - 1
    pos = np.arange(M, dtype=np.float64) - g_starts[g_id_per]
    g_len = (g_ends - g_starts)[g_id_per].astype(np.float64)

    chg_tie = np.empty(M, dtype=bool)
    chg_tie[0] = True
    chg_tie[1:] = chg_g[1:] | (np.abs(vs[1:] - vs[:-1]) > 1e-10)
    t_id = np.cumsum(chg_tie) - 1
    t_sum = np.bincount(t_id, weights=pos)
    t_cnt = np.bincount(t_id)
    mean_pos = (t_sum / np.maximum(t_cnt, 1))[t_id]
    out[idx[order]] = ((mean_pos + 0.5) / g_len).astype(np.float32)
    return out


def _cross_pct_rank_mat(mat: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Row-wise percentile rank across tracks (columns) for each day t."""
    T, K = mat.shape
    out = np.full((T, K), np.nan, dtype=np.float32)
    dummy_g = np.zeros(K, dtype=np.int32)
    for t in range(T):
        m = valid_mask[t] & np.isfinite(mat[t])
        if m.sum() >= 2:
            out[t, m] = _group_pct_rank(mat[t, m], dummy_g[m])
    return out


def _compute_daily_l2_core(
    px: dict[str, Any], pit1: pd.DataFrame, target_ti: np.ndarray, target_jj: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute strictly PIT daily L2 (T, 82) features + intra-L2 stock ranks aligned to (target_ti, target_jj)."""
    mats = _build_stock_daily_mats(px)
    r1_m, r5_m, r20_m, gt20_m = mats["r1"], mats["r5"], mats["r20"], mats["gt_ma20"]
    ht, is_st, is_zt, amt_yi = px["ht"], px["is_st"], px["is_zt"], px["amt_yi"]
    dates, T, N, c2m = px["dates"], int(px["T"]), int(px["N"]), px["c2m"]

    l2_list = sorted(pit1["ml1_l2_id"].dropna().astype(str).unique().tolist())
    l2_to_i = {s: i for i, s in enumerate(l2_list)}
    K2 = len(l2_list)
    l1_list = sorted(pit1["ml1_l1_id"].dropna().astype(str).unique().tolist())
    l1_to_i = {s: i for i, s in enumerate(l1_list)}
    K1 = len(l1_list)
    l2_l1_map = pit1.dropna(subset=["ml1_l2_id", "ml1_l1_id"]).drop_duplicates("ml1_l2_id").set_index("ml1_l2_id")["ml1_l1_id"].to_dict()
    l1_of_l2 = np.array([l1_to_i[l2_l1_map[s]] for s in l2_list], dtype=np.int16)

    snap_dates = np.array(sorted(pit1["as_of_date"].unique().tolist()), dtype="<U10")
    sd_to_s = {d: i for i, d in enumerate(snap_dates)}
    snap_l2 = np.full((len(snap_dates), N), -1, dtype=np.int16)
    s_idx_p = pit1["as_of_date"].map(sd_to_s).to_numpy(np.int32)
    j_idx_p = pit1["code6"].map(c2m).fillna(-1).to_numpy(np.int32)
    k_idx_p = pit1["ml1_l2_id"].astype(str).map(l2_to_i).fillna(-1).to_numpy(np.int16)
    ok_p = (s_idx_p >= 0) & (j_idx_p >= 0) & (k_idx_p >= 0)
    snap_l2[s_idx_p[ok_p], j_idx_p[ok_p]] = k_idx_p[ok_p]

    l2_n = np.zeros((T, K2), dtype=np.int32)
    l2_r1 = np.full((T, K2), np.nan, dtype=np.float32)
    l2_r5 = np.full((T, K2), np.nan, dtype=np.float32)
    l2_r20 = np.full((T, K2), np.nan, dtype=np.float32)
    l2_amt = np.full((T, K2), np.nan, dtype=np.float32)
    l2_amt_sh = np.full((T, K2), np.nan, dtype=np.float32)
    l2_pup = np.full((T, K2), np.nan, dtype=np.float32)
    l2_pgt20 = np.full((T, K2), np.nan, dtype=np.float32)
    l2_zt_r = np.full((T, K2), np.nan, dtype=np.float32)
    l1_n = np.zeros((T, K1), dtype=np.int32)
    l1_r1 = np.full((T, K1), np.nan, dtype=np.float32)
    l1_r5 = np.full((T, K1), np.nan, dtype=np.float32)
    l1_amt_sh = np.full((T, K1), np.nan, dtype=np.float32)
    l1_pup = np.full((T, K1), np.nan, dtype=np.float32)
    l1_zt_r = np.full((T, K1), np.nan, dtype=np.float32)
    mkt_ew_r1 = np.full(T, np.nan, dtype=np.float32)
    mkt_ew_r5 = np.full(T, np.nan, dtype=np.float32)
    mkt_ew_r20 = np.full(T, np.nan, dtype=np.float32)

    # Group target rows by sig_ti for O(M) intra-L2 rank extraction
    rows_by_t: dict[int, np.ndarray] = {}
    ti_order = np.argsort(target_ti, kind="mergesort")
    ti_s = target_ti[ti_order]
    sp = np.flatnonzero(np.diff(ti_s)) + 1
    for s, e in zip(np.concatenate(([0], sp)), np.concatenate((sp, [len(ti_s)]))):
        rows_by_t[int(ti_s[s])] = ti_order[s:e]

    M_rows = len(target_ti)
    row_l2_idx = np.full(M_rows, -1, dtype=np.int16)
    intra_r1 = np.full(M_rows, np.nan, dtype=np.float32)
    intra_r5 = np.full(M_rows, np.nan, dtype=np.float32)
    intra_r20 = np.full(M_rows, np.nan, dtype=np.float32)
    intra_amt = np.full(M_rows, np.nan, dtype=np.float32)

    day_snap = np.searchsorted(snap_dates, dates, side="right") - 1
    for t in range(T):
        si = int(day_snap[t])
        if si < 0:
            continue
        l2_t = snap_l2[si]
        act_t = ht[t] & (~is_st[t])
        mkt_amt_t = float(np.sum(amt_yi[t, act_t], dtype=np.float64))
        ok1_m = act_t & np.isfinite(r1_m[t])
        ok5_m = act_t & np.isfinite(r5_m[t])
        ok20_m = act_t & np.isfinite(r20_m[t])
        if ok1_m.any(): mkt_ew_r1[t] = float(np.mean(r1_m[t, ok1_m]))
        if ok5_m.any(): mkt_ew_r5[t] = float(np.mean(r5_m[t, ok5_m]))
        if ok20_m.any(): mkt_ew_r20[t] = float(np.mean(r20_m[t, ok20_m]))

        vt = act_t & (l2_t >= 0)
        if not vt.any():
            continue
        kt = l2_t[vt].astype(np.int32)
        cnt = np.bincount(kt, minlength=K2)
        l2_n[t] = cnt
        pos_k = cnt > 0
        amt_sum = np.bincount(kt, weights=np.nan_to_num(amt_yi[t, vt], nan=0.0), minlength=K2)
        l2_amt[t, pos_k] = amt_sum[pos_k].astype(np.float32)
        l2_amt_sh[t, pos_k] = (amt_sum[pos_k] / max(mkt_amt_t, 1.0)).astype(np.float32)
        zt_sum = np.bincount(kt, weights=is_zt[t, vt].astype(np.float64), minlength=K2)
        l2_zt_r[t, pos_k] = (zt_sum[pos_k] / cnt[pos_k]).astype(np.float32)

        for src_m, dst_m in [(r1_m[t], l2_r1), (r5_m[t], l2_r5), (r20_m[t], l2_r20), (gt20_m[t], l2_pgt20)]:
            v_ok = vt & np.isfinite(src_m)
            if v_ok.any():
                kv = l2_t[v_ok].astype(np.int32)
                c_v = np.bincount(kv, minlength=K2)
                s_v = np.bincount(kv, weights=src_m[v_ok].astype(np.float64), minlength=K2)
                mk = c_v > 0
                dst_m[t, mk] = (s_v[mk] / c_v[mk]).astype(np.float32)

        u_ok = vt & np.isfinite(r1_m[t])
        if u_ok.any():
            ku = l2_t[u_ok].astype(np.int32)
            cu = np.bincount(ku, minlength=K2)
            su = np.bincount(ku, weights=(r1_m[t, u_ok] > 0.0).astype(np.float64), minlength=K2)
            mku = cu > 0
            l2_pup[t, mku] = (su[mku] / cu[mku]).astype(np.float32)

        # Daily L1 mainline aggregation
        g1 = l1_of_l2[kt].astype(np.int32)
        c1 = np.bincount(g1, minlength=K1)
        l1_n[t] = c1
        p1 = c1 > 0
        a1 = np.bincount(g1, weights=np.nan_to_num(amt_yi[t, vt], nan=0.0), minlength=K1)
        l1_amt_sh[t, p1] = (a1[p1] / max(mkt_amt_t, 1.0)).astype(np.float32)
        z1 = np.bincount(g1, weights=is_zt[t, vt].astype(np.float64), minlength=K1)
        l1_zt_r[t, p1] = (z1[p1] / c1[p1]).astype(np.float32)
        for src_m, dst1 in [(r1_m[t], l1_r1), (r5_m[t], l1_r5)]:
            v1 = vt & np.isfinite(src_m)
            if v1.any():
                gv = l1_of_l2[l2_t[v1]].astype(np.int32)
                cv1 = np.bincount(gv, minlength=K1)
                sv1 = np.bincount(gv, weights=src_m[v1].astype(np.float64), minlength=K1)
                m1 = cv1 > 0
                dst1[t, m1] = (sv1[m1] / cv1[m1]).astype(np.float32)
        if u_ok.any():
            gu = l1_of_l2[l2_t[u_ok]].astype(np.int32)
            cu1 = np.bincount(gu, minlength=K1)
            su1 = np.bincount(gu, weights=(r1_m[t, u_ok] > 0.0).astype(np.float64), minlength=K1)
            m1u = cu1 > 0
            l1_pup[t, m1u] = (su1[m1u] / cu1[m1u]).astype(np.float32)

        if t in rows_by_t:
            r_idx = rows_by_t[t]
            j_r = target_jj[r_idx]
            row_l2_idx[r_idx] = l2_t[j_r]
            # Rank within active stocks in each track on day t
            rk1_all = np.full(N, np.nan, dtype=np.float32)
            rk5_all = np.full(N, np.nan, dtype=np.float32)
            rk20_all = np.full(N, np.nan, dtype=np.float32)
            rkam_all = np.full(N, np.nan, dtype=np.float32)
            rk1_all[vt] = _group_pct_rank(r1_m[t, vt], kt)
            rk5_all[vt] = _group_pct_rank(r5_m[t, vt], kt)
            rk20_all[vt] = _group_pct_rank(r20_m[t, vt], kt)
            rkam_all[vt] = _group_pct_rank(amt_yi[t, vt], kt)
            intra_r1[r_idx] = rk1_all[j_r]
            intra_r5[r_idx] = rk5_all[j_r]
            intra_r20[r_idx] = rk20_all[j_r]
            intra_amt[r_idx] = rkam_all[j_r]

    del r1_m, r5_m, r20_m, gt20_m
    gc.collect()

    # Causal rolling track metrics across (T, K2)
    def _roll_mean_mat(m: np.ndarray, w: int, min_p: int = 5) -> np.ndarray:
        return pd.DataFrame(m).rolling(w, min_periods=min_p).mean().to_numpy(np.float32)

    l2_amt_ma20 = _roll_mean_mat(l2_amt, 20, 5)
    l2_sh_ma20 = _roll_mean_mat(l2_amt_sh, 20, 5)
    l2_sh_ma5 = _roll_mean_mat(l2_amt_sh, 5, 2)
    l2_amt_surge = (l2_amt / np.maximum(l2_amt_ma20, 1e-4)).astype(np.float32)
    l2_sh_surge = (l2_amt_sh / np.maximum(l2_sh_ma20, 1e-8)).astype(np.float32)
    l2_sh_5v20 = (l2_sh_ma5 / np.maximum(l2_sh_ma20, 1e-8)).astype(np.float32)

    l2_ex_r1 = (l2_r1 - mkt_ew_r1[:, None]).astype(np.float32)
    l2_ex_r5 = (l2_r5 - mkt_ew_r5[:, None]).astype(np.float32)
    l2_ex_r20 = (l2_r20 - mkt_ew_r20[:, None]).astype(np.float32)
    l2_r5_accel = np.full_like(l2_ex_r5, np.nan)
    l2_r5_accel[5:] = l2_ex_r5[5:] - l2_ex_r5[:-5]

    vmask = l2_n >= 3
    l2_rk_r5 = _cross_pct_rank_mat(l2_ex_r5, vmask)
    l2_rk_r20 = _cross_pct_rank_mat(l2_ex_r20, vmask)
    l2_rk_sh = _cross_pct_rank_mat(l2_amt_sh, vmask)
    l2_rk_surge = _cross_pct_rank_mat(l2_sh_surge, vmask)
    l2_zt_5d = _roll_mean_mat(l2_zt_r, 5, 2)
    l2_pgt20_5d_chg = np.full_like(l2_pgt20, np.nan)
    l2_pgt20_5d_chg[5:] = l2_pgt20[5:] - l2_pgt20[:-5]

    l1_sh_ma20 = _roll_mean_mat(l1_amt_sh, 20, 5)
    l1_sh_surge = (l1_amt_sh / np.maximum(l1_sh_ma20, 1e-8)).astype(np.float32)
    l1_ex_r1 = (l1_r1 - mkt_ew_r1[:, None]).astype(np.float32)
    l1_ex_r5 = (l1_r5 - mkt_ew_r5[:, None]).astype(np.float32)
    v1mask = l1_n >= 5
    l1_rk_r1 = _cross_pct_rank_mat(l1_ex_r1, v1mask)
    l1_rk_r5 = _cross_pct_rank_mat(l1_ex_r5, v1mask)

    # Check whether L2 track leads its parent L1 today
    l2_vs_l1_r1 = (l2_r1 - l1_r1[:, l1_of_l2]).astype(np.float32)
    l2_vs_l1_r5 = (l2_r5 - l1_r5[:, l1_of_l2]).astype(np.float32)
    l1_max_l2_r1 = np.full((T, K1), -999.0, dtype=np.float32)
    for k in range(K2):
        g = int(l1_of_l2[k])
        ok_k = vmask[:, k] & np.isfinite(l2_r1[:, k])
        l1_max_l2_r1[ok_k, g] = np.maximum(l1_max_l2_r1[ok_k, g], l2_r1[ok_k, k])
    l2_is_l1_top_1d = (vmask & np.isfinite(l2_r1) & (l2_r1 >= l1_max_l2_r1[:, l1_of_l2] - 1e-6)).astype(np.float32)

    mkt_l2_max_r20 = np.full(T, np.nan, dtype=np.float32)
    has_v = vmask.any(axis=1) & np.isfinite(np.where(vmask, l2_ex_r20, np.nan)).any(axis=1)
    if has_v.any():
        mkt_l2_max_r20[has_v] = np.nanmax(np.where(vmask[has_v], l2_ex_r20[has_v], np.nan), axis=1).astype(np.float32)

    out_mats = {
        "dl2_n": l2_n.astype(np.float32), "dl2_r1": l2_r1, "dl2_r5": l2_r5, "dl2_r20": l2_r20,
        "dl2_ex_r1": l2_ex_r1, "dl2_ex_r5": l2_ex_r5, "dl2_ex_r20": l2_ex_r20, "dl2_r5_accel": l2_r5_accel,
        "dl2_amt_yi": l2_amt, "dl2_amt_share": l2_amt_sh, "dl2_amt_surge_20d": l2_amt_surge,
        "dl2_sh_surge_20d": l2_sh_surge, "dl2_sh_5v20": l2_sh_5v20,
        "dl2_pct_up_1d": l2_pup, "dl2_pct_gt_ma20": l2_pgt20, "dl2_pgt20_5d_chg": l2_pgt20_5d_chg,
        "dl2_zt_rate_1d": l2_zt_r, "dl2_zt_rate_5d": l2_zt_5d,
        "dl2_rk_r5": l2_rk_r5, "dl2_rk_r20": l2_rk_r20, "dl2_rk_amt_sh": l2_rk_sh, "dl2_rk_surge": l2_rk_surge,
        "dl2_vs_dl1_r1": l2_vs_l1_r1, "dl2_vs_dl1_r5": l2_vs_l1_r5, "dl2_is_l1_top_1d": l2_is_l1_top_1d,
    }
    out_l1_mats = {
        "dl1_r1": l1_r1, "dl1_r5": l1_r5, "dl1_ex_r1": l1_ex_r1, "dl1_ex_r5": l1_ex_r5,
        "dl1_sh_surge_20d": l1_sh_surge, "dl1_pct_up_1d": l1_pup, "dl1_zt_rate_1d": l1_zt_r,
        "dl1_rk_r1": l1_rk_r1, "dl1_rk_r5": l1_rk_r5,
    }
    res: dict[str, np.ndarray] = {
        "intra_l2_rk_r1": intra_r1, "intra_l2_rk_r5": intra_r5,
        "intra_l2_rk_r20": intra_r20, "intra_l2_amt_rank": intra_amt,
        "mkt_dl2_max_ex_r20": mkt_l2_max_r20[target_ti],
    }
    ok_row = row_l2_idx >= 0
    ti_ok, k_ok = target_ti[ok_row], row_l2_idx[ok_row]
    g1_ok = l1_of_l2[k_ok]
    for col_nm, mat in out_mats.items():
        vec = np.full(M_rows, np.nan, dtype=np.float32)
        vec[ok_row] = mat[ti_ok, k_ok]
        res[col_nm] = vec
    for col_nm, mat in out_l1_mats.items():
        vec = np.full(M_rows, np.nan, dtype=np.float32)
        vec[ok_row] = mat[ti_ok, g1_ok]
        res[col_nm] = vec
    return res


def build_daily_l2_features(df: pd.DataFrame, px: dict[str, Any], cutoff: str) -> pd.DataFrame:
    """Attach strictly PIT 82-track membership + daily L2 track features + mkt_amt_yi to df."""
    _assert_clean(df[["date", "code6"]], "panel_keys")
    pit1 = load_pit_membership(cutoff)
    keys = pd.DataFrame({
        "_orig_idx": np.arange(len(df), dtype=np.int32),
        "date_s": df["date"].astype(str).str[:10].to_numpy(),
        "code6": df["code6"].astype(str).str.zfill(6).to_numpy(),
    })
    keys["sig_dt"] = pd.to_datetime(keys["date_s"])
    keys = keys.sort_values(["sig_dt", "code6"], kind="mergesort")
    pit_cols = [
        "as_of_dt", "as_of_date", "code6", "ml1_l1_id", "ml1_l2_id", "ml1_l2_name",
        "core_tier", "total_score", "chain_score", "tape_score", "debunk_penalty",
        "dragon_decouple_flag", "pure_tape_discovery_flag", "rank_in_l1", "rank_in_l2",
        "pct_rank_in_l1", "pct_rank_in_l2", "shift_vs_3m", "shift_vs_1y",
        "l2_prior_n_upm", "l2_prior_lead_sh", "l2_prior_upm_ex", "l2_prior_is_core",
        "has_multi_ml", "ml2_l2_id", "ml2_core_tier", "ml2_total_score",
    ]
    aligned = pd.merge_asof(keys, pit1[pit_cols], left_on="sig_dt", right_on="as_of_dt", by="code6", direction="backward")
    aligned = aligned.sort_values("_orig_idx", kind="mergesort").reset_index(drop=True)
    matched = aligned["as_of_date"].notna()
    if matched.any():
        assert (aligned.loc[matched, "as_of_date"].astype(str) <= aligned.loc[matched, "date_s"].astype(str)).all(), "PIT LEAK!"
    aligned["tier_clean"] = aligned["core_tier"].fillna("无主线归属")

    mr = pd.read_parquet(FS_DIR / "mainline_reflexivity_pit.parquet", columns=["trade_date", "mkt_amt_yi"], filters=[("trade_date", "<=", cutoff)])
    mr["trade_date"] = pd.to_datetime(mr["trade_date"]).dt.strftime("%Y-%m-%d")
    mr = mr[mr["trade_date"] <= cutoff].drop_duplicates("trade_date").sort_values("trade_date").reset_index(drop=True)
    mr["mkt_amt_ma20_yi"] = mr["mkt_amt_yi"].rolling(20, min_periods=5).mean()
    mr["mkt_amt_vs_ma20"] = mr["mkt_amt_yi"] / np.maximum(mr["mkt_amt_ma20_yi"], 100.0)
    mkt_map = dict(zip(mr["trade_date"], pd.to_numeric(mr["mkt_amt_yi"], errors="coerce")))
    mkt_r_map = dict(zip(mr["trade_date"], pd.to_numeric(mr["mkt_amt_vs_ma20"], errors="coerce")))
    aligned["mkt_amt_yi"] = aligned["date_s"].map(mkt_map).to_numpy(np.float64)
    aligned["mkt_amt_t"] = aligned["mkt_amt_yi"] / 10000.0
    aligned["mkt_amt_vs_ma20"] = aligned["date_s"].map(mkt_r_map).to_numpy(np.float64)

    dl2 = _compute_daily_l2_core(px, pit1, df["sig_ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32))
    for k, v in dl2.items():
        aligned[k] = v
    return aligned


def verify_truncation_drift_daily(df_full: pd.DataFrame, dl2_full: pd.DataFrame, trunc_date: str = "2024-12-31") -> float:
    """Physically truncate panel & px <= trunc_date, recompute daily L2, assert max_abs_drift == 0.0."""
    m_24 = df_full["date"].astype(str).to_numpy() <= trunc_date
    df_24 = df_full.loc[m_24].reset_index(drop=True)
    px_24 = pb.load_l50_px(trunc_date)
    dl2_24 = build_daily_l2_features(df_24, px_24, cutoff=trunc_date)
    ref_24 = dl2_full.loc[m_24].reset_index(drop=True)
    assert (dl2_24["tier_clean"].to_numpy() == ref_24["tier_clean"].to_numpy()).all(), "Truncation tier drift!"
    assert (dl2_24["ml1_l2_id"].fillna("").to_numpy() == ref_24["ml1_l2_id"].fillna("").to_numpy()).all(), "Truncation l2_id drift!"
    chk_cols = [
        "total_score", "tape_score", "pct_rank_in_l2", "mkt_amt_yi", "mkt_amt_vs_ma20",
        "dl2_r1", "dl2_r5", "dl2_r20", "dl2_ex_r5", "dl2_ex_r20", "dl2_r5_accel",
        "dl2_amt_share", "dl2_amt_surge_20d", "dl2_sh_surge_20d", "dl2_sh_5v20",
        "dl2_pct_up_1d", "dl2_pct_gt_ma20", "dl2_zt_rate_1d", "dl2_rk_r5", "dl2_rk_r20",
        "dl2_vs_dl1_r1", "dl2_is_l1_top_1d", "l2_prior_lead_sh", "l2_prior_is_core",
        "dl1_ex_r1", "dl1_ex_r5", "dl1_sh_surge_20d", "dl1_rk_r1",
        "intra_l2_rk_r1", "intra_l2_rk_r5", "intra_l2_rk_r20", "intra_l2_amt_rank",
    ]
    max_drift = 0.0
    for c in chk_cols:
        a = np.nan_to_num(pd.to_numeric(ref_24[c], errors="coerce").to_numpy(np.float64), nan=-999999.0)
        b = np.nan_to_num(pd.to_numeric(dl2_24[c], errors="coerce").to_numpy(np.float64), nan=-999999.0)
        d = float(np.max(np.abs(a - b)))
        assert d <= 1e-10, f"Drift on {c}: {d}"
        max_drift = max(max_drift, d)
    return max_drift
