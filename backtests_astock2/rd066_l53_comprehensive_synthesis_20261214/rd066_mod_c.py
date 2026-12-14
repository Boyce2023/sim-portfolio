import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
"""RD066 Module C2: Strictly-PIT 82-L2 Probe -> 32-L1 Dedup -> Anti-Overextension Core Pick Parallel Branch."""

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import importlib.util
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
sys.path.insert(0, str(SIM / "backtests_astock2/l50_ground_up_20261209"))
sys.path.insert(0, str(SIM / "l51_factor_lab"))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import l51_lab_core as core  # noqa: E402
import rd066_features as f66  # noqa: E402
import rd066_eval as e66  # noqa: E402

_w04_spec = importlib.util.spec_from_file_location("w04", RD064_DIR / "04_wave_elo_strategy_backtest.py")
w04 = importlib.util.module_from_spec(_w04_spec)
_w04_spec.loader.exec_module(w04)


def _eval_c2_trades(
    name: str, group: str, sub: pd.DataFrame, px: dict[str, Any],
    hb: int, exit_mode: str, end_date: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate a C2 candidate dataframe (with columns ent_ti, sig_ti, j, code6, score) using exact D15 windows."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, e66.IS_LO, side="left"))
    c300 = px["c300_c"][: i1_cut + 1]
    dates_c = dates[: i1_cut + 1]
    Tw = i1_cut + 1
    wins = e66.WINDOWS_DEV if end_date <= e66.DEV_CUT else e66.WINDOWS_FULL

    if sub.empty:
        return {"Spec": name, "Group": group, "HoldD": hb, "ExitMode": exit_mode, "nD": 0}, {"p80": np.zeros(Tw), "act1s_80": np.zeros(Tw)}

    s_df = sub[(sub["sig_date"] <= end_date) & (sub["ent_ti"] < i1_cut)].copy()
    s_df = s_df[~((s_df["ent_date"] >= ref.CUTOFF_924_LO) & (s_df["ent_date"] <= ref.CUTOFF_924_HI))]
    s_df = s_df.sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True]).drop_duplicates(["ent_ti", "code6"], keep="first")

    fees = {b: core.calc_fee_rates(b) for b in (30.0, 80.0, 120.0)}
    day_r = {b: [[] for _ in range(Tw)] for b in (30.0, 80.0, 120.0)}
    tr_1s = {b: {} for b in (30.0, 80.0, 120.0)}
    trows80: list[dict[str, Any]] = []
    pool_ent: dict[int, list[tuple[int, int]]] = {}
    for et, grp in s_df.groupby("ent_ti", sort=True):
        et_i = int(et)
        rows = [(int(r.sig_ti), int(r.j)) for r in grp.itertuples(index=False)]
        pool_ent[et_i] = rows
        sti, m_j = rows[0]
        for b in (30.0, 80.0, 120.0):
            cb, cs = fees[b]
            ex_t, dr_t, net_r = w04._trace_fixed_or_l52(px, m_j, et_i, i1_cut, hb, exit_mode, cb, cs)
            tr_1s[b][et_i] = (ex_t, dr_t, net_r, sti)
            for si, rv in enumerate(dr_t):
                if et_i + si < Tw:
                    day_r[b][et_i + si].append(float(rv))
            if b == 80.0:
                trows80.append({"et": et_i, "entry_date": str(dates[et_i]), "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(net_r), "code6": str(grp.iloc[0]["code6"])})

    p30 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[30.0]], dtype=np.float64)
    p80 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[80.0]], dtype=np.float64)
    p120 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[120.0]], dtype=np.float64)
    hf = np.ones(Tw, dtype=np.float64)
    tdf80 = pd.DataFrame(trows80)

    # Exact EW80 ExTop3
    top3_et = set(tdf80.sort_values("ret", ascending=False)["et"].head(3).tolist()) if len(tdf80) > 3 else set()
    d_ex3 = [[] for _ in range(Tw)]
    for et_i, (_, dr_t, _, _) in tr_1s[80.0].items():
        if et_i in top3_et:
            continue
        for si, rv in enumerate(dr_t):
            if et_i + si < Tw:
                d_ex3[et_i + si].append(float(rv))
    p80_ex3 = np.array([float(np.mean(x)) if x else 0.0 for x in d_ex3], dtype=np.float64)
    row: dict[str, Any] = {"Spec": name, "Group": group, "HoldD": hb, "ExitMode": exit_mode, "nD": len(tdf80)}
    for w_nm, w_lo, w_hi in wins:
        m30 = ref._slice_metrics(dates_c, p30, hf, c300, pd.DataFrame(), w_lo, w_hi)
        m80 = ref._slice_metrics(dates_c, p80, hf, c300, tdf80, w_lo, w_hi)
        m12 = ref._slice_metrics(dates_c, p120, hf, c300, pd.DataFrame(), w_lo, w_hi)
        i0_w = int(np.searchsorted(dates_c, w_lo, side="left"))
        i1_w = int(np.searchsorted(dates_c, w_hi, side="right")) - 1
        a30 = ref._replay_single_slot(tr_1s[30.0], dates_c, c300, i0_w, i1_w, 0) if i1_w > i0_w else {"mult": 1.0, "ex3_mult": 1.0}
        a80 = ref._replay_single_slot(tr_1s[80.0], dates_c, c300, i0_w, i1_w, 0) if i1_w > i0_w else {"mult": 1.0, "ex3_mult": 1.0}
        a12 = ref._replay_single_slot(tr_1s[120.0], dates_c, c300, i0_w, i1_w, 0) if i1_w > i0_w else {"mult": 1.0, "ex3_mult": 1.0}
        sub_t = tdf80[(tdf80["entry_date"] >= w_lo) & (tdf80["entry_date"] <= w_hi)]
        r80_v = sub_t["ret"].to_numpy(np.float64) * 100.0 if len(sub_t) else np.array([], dtype=np.float64)
        row[f"{w_nm}_n"] = m80["n"]
        row[f"{w_nm}_EW30"] = m30["mult"]
        row[f"{w_nm}_EW80"] = m80["mult"]
        row[f"{w_nm}_EW120"] = m12["mult"]
        row[f"{w_nm}_Ex300_80"] = m80["ex300_pct"]
        row[f"{w_nm}_WR80"] = m80["wr_pct"]
        row[f"{w_nm}_Mean80"] = round(float(r80_v.mean()), 2) if len(r80_v) else 0.0
        row[f"{w_nm}_Med80"] = round(float(np.median(r80_v)), 2) if len(r80_v) else 0.0
        row[f"{w_nm}_PLR80"] = m80["pnl_ratio"]
        row[f"{w_nm}_MDD80"] = m80["mdd_pct"]
        row[f"{w_nm}_1S30"] = a30["mult"]
        row[f"{w_nm}_1S80"] = a80["mult"]
        row[f"{w_nm}_1S120"] = a12["mult"]
        row[f"{w_nm}_1S80_Ex3"] = a80["ex3_mult"]

    row["FULL_EW80_Ex3"] = ref._slice_metrics(dates_c, p80_ex3, hf, c300, pd.DataFrame(), e66.IS_LO, end_date)["mult"]
    mc80, _ = rext.eval_mc50_perturb5_window(tr_1s[80.0], dates_c, c300, i0_full, i1_cut, 0.05, 50, 42, None)
    row["MC50_80_Med"] = mc80["Perturb5_Med"]
    row["MC50_80_P10"] = mc80["Perturb5_P10"]

    act1s_80 = np.zeros(Tw, dtype=np.float64)
    t = i0_full
    while t < i1_cut:
        tri = tr_1s[80.0].get(t)
        if tri is None or tri[3] < i0_full:
            t += 1
            continue
        dur = min(len(tri[1]), i1_cut - t + 1)
        act1s_80[t : t + dur] = tri[1][:dur]
        t = tri[0] + 1
    return row, {"p80": p80, "act1s_80": act1s_80}


def build_c2_full_universe(
    cutoff: str, px: dict[str, Any], elo: pd.DataFrame, awh: pd.DataFrame, ign: pd.DataFrame,
    rel_d: dict[str, Any], zs_pub15: dict[str, Any], amt_map: dict[str, float], beta_map: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """Build strictly-PIT 82-L2 probe -> 32-L1 dedup -> L1 Core Stock candidate universe <= cutoff."""
    ig = ign[ign["trade_date"] <= cutoff].copy()
    mc = ig["member_cnt"].fillna(0) >= 6
    asg = ig["daily_l2_amt_surge"].fillna(0.0)
    bu = ig["daily_l2_breadth_up"].fillna(0.0)
    ex1 = ig["daily_l2_ex1"].fillna(0.0)
    ex5 = ig["daily_l2_ex5"].fillna(0.0)

    ig["p_top3"] = (mc & (ig["daily_l2_r1_rank"].fillna(99) <= 3) & (ex1 >= 0.015) & (asg >= 1.20) & (bu >= 0.60)).astype(np.int8)
    ig["p_early"] = (mc & (ig["daily_l2_r5_rank"].fillna(99) <= 5) & (ex5 >= 0.025) & (ex1 >= 0.010) & (asg >= 1.15) & (bu >= 0.55)).astype(np.int8)
    ig["p_pb"] = (mc & (ig["daily_l2_ex5_rank"].fillna(99) <= 6) & (ex5 >= 0.025)).astype(np.int8)
    ig["p_zt"] = (mc & (ig["daily_l2_zt_cnt"].fillna(0) >= 2) & (ig["daily_l2_r1_rank"].fillna(99) <= 5) & (ex1 >= 0.012) & (bu >= 0.60)).astype(np.int8)
    ig["p_any"] = ((ig["p_top3"] + ig["p_early"] + ig["p_pb"] + ig["p_zt"]) >= 1).astype(np.int8)
    ig = ig[ig["p_any"] == 1].copy()

    l1_trig = ig.groupby(["trade_date", "as_of_date", "l1_id"], as_index=False).agg(
        p_top3=("p_top3", "max"), p_early=("p_early", "max"), p_pb=("p_pb", "max"), p_zt=("p_zt", "max"),
        l1_max_ex1=("daily_l2_ex1", "max"), l1_max_ex5=("daily_l2_ex5", "max"),
    )

    # All T1/T2 core members in L1 at that PIT as_of_date
    eom_t12 = elo[(elo["snapshot_type"] == "eom") & (elo["core_tier"].isin(["T1_双硬核核心", "T2_中军与新切活票"]))][
        ["as_of_date", "l1_id", "code6", "core_tier", "total_score"]
    ].drop_duplicates(["as_of_date", "l1_id", "code6"])
    cand = l1_trig.merge(eom_t12, on=["as_of_date", "l1_id"], how="inner")
    cand["trade_dt"] = pd.to_datetime(cand["trade_date"])

    # Attach latest Wave-Elo state (eom + wave_end <= trade_date)
    elo_u = elo[["as_of_date", "snapshot_type", "code6", "l1_id", "wave_elo_score", "wave_elo_pct_in_l2", "lead_cnt", "miss_streak", "defected_flag"]].copy()
    elo_u["as_dt"] = pd.to_datetime(elo_u["as_of_date"])
    elo_u = elo_u.sort_values(["as_dt", "code6", "l1_id", "snapshot_type"], kind="mergesort").drop_duplicates(["as_dt", "code6", "l1_id"], keep="last")
    cand = pd.merge_asof(
        cand.sort_values(["trade_dt", "code6", "l1_id"], kind="mergesort"),
        elo_u[["as_dt", "code6", "l1_id", "wave_elo_score", "wave_elo_pct_in_l2", "lead_cnt", "miss_streak", "defected_flag"]].sort_values(["as_dt", "code6", "l1_id"], kind="mergesort"),
        left_on="trade_dt", right_on="as_dt", by=["code6", "l1_id"], direction="backward",
    )

    cand = cand.merge(awh.rename(columns={"date": "trade_date"}).drop_duplicates(["trade_date", "code6"]), on=["trade_date", "code6"], how="inner")
    cand = cand[(~cand["is_st"].fillna(False)) & (~cand["is_financial"].fillna(False))].copy()
    sf = pd.read_parquet(
        DATA / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "ret", "dist_ma20", "amt_20d_mean", "reg_risk_10d", "tox_90d", "is_zt", "is_yizi", "lhb_lasa_buy_pct", "listed_days"],
        filters=[("date", "<=", cutoff)],
    )
    sf["trade_date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    sf = sf[(sf["trade_date"] <= cutoff) & (~sf["code6"].map(f66._is_bj))].drop(columns=["date"]).drop_duplicates(["trade_date", "code6"])
    cand = cand.merge(sf, on=["trade_date", "code6"], how="left")

    d2i, c2m = px["d2i"], px["c2m"]
    cand["sig_ti"] = cand["trade_date"].map(d2i).fillna(-1).astype(np.int32)
    cand["ent_ti"] = cand["sig_ti"] + 1
    cand["j"] = cand["code6"].map(c2m).fillna(-1).astype(np.int32)
    i1_cut = int(np.searchsorted(px["dates"], cutoff, side="right")) - 1
    cand = cand[(cand["sig_ti"] >= 0) & (cand["ent_ti"] <= i1_cut) & (cand["j"] >= 0)].copy()

    st_a = cand["sig_ti"].to_numpy(np.int32)
    et_a = cand["ent_ti"].to_numpy(np.int32)
    jj_a = cand["j"].to_numpy(np.int32)
    buy_ok = px["buyable_open"][et_a, jj_a]
    ao_v = px["ao"][et_a, jj_a].astype(np.float64)
    pac_v = px["pac"][et_a, jj_a].astype(np.float64)
    gap_pct = np.where((pac_v > 0) & np.isfinite(ao_v), (ao_v / pac_v - 1.0) * 100.0, 99.0)
    cand["buyable_open"] = buy_ok
    cand["t1_open_gap_pct"] = gap_pct
    cand["sig_date"] = cand["trade_date"]
    cand["ent_date"] = px["dates"][et_a]
    cand["mkt_yi"] = cand["sig_date"].map(amt_map).fillna(10000.0).to_numpy(np.float64)
    cand["ew_dd20"] = [beta_map.get(d, (0.0, 0.0))[0] for d in cand["sig_date"]]
    cand["ew_r5"] = [beta_map.get(d, (0.0, 0.0))[1] for d in cand["sig_date"]]

    # Causal r3, rel_r120_l1, turn20_over10, and ZSXQ pub15
    ac_ff = px["ac_ff"]
    st_p3 = np.maximum(st_a - 3, 0)
    r3_c = np.where((st_a >= 3) & (ac_ff[st_p3, jj_a] > 0) & np.isfinite(ac_ff[st_a, jj_a]), ac_ff[st_a, jj_a] / ac_ff[st_p3, jj_a] - 1.0, cand["ret"].fillna(0.0).to_numpy(np.float64))
    cand["r3"] = r3_c
    cand["rel_r120_l1"] = rel_d["rel_r120_l1_mat"][st_a, jj_a]
    cand["turn20_over10"] = np.maximum(0.0, cand["real_turn_20d"].fillna(0.0).to_numpy(np.float64) - 10.0)
    cand["avm20"] = cand["amt_yi"].fillna(0.0).to_numpy(np.float64) / np.maximum(cand["amt_20d_mean"].fillna(1.0).to_numpy(np.float64), 0.05)

    # ZSXQ pub15 aligned
    cand["zp15_cnt30"] = zs_pub15["cnt_30d"][st_a, jj_a].astype(np.float64)
    cand["zp15_breadth30"] = zs_pub15["breadth_30d"][st_a, jj_a].astype(np.float64)
    cand["zp15_surge60"] = zs_pub15["surge60"][st_a, jj_a].astype(np.float64)

    keep = (
        cand["buyable_open"]
        & (cand["reg_risk_10d"].fillna(0) == 0)
        & (cand["tox_90d"].fillna(0) == 0)
        & (cand["listed_days"].fillna(0) >= 60)
        & (cand["is_yizi"].fillna(0) == 0)
        & (cand["amt_yi"].fillna(0.0) >= 4.0)
        & (cand["t1_open_gap_pct"].between(-2.0, 4.5))
    )
    cand = cand[keep].reset_index(drop=True)
    # Cross-sectional z-scores within trade_date across the fired L1 candidate pool
    st_f = cand["sig_ti"].to_numpy(np.int32)
    cand["fast_onset"] = 0.60 * f66.cs_z_series(cand["r3"].to_numpy(np.float64), st_f) - 0.40 * f66.cs_z_series(cand["rel_r120_l1"].to_numpy(np.float64), st_f)
    in_z = cand["sig_date"].to_numpy() >= "2025-02-13"
    has_z = in_z & (cand["zp15_cnt30"].to_numpy() > 0)
    z_br = np.where(has_z, f66.cs_z_series(np.log1p(cand["zp15_breadth30"].to_numpy()), st_f, in_z), 0.0)
    z_sg = np.where(has_z, f66.cs_z_series(np.log1p(cand["zp15_surge60"].to_numpy()), st_f, in_z), 0.0)
    cand["zsxq_cons"] = np.where(in_z, 0.50 * z_br + 0.50 * z_sg, 0.0)
    return cand


def eval_t2_v2_baseline(
    df: pd.DataFrame, px: dict[str, Any], fv: dict[str, Any], amt_map: dict[str, float], end_date: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Exact parity check of RD065 T2_V2_DD6R5_17T_5D parallel branch baseline."""
    sys.path.insert(0, str(SIM / "backtests_astock2/rd062_mainline_master_l52_20261214"))
    import stage2_small_reassembly_and_new_branches as s2

    mm = s2.align_82track_pit(df, end_date)
    ds_str = df["date"].astype(str).str[:10]
    mkt_amt = np.array([amt_map.get(d, np.nan) for d in ds_str], dtype=np.float64)
    br_sig = s2.build_branch_signals(df, mm, mkt_amt)

    awh_s = pd.read_parquet(
        RD064_DIR / "anti_whitehorse_score_pit_5y.parquet",
        columns=["date", "code6", "is_financial"], filters=[("date", "<=", end_date)],
    ).drop_duplicates(["date", "code6"])
    awh_s["date"] = awh_s["date"].astype(str).str[:10]
    awh_s["code6"] = awh_s["code6"].astype(str).str.zfill(6)
    df_k = pd.DataFrame({"date": ds_str, "code6": df["code6"].astype(str).str.zfill(6)})
    is_fin = df_k.merge(awh_s, on=["date", "code6"], how="left")["is_financial"].fillna(0).to_numpy() == 1

    i1_cut = int(np.searchsorted(px["dates"], end_date, side="right")) - 1
    dd6r5 = (df["ew_dd20"].fillna(0.0).to_numpy(np.float64) > -0.06) | (df["ew_r5"].fillna(0.0).to_numpy(np.float64) >= 0.0)
    mask = br_sig["l2pb_elig"] & (mkt_amt >= 17000.0) & (~is_fin) & dd6r5 & ((df["sig_ti"].to_numpy(np.int32) + 1) < i1_cut)
    sc = br_sig["sc_l2pb"]
    tie = br_sig["tie"]

    df_sub = df.loc[mask].copy()
    sub = pd.DataFrame({
        "sig_date": df_sub["date"].astype(str).to_numpy(),
        "ent_date": px["dates"][df_sub["sig_ti"].to_numpy(np.int32) + 1],
        "sig_ti": df_sub["sig_ti"].to_numpy(np.int32),
        "ent_ti": df_sub["sig_ti"].to_numpy(np.int32) + 1,
        "j": df_sub["j"].to_numpy(np.int32),
        "code6": df_sub["code6"].astype(str).str.zfill(6).to_numpy(),
        "score": sc[mask] + tie[mask],
    })
    return _eval_c2_trades("T2_V2_DD6R5_17T_5D_BASE", "T2_V2_BASELINE", sub, px, 5, "l52_trail", end_date)


def run_c2_specs(
    cand: pd.DataFrame, px: dict[str, Any], end_date: str, spec_list: list[tuple[str, str, str, str, float, int, str]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Run Module C2 configs: (name, probe_col, sel_mode, beta_mode, min_mkt_yi, hold_d, exit_mode)."""
    rows: list[dict[str, Any]] = []
    trcs: dict[str, dict[str, np.ndarray]] = {}
    miss_ok = (cand["miss_streak"].fillna(0.0) < 2.0) & (~cand["defected_flag"].fillna(False))
    is_t1 = (cand["core_tier"] == "T1_双硬核核心").astype(np.float64)
    u_elo = np.clip((cand["wave_elo_score"].fillna(1000.0).to_numpy(np.float64) - 960.0) / 160.0, -0.5, 1.0)
    beta_ok = (cand["ew_dd20"] > -0.06) | (cand["ew_r5"] >= 0.0)

    pb_m = (
        cand["ret"].fillna(0.0).between(-0.03, 0.045)
        & cand["dist_ma20"].fillna(0.0).between(-0.03, 0.08)
        & cand["avm20"].fillna(1.0).between(0.45, 1.25)
        & (cand["is_zt"].fillna(0) == 0)
    )
    fast_m = cand["ret"].fillna(0.0).between(-0.01, 0.095) & (cand["is_zt"].fillna(0) == 0)
    lead_ok = cand["lead_cnt"].fillna(0.0) >= 1.0

    for nm, pcol, smode, bmode, min_yi, hb, exm in spec_list:
        m = (cand[pcol] == 1) & miss_ok & (cand["mkt_yi"] >= min_yi)
        if bmode == "DD6R5":
            m = m & beta_ok
        if smode == "PB_AO":
            m = m & pb_m
        elif smode == "PB_AO_LEAD":
            m = m & pb_m & lead_ok
        elif smode == "FAST_AO":
            m = m & fast_m
        elif smode == "FAST_AO_LEAD":
            m = m & fast_m & lead_ok
        elif smode == "ELO_AO_LEAD":
            m = m & lead_ok & (cand["is_zt"].fillna(0) == 0)
        sub = cand.loc[m].copy()
        if sub.empty:
            continue
        idx_s = sub.index.to_numpy()
        sc = (
            1.0 * u_elo[idx_s]
            + 0.4 * is_t1[idx_s]
            + 0.5 * sub["fast_onset"].to_numpy(np.float64)
            - 0.12 * sub["turn20_over10"].to_numpy(np.float64)
            + 0.25 * sub["zsxq_cons"].to_numpy(np.float64)
            + 2.0 * sub["l1_max_ex1"].fillna(0.0).to_numpy(np.float64)
        )
        sub["score"] = sc
        row, trc = _eval_c2_trades(nm, "MOD_C2_L2_L1", sub, px, hb, exm, end_date)
        rows.append(row)
        trcs[nm] = trc
    return rows, trcs


def eval_c2_panel_pb(
    df: pd.DataFrame, px: dict[str, Any], fv: dict[str, Any], amt_map: dict[str, float],
    end_date: str, spec_list: list[tuple[str, str, float, int, str]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Apples-to-apples on T2_V2 clean pb_tech panel: replace local L2 ex1m with L2-probe -> L1-dedup -> Core+AO."""
    abps = df["abps"].fillna(0.0).to_numpy(np.float64)
    lasa = df["lhb_lasa_1d"].fillna(0.0).to_numpy(np.float64)
    ret1 = df["ret1"].fillna(0.0).to_numpy(np.float64)
    avm20 = df["amt_vs_ma20"].fillna(1.0).to_numpy(np.float64)
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    clv = df["clv"].fillna(0.5).to_numpy(np.float64)
    ldays = df["listed_days"].fillna(0).to_numpy()
    is_zt = df["is_zt"].fillna(0).to_numpy()

    hyg_s = (
        (df["buyable_t1o"].to_numpy() == 1) & (df["tox_90d_t1_0925"].to_numpy() == 0)
        & (df["reg_risk_10d"].to_numpy() == 0) & (df["t1_open_gap_pct"].to_numpy() >= -2.0)
        & (df["t1_open_gap_pct"].to_numpy() <= 4.5) & (is_zt == 0) & (ldays >= 60)
        & (abps >= 4.5) & (lasa <= 14.0)
    )
    pb_tech = (avm20 >= 0.50) & (avm20 <= 1.10) & (dma20 >= -0.02) & (dma20 <= 0.08) & (ret1 >= 0.0) & (ret1 <= 0.045) & (clv >= 0.50)
    dd6r5 = (df["ew_dd20"].fillna(0.0).to_numpy(np.float64) > -0.06) | (df["ew_r5"].fillna(0.0).to_numpy(np.float64) >= 0.0)

    awh_s = pd.read_parquet(
        RD064_DIR / "anti_whitehorse_score_pit_5y.parquet",
        columns=["date", "code6", "is_financial"], filters=[("date", "<=", end_date)],
    ).drop_duplicates(["date", "code6"])
    awh_s["date"] = awh_s["date"].astype(str).str[:10]
    awh_s["code6"] = awh_s["code6"].astype(str).str.zfill(6)
    df_k = pd.DataFrame({"date": fv["ds_str"], "code6": df["code6"].astype(str).str.zfill(6)})
    is_fin = df_k.merge(awh_s, on=["date", "code6"], how="left")["is_financial"].fillna(0).to_numpy() == 1

    i1_cut = int(np.searchsorted(px["dates"], end_date, side="right")) - 1
    core_elo = fv["is_t12"] & (fv["miss_s"] < 2.0) & (~fv["defect"])
    base_m = hyg_s & pb_tech & (~is_fin) & dd6r5 & core_elo & ((df["sig_ti"].to_numpy(np.int32) + 1) < i1_cut)
    sc_base = (
        1.0 * fv["u_elo"] + 0.4 * fv["is_t1"].astype(np.float64)
        + 0.5 * fv["fast_onset_mkt"] - 0.12 * fv["turn20_over10"]
        + 0.25 * fv["zp15_cons"] + 2.0 * fv["l1_max_ex1"]
    )
    rows, trcs = [], {}
    for nm, pcol, min_yi, hb, exm in spec_list:
        m = base_m & (fv[pcol] == 1) & (fv["mkt_amt"] >= min_yi)
        sub_df = df.loc[m]
        if sub_df.empty:
            continue
        sub = pd.DataFrame({
            "sig_date": fv["ds_str"][m],
            "ent_date": px["dates"][sub_df["sig_ti"].to_numpy(np.int32) + 1],
            "sig_ti": sub_df["sig_ti"].to_numpy(np.int32),
            "ent_ti": sub_df["sig_ti"].to_numpy(np.int32) + 1,
            "j": sub_df["j"].to_numpy(np.int32),
            "code6": sub_df["code6"].astype(str).str.zfill(6).to_numpy(),
            "score": sc_base[m],
        })
        r, trc = _eval_c2_trades(nm, "MOD_C2_PANEL_PB", sub, px, hb, exm, end_date)
        rows.append(r)
        trcs[nm] = trc
    return rows, trcs
