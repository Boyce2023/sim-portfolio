#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_pit_redteam_audit.py — Original-source PIT/5m/CNINFO/SFC/AUTH/MLR audit across Track 1 & Track 2."""
from __future__ import annotations

import datetime, json, re, sqlite3, sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
CUR = Path(__file__).resolve().parent
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
AUTH_PQ = SIM / "backtests_astock/rd_authenticity_5y_20261214/authenticity_pit_5y.parquet"
M5_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
TOX_PQ = SIM / "data/pit_reg_tox_notices_5y_complete.parquet"
MLR_PQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
SW_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"
CNINFO_DB = SIM / "data/cninfo_notices_5y_pit.db"
TOX_RE = re.compile(r"(?:减持计划|股东减持|立案调查|收到立案|立案告知书|退市风险|违法违规|终止上市|风险提示|问询函|监管函|关注函|警示函|停牌核查)")


def build_audit_targets() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    # 1. Track 1 diffs across key bundles & standalone rules
    t1 = pd.read_csv(CUR / "track1_trade_diffs.csv", dtype={"code6": str})
    keep_tags = {"BND4_P051015", "BND1_TIERED_HYBRID", "BND2_TIERED_HYBRID", "BND3_E03_17T", "INDIV_E01_13T", "INDIV_REF3_13T", "INDIV_S1c_ALL", "INDIV_reopen0_ALL", "INDIV_ANC_ALL"}
    t1 = t1[t1["tag"].isin(keep_tags)].copy()
    for (bd, sd, sid, c6, kd), g in t1.groupby(["buy_date", "sig_date", "sid", "code6", "kind"], sort=False):
        c6z = str(c6).split("|")[0].zfill(6)
        rows.append({
            "track": "Track1", "source_rule": "|".join(sorted(g["tag"].unique())),
            "kind": kd, "sid": sid, "sig_date": str(sd)[:10], "buy_date": str(bd)[:10],
            "exit_date": str(g.iloc[0]["exit_date"]), "code6": c6z, "raw_code6": str(c6),
            "name": str(g.iloc[0]["name"]),
            "base_ret80%": g.iloc[0]["base_ret80%"], "var_ret80%": g.iloc[0]["var_ret80%"],
            "picked_1slot": True,
        })

    # 2. Track 2 s_abn12 2026H2 (17 trades in S3_Pure_b35: S4_Pure + S3only)
    abn = pd.read_parquet(CUR.parent / "transient_26h2/abn12_purify_trades.parquet")
    abn_h2 = abn[(abn["buy_date"] >= "2026-07-01") & abn["open_ret"].between(-0.035 - 1e-9, 0.035 + 1e-9)].copy()
    for r in abn_h2.itertuples(index=False):
        leg = "S4_Pure" if int(r.ds_zt) <= 2 else "S3only"
        rows.append({
            "track": "Track2_abn12", "source_rule": leg, "kind": f"ds_zt={r.ds_zt}",
            "sid": "s_abn12", "sig_date": str(r.sig_date)[:10], "buy_date": str(r.buy_date)[:10],
            "exit_date": str(r.exit_date)[:10], "code6": str(r.code6).zfill(6), "raw_code6": str(r.code6).zfill(6),
            "name": str(r.name), "base_ret80%": round(float(r.net_ret_080) * 100.0, 3), "var_ret80%": round(float(r.net_ret_080) * 100.0, 3),
            "picked_1slot": np.nan,
        })

    # 3. Track 2 Proto A PA1_Surge18_NonYZ 2026H2 (14 trades, mark 1-slot FIFO picked)
    pa = pd.read_parquet(CUR.parent / "transient_26h2/proto_a_candidates.parquet")
    pa1 = pa[(pa["buy_date"] >= "2026-07-01") & (pa["mr_amt_surge_20d"] >= 1.8) & (~pa["sig_yizi"])].sort_values(["buy_date", "score", "code6"], ascending=[True, False, True]).copy()
    cur_ed, cur_eh = "", 0
    for r in pa1.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        pk1 = (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and 925 > cur_eh)
        if pk1:
            cur_ed, cur_eh = str(r.exit_date)[:10], int(r.exit_hhmm)
        rows.append({
            "track": "Track2_ProtoA", "source_rule": f"PA1_surge={r.mr_amt_surge_20d:.2f}", "kind": "FIFO_PICK" if pk1 else "FIFO_BLOCK",
            "sid": "proto_a", "sig_date": str(r.sig_date)[:10], "buy_date": bd,
            "exit_date": str(r.exit_date)[:10], "code6": str(r.code6).zfill(6), "raw_code6": str(r.code6).zfill(6),
            "name": str(r.name), "base_ret80%": round(float(r.net_ret_080) * 100.0, 3), "var_ret80%": round(float(r.net_ret_080) * 100.0, 3),
            "picked_1slot": pk1,
        })

    # 4. Track 2 Wide k=1 key rules (L1_thr690, S12_open_hi85, L2_thr695, L4_sw2_eq4_pen4)
    wj = json.loads((SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm/wide_k1_decay_check.json").read_text())
    pk_set = {(str(x["buy_date"])[:10], str(x["sid"]), str(x["code6"]).zfill(6)) for x in wj["wide_joint_picked_trades"]}
    for x in wj["wide_all_k1_trades_5y"]:
        wt = str(x.get("wide_tags", ""))
        if any(k in wt for k in ("L1_thr690", "S12_open_hi85", "L2_thr695", "L4_sw2_eq4_pen4")):
            c6 = str(x["code6"]).zfill(6)
            bd = str(x["buy_date"])[:10]
            rows.append({
                "track": "Track2_WideK1", "source_rule": wt, "kind": "JOINT_PICK" if (bd, x["sid"], c6) in pk_set else "POOL_ONLY",
                "sid": str(x["sid"]), "sig_date": str(x.get("sig_date") or "")[:10], "buy_date": bd,
                "exit_date": str(x["exit_date"])[:10], "code6": c6, "raw_code6": c6,
                "name": str(x.get("name", "")), "base_ret80%": round(float(x["ret80%"]), 3), "var_ret80%": round(float(x["ret80%"]), 3),
                "picked_1slot": (bd, x["sid"], c6) in pk_set,
            })
    return pd.DataFrame(rows).drop_duplicates(subset=["track", "source_rule", "kind", "sid", "buy_date", "code6"]).reset_index(drop=True)

def main() -> None:
    df_t = build_audit_targets()
    codes = sorted(df_t["code6"].unique())
    sfc_cols = ["date", "code6", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "adj_close", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "is_zt", "is_yizi", "is_dt", "reopen_cnt", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d"]
    sfc = pq.read_table(SFC_PQ, columns=sfc_cols, filters=[("code6", "in", codes)]).to_pandas()
    sfc["date"], sfc["code6"] = sfc["date"].astype(str).str[:10], sfc["code6"].astype(str).str.zfill(6)
    cal_all = sorted(pq.read_table(SFC_PQ, columns=["date"]).to_pandas()["date"].astype(str).str[:10].unique())
    prev_cal = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    sfc_lu = {(r["date"], r["code6"]): r for r in sfc.to_dict("records")}

    auth_cols = ["date", "code6", "auth_tape_nonfin_score", "kpl_theme_focus_180d", "rev_top1_kpl_corr_20d", "mainop_match_rev_pct", "sw_match_kpl", "notice_toxic_90d"]
    auth = pq.read_table(AUTH_PQ, columns=auth_cols, filters=[("code6", "in", codes)]).to_pandas()
    auth["date"], auth["code6"] = auth["date"].astype(str).str[:10], auth["code6"].astype(str).str.zfill(6)
    auth_lu = {(r["date"], r["code6"]): r for r in auth.to_dict("records")}

    m5 = pd.read_parquet(M5_PQ, filters=[("c6", "in", codes)])
    m5["date"], m5["c6"] = m5["date"].astype(str).str[:10], m5["c6"].astype(str).str.zfill(6)
    m5_lu = {(c, d): g.set_index("hhmm_int") for (c, d), g in m5.groupby(["c6", "date"])}

    tox_df = pd.read_parquet(TOX_PQ)
    tox_df["c6"] = tox_df["sec_code"].astype(str).str.zfill(6)
    tox_df = tox_df[tox_df["c6"].isin(codes) & tox_df["title"].astype(str).str.contains(TOX_RE)].copy()
    tox_by_c6 = {c: list(zip(g["pub_datetime_cst"].astype(str), g["title"].astype(str))) for c, g in tox_df.groupby("c6")}

    con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    ph = ",".join("?" for _ in codes)
    cn_rows = con.execute(f"SELECT sec_code, pub_datetime_cst, title FROM notices WHERE sec_code IN ({ph})", codes).fetchall()
    con.close()
    cn_by_c6: dict[str, list[tuple[str, str]]] = {}
    for sc, pdt, ttl in cn_rows:
        if ttl and TOX_RE.search(str(ttl)):
            cn_by_c6.setdefault(str(sc).zfill(6), []).append((str(pdt), str(ttl)))

    sw = pd.read_parquet(SW_PQ)
    sw["code"] = sw["code"].astype(str).str.zfill(6)
    sw["start_date"], sw["end_date"] = sw["start_date"].astype(str).str[:10], sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw_lu = {c: g[g["sw2"].notna()].sort_values("start_date")[["start_date", "end_date", "sw2"]].to_dict("records") for c, g in sw[sw["code"].isin(codes)].groupby("code")}
    mr = pq.read_table(MLR_PQ, columns=["trade_date", "theme_name", "amt_surge_20d"], filters=[("theme_layer", "==", "SW2")]).to_pandas()
    mr_lu = dict(zip(zip(mr["trade_date"].astype(str).str[:10], mr["theme_name"].astype(str)), mr["amt_surge_20d"].astype(float)))

    out_rows: list[dict[str, Any]] = []
    for r in df_t.to_dict("records"):
        c6, bd = r["code6"], r["buy_date"]
        sd = r["sig_date"] if r["sig_date"] else prev_cal.get(bd, "")
        ex_dt = r["exit_date"].split("->")[-1][:10]
        s_sig, s_buy, s_ex = sfc_lu.get((sd, c6), {}), sfc_lu.get((bd, c6), {}), sfc_lu.get((ex_dt, c6), {})
        au = auth_lu.get((bd, c6), {})
        is20 = c6[:2] in ("30", "68")
        lim = 1.20 if is20 else 1.10
        pc_b = float(s_buy.get("pre_close") or 0.0)
        op_b = float(s_buy.get("open") or 0.0)
        zt_b = round(pc_b * lim + 1e-9, 2) if pc_b > 0 else np.nan
        buy_not_sealed = bool(op_b > 0 and pc_b > 0 and (not s_buy.get("is_st")) and (not s_buy.get("is_yizi")) and (op_b < zt_b - 0.005))

        d90_b = f"{(datetime.date.fromisoformat(bd) - datetime.timedelta(days=90)).isoformat()} 00:00:00"
        all_tox = tox_by_c6.get(c6, []) + cn_by_c6.get(c6, [])
        tox_b_list = sorted({(p, t) for p, t in all_tox if d90_b <= p < f"{bd} 09:25:00"})
        tox_pre_buy = len(tox_b_list)
        d90_e = f"{(datetime.date.fromisoformat(ex_dt) - datetime.timedelta(days=90)).isoformat()} 00:00:00"
        tox_e_list = sorted({(p, t) for p, t in all_tox if d90_e <= p < f"{ex_dt} 09:25:00"})
        tox_pre_ex = len(tox_e_list)
        tox_post_ex = len({(p, t) for p, t in all_tox if f"{ex_dt} 09:25:00" <= p <= f"{ex_dt} 23:59:59"})

        b5 = m5_lu.get((c6, ex_dt)) if (r["kind"] == "EXIT_MOD" and r["sid"] == "s_1to2") else None
        has_5m = bool(b5 is not None and 935 in b5.index and 940 in b5.index)
        o940 = float(b5.loc[940, "open"]) if has_5m else np.nan
        c935 = float(b5.loc[935, "close"]) if has_5m else np.nan
        pc_e = float(s_ex.get("pre_close") or 0.0)
        dt_e = round(pc_e * (2.0 - lim) + 1e-9, 2) if pc_e > 0 else np.nan
        indep_s1c_ret = ((o940 * (float(s_ex["adj_close"]) / float(s_ex["close"]))) / (op_b * (float(s_buy["adj_close"]) / float(s_buy["close"]))) * 0.992 - 1.0) * 100.0 if (has_5m and s_ex and op_b > 0) else np.nan

        sw2_nm = next((x["sw2"] for x in reversed(sw_lu.get(c6, [])) if x["start_date"] <= sd <= x["end_date"]), "")
        mr_s20 = mr_lu.get((sd, sw2_nm), np.nan)

        flags = []
        if not (sd and sd < bd): flags.append("PIT_DATE_FAIL")
        if ("|" not in r["raw_code6"]) and (not buy_not_sealed): flags.append("BUY_UNTRADABLE")
        if bool(s_sig.get("zdjk_active")): flags.append("SIG_ZDJK")
        if bool(s_buy.get("zdjk_active")): flags.append("BUY_ZDJK")
        if int(s_buy.get("reg_letter_10d") or 0) > 0: flags.append("BUY_REG_LETTER")
        if r["track"] in ("Track2_abn12", "Track2_ProtoA") and tox_pre_buy > 0: flags.append(f"CNINFO_TOX_PRE_BUY({tox_pre_buy})")
        if r["kind"] == "EXIT_MOD" and r["sid"] == "s_1to2" and (not has_5m or not (o940 > dt_e + 0.005)): flags.append("S1C_5M_FAIL")
        if bd == "2026-12-11" and c6 == "603232": flags.append("LIVE_1214_OVR")

        out_rows.append({
            **r, "sig_date": sd, "pit_sig_lt_buy": bool(sd and sd < bd), "buy_open": op_b, "buy_pre_close": pc_b, "buy_zt_px": zt_b,
            "buy_not_sealed": buy_not_sealed, "buy_open_ret%": round(float(s_buy.get("open_ret") or np.nan) * 100.0, 2),
            "sig_yizi": bool(s_sig.get("is_yizi")), "sig_reopen_cnt": s_sig.get("reopen_cnt"),
            "sig_zdjk": bool(s_sig.get("zdjk_active")), "buy_zdjk": bool(s_buy.get("zdjk_active")),
            "sig_reg_letter": int(s_sig.get("reg_letter_10d") or 0), "buy_reg_letter": int(s_buy.get("reg_letter_10d") or 0),
            "sig_tox90d": bool(s_sig.get("tox_90d")), "cninfo_tox_pre_buy": tox_pre_buy,
            "cninfo_latest_title": tox_b_list[-1][0] + "|" + tox_b_list[-1][1][:30] if tox_b_list else "",
            "tox_pre_exit": tox_pre_ex, "tox_post0925_leak": tox_post_ex,
            "tox_exit_latest": tox_e_list[-1][0] + "|" + tox_e_list[-1][1][:30] if tox_e_list else "",
            "auth_nf_score": round(float(au.get("auth_tape_nonfin_score") or np.nan), 2),
            "kpl_foc_180d": round(float(au.get("kpl_theme_focus_180d") or np.nan), 3),
            "rev_kpl_c20": round(float(au.get("rev_top1_kpl_corr_20d") or np.nan), 3),
            "mainop_rev_pct": round(float(au.get("mainop_match_rev_pct") or np.nan), 3),
            "sw2": sw2_nm, "mr_amt_surge_20d": round(float(mr_s20), 3) if np.isfinite(mr_s20) else np.nan,
            "s1c_has_5m": has_5m, "s1c_c935": c935, "s1c_o940": o940, "s1c_dt_px": dt_e,
            "s1c_indep_ret80%": round(indep_s1c_ret, 3) if np.isfinite(indep_s1c_ret) else np.nan,
            "redteam_flags": "|".join(flags) if flags else "CLEAN",
        })

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(CUR / "s5_redteam_pit_audit.csv", index=False)
    print(f"[PIT AUDIT DONE] rows={len(out_df)}")
    print(out_df["track"].value_counts().to_string())
    flagged = out_df[out_df["redteam_flags"] != "CLEAN"]
    print(f"\n[FLAGGED ROWS n={len(flagged)}]")
    if not flagged.empty:
        print(flagged[["track", "source_rule", "kind", "buy_date", "code6", "name", "redteam_flags"]].to_string(index=False))
    print("\n[S1C 6 TRADES 5M + TOX CHECK]")
    s1c = out_df[(out_df["sid"] == "s_1to2") & (out_df["kind"] == "EXIT_MOD")]
    print(s1c[["buy_date", "exit_date", "code6", "name", "var_ret80%", "s1c_indep_ret80%", "s1c_has_5m", "s1c_c935", "s1c_o940", "s1c_dt_px", "tox_pre_exit", "tox_post0925_leak", "redteam_flags"]].to_string(index=False))


if __name__ == "__main__":
    main()
