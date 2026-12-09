#!/opt/homebrew/bin/python3.13
"""Stage 1: Complete 100-post audit & before/after return attribution for Core-6 vs Anti-5."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
BASE = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock")
OUT = BASE / "rd_tgb_core6_reverse_engineer_20261209"
TGB = BASE / "taoguba_kol_backtest_20261209"
SFC_PQ = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
IDX5_FP = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/sandbox_lab/index_klines_5y_cache.json"

NAME_ALIASES = {"创意信息": "300366", "美晨生态": "300237", "汇洲智能": "002122", "天圣制药": "002872"}


def load_hs300_d2():
    with open(IDX5_FP, encoding="utf-8") as f:
        d = json.load(f)["sh000300"]
    rows = [{"d": k, "c": float(v["close"] if isinstance(v, dict) else v)} for k, v in sorted(d.items())]
    hdf = pd.DataFrame(rows)
    hdf["hs300_d2"] = hdf["c"].shift(-1) / hdf["c"].shift(1) - 1.0
    return dict(zip(hdf["d"], hdf["hs300_d2"].fillna(0.0)))


def calc_metrics(sub: pd.DataFrame, label: str, kol: str) -> dict:
    nb = sub[~sub["open_zt"]].dropna(subset=["d2_oc"]).copy()
    if len(nb) == 0:
        return {"kol": kol, "bucket": label, "all_n": len(sub), "days": 0, "trades": 0, "yizi%": round(sub["open_zt"].mean()*100, 1) if len(sub) else 0}
    n80 = nb["d2_oc"] - 0.0080
    n30 = nb["d2_oc"] - 0.0030
    day = nb.groupby("buy_d", as_index=False).agg(d2=("d2_oc", "mean"), hs=("hs300_d2", "first"))
    ew80 = day["d2"] - 0.0080
    wins, loss = n80[n80 > 0], n80[n80 <= 0]
    plr = float(wins.mean() / abs(loss.mean())) if len(wins) and len(loss) and loss.mean() != 0 else np.nan
    return {
        "kol": kol, "bucket": label,
        "all_n": len(sub), "days": int(nb["buy_d"].nunique()), "trades": len(nb),
        "yizi%": round(sub["open_zt"].mean() * 100, 1),
        "d1_oc%": round(nb["d1_oc"].mean() * 100, 2),
        "d2_80%": round(n80.mean() * 100, 2),
        "d2_30%": round(n30.mean() * 100, 2),
        "ew_80%": round(ew80.mean() * 100, 2),
        "ex300_80%": round((ew80 - day["hs"]).mean() * 100, 2),
        "win_80%": round((n80 > 0).mean() * 100, 1),
        "plr_80": round(plr, 2) if pd.notna(plr) else np.nan,
        "bigloss7%": round((n80 < -0.07).mean() * 100, 1),
        "d5_80%": round((nb["d5_oc"].dropna() - 0.0080).mean() * 100, 2) if nb["d5_oc"].notna().any() else np.nan,
    }


def main():
    df = pd.read_parquet(TGB / "core6_vs_anti5_pit_features.parquet")
    aud = json.loads((OUT / "audit_overrides.json").read_text(encoding="utf-8"))
    missed = json.loads((OUT / "missed_genuine_forward.json").read_text(encoding="utf-8"))["extra_fwd_names_by_pid"]
    hs300_map = load_hs300_d2()

    sfc = pd.read_parquet(SFC_PQ, columns=[
        "date", "code6", "name", "mkt", "open", "close", "pre_close", "adj_close",
        "qfq_factor", "ret", "open_ret", "intraday_ret", "is_zt", "is_yizi", "streak"
    ], filters=[("date", ">=", "2026-09-01")]).sort_values(["code6", "date"]).reset_index(drop=True)
    sfc["adj_open"] = sfc["open"] / sfc["qfq_factor"]
    sfc["d1_oc"] = sfc["adj_close"] / sfc["adj_open"] - 1.0
    sfc["d2_oc"] = sfc.groupby("code6")["adj_close"].shift(-1) / sfc["adj_open"] - 1.0
    sfc["d5_oc"] = sfc.groupby("code6")["adj_close"].shift(-4) / sfc["adj_open"] - 1.0
    sfc["lim"] = np.where(sfc["code6"].str.startswith(("300", "301", "688", "689")), 0.195,
                 np.where(sfc["code6"].str.startswith(("920", "43", "83", "87")), 0.295, 0.095))
    sfc["open_zt"] = sfc["open_ret"] >= sfc["lim"]
    sfc_idx = sfc.set_index(["code6", "date"])

    n2c = dict(NAME_ALIASES)
    for _, r in sfc[sfc["date"] >= "2026-10-01"].drop_duplicates("code6").iterrows():
        nm = str(r["name"]).replace("*ST", "").replace("ST", "").replace(" ", "")
        n2c[nm] = r["code6"]

    c6 = df[df["group"] == "core6"].copy()
    tags, reasons = [], []
    for _, r in c6.iterrows():
        pid, code = r["pid"], r["c6"]
        key = f"{pid}|{code}"
        if pid in aud["fp_by_pid"]:
            tags.append(aud["fp_by_pid"][pid]["all_fp"])
            reasons.append(aud["fp_by_pid"][pid]["note"])
        elif key in aud["row_overrides"]:
            t, rs = aud["row_overrides"][key]
            tags.append(t); reasons.append(rs)
        else:
            tags.append("STRICT_FWD"); reasons.append("Explicit forward/morning call")
    c6["audit_tag"] = tags
    c6["audit_reason"] = reasons
    c6["open_zt"] = c6["is_yizi"]
    c6["hs300_d2"] = c6["buy_d"].map(hs300_map).fillna(c6["hs300_d2"])
    c6.to_csv(OUT / "stage1_v3_audited_257.csv", index=False)

    # Build expanded clean forward pool (existing STRICT_FWD/HOLD_CONT/ANCHOR + missed genuine forward)
    pid_meta = c6[["kol", "uid", "pid", "title", "pub_dt", "buy_d", "ym"]].drop_duplicates("pid").set_index("pid")
    seen = set(zip(c6["pid"], c6["c6"]))
    extra_rows = []
    for pid, names in missed.items():
        if pid not in pid_meta.index:
            continue
        pm = pid_meta.loc[pid]
        buy_d = pm["buy_d"]
        for nm in names:
            code = n2c.get(nm)
            if not code:
                print("UNRESOLVED NAME:", pid, nm); continue
            if (pid, code) in seen:
                continue
            seen.add((pid, code))
            if (code, buy_d) not in sfc_idx.index:
                print("NO PRICE:", pid, buy_d, nm, code); continue
            px = sfc_idx.loc[(code, buy_d)]
            if isinstance(px, pd.DataFrame): px = px.iloc[0]
            extra_rows.append({
                "kol": pm["kol"], "uid": pm["uid"], "pid": pid, "title": pm["title"],
                "pub_dt": pm["pub_dt"], "buy_d": buy_d, "ym": pm["ym"], "c6": code,
                "stock_name": str(px["name"]), "open_zt": bool(px["open_zt"]),
                "dead_yizi": bool(px["is_yizi"]), "gap": float(px["open_ret"]),
                "d1_oc": float(px["d1_oc"]),
                "d2_oc": float(px["d2_oc"]) if pd.notna(px["d2_oc"]) else np.nan,
                "d5_oc": float(px["d5_oc"]) if pd.notna(px["d5_oc"]) else np.nan,
                "hs300_d2": float(hs300_map.get(buy_d, 0.0)),
                "audit_tag": "STRICT_FWD_MISSED", "audit_reason": "Missed by V3 parser; explicit in post",
                "source": "EXTRA_FROM_FULLTEXT",
            })
    base_clean = c6[["kol", "uid", "pid", "title", "pub_dt", "buy_d", "ym", "c6", "stock_name",
                     "open_zt", "gap", "d1_oc", "d2_oc", "d5_oc", "hs300_d2", "audit_tag", "audit_reason"]].copy()
    base_clean["source"] = "V3_PARQUET"
    full_pool = pd.concat([base_clean, pd.DataFrame(extra_rows)], ignore_index=True)
    full_pool.to_parquet(OUT / "stage1_core6_complete_audited.parquet", index=False)
    full_pool.to_csv(OUT / "stage1_core6_complete_audited.csv", index=False)

    # Summarize before vs after per KOL
    summary = []
    for kol, g in full_pool.groupby("kol"):
        v3 = g[g["source"] == "V3_PARQUET"]
        sf_v3 = v3[v3["audit_tag"] == "STRICT_FWD"]
        sf_all = g[g["audit_tag"].isin(["STRICT_FWD", "STRICT_FWD_MISSED"])]
        act_all = g[g["audit_tag"].isin(["STRICT_FWD", "STRICT_FWD_MISSED", "HOLD_CONT"])]
        anc = g[g["audit_tag"] == "ANCHOR_WATCH"]
        fps = v3[v3["audit_tag"].str.startswith("FALSE_POS")]
        for lbl, sub in [
            ("1_V3_Orig", v3), ("2_V3_StrictFwd", sf_v3), ("3_Full_StrictFwd", sf_all),
            ("4_Full_Fwd+Hold", act_all), ("5_AnchorWatch", anc), ("6_V3_FalsePos", fps)
        ]:
            summary.append(calc_metrics(sub, lbl, kol))
    # Anti5 reference
    a5 = df[df["group"] == "anti5"].copy()
    a5["open_zt"] = a5["is_yizi"]
    a5["hs300_d2"] = a5["buy_d"].map(hs300_map).fillna(a5["hs300_d2"])
    summary.append(calc_metrics(a5, "0_Anti5_Pool", "ALL_ANTI5"))
    summary.append(calc_metrics(full_pool[full_pool["source"] == "V3_PARQUET"], "1_V3_Orig", "ALL_CORE6"))
    summary.append(calc_metrics(full_pool[full_pool["audit_tag"].isin(["STRICT_FWD", "STRICT_FWD_MISSED"])], "3_Full_StrictFwd", "ALL_CORE6"))
    summary.append(calc_metrics(full_pool[full_pool["audit_tag"].isin(["STRICT_FWD", "STRICT_FWD_MISSED", "HOLD_CONT"])], "4_Full_Fwd+Hold", "ALL_CORE6"))
    summary.append(calc_metrics(full_pool[full_pool["audit_tag"].str.startswith("FALSE_POS")], "6_V3_FalsePos", "ALL_CORE6"))

    sdf = pd.DataFrame(summary)
    sdf.to_csv(OUT / "stage1_kol_before_after.csv", index=False)
    print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
