#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0a_enrich_s41.py — Enrich all S41/Tier0 datasets with exact PIT abnormal/reg flags."""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _wave1c_lib as wlib  # noqa: E402


def main() -> None:
    t0 = time.time()
    sfc_d = pd.read_parquet(wlib.SFC_PQ, columns=["date"])
    all_dts = sorted(sfc_d["date"].astype(str).str[:10].unique())
    prev_m = {all_dts[i]: all_dts[i - 1] for i in range(1, len(all_dts))}

    bundle = pickle.load(open(wlib.C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    pairs: list[tuple[str, str]] = []
    for df in (bundle["df30_9"], bundle["df80_9"]):
        for _, r in df.iterrows():
            bd = str(r["buy_date"])[:10]
            sd = prev_m.get(bd, "")
            for c6 in str(r["code6"]).split("|"):
                if c6:
                    pairs.append((sd, c6.zfill(6)))
    for df in (bundle["df_5b"], bundle["df_d20"]):
        for _, r in df.iterrows():
            pairs.append((str(r["signal_date"])[:10], str(r["code6"]).zfill(6)))

    abn_map_df = wlib.compute_pit_abn_for_pairs(pairs)
    abn_idx = abn_map_df.set_index(["sig_date", "code6"]).to_dict("index")

    def _attach(df_in: pd.DataFrame, is_tier0: bool = False) -> pd.DataFrame:
        d = df_in.copy()
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["sig_date"] = d["signal_date"].astype(str).str[:10] if is_tier0 else d["buy_date"].map(prev_m)
        sp10, sp30, rr_l, rl_l, hl_l, zd_l, zj_l = [], [], [], [], [], [], []
        miss = 0
        for _, r in d.iterrows():
            sd = str(r["sig_date"])[:10]
            codes = [c.zfill(6) for c in str(r["code6"]).split("|") if c]
            recs = []
            for c in codes:
                rec = abn_idx.get((sd, c))
                if rec is None:
                    miss += 1
                else:
                    recs.append(rec)
            sp10.append(min((x["space_10d100_t1"] for x in recs), default=100.0))
            sp30.append(min((x["space_30d200_t1"] for x in recs), default=200.0))
            rr_l.append(max((int(x["reg_risk_10d"]) for x in recs), default=0))
            rl_l.append(max((int(x["reg_letter_10d"]) for x in recs), default=0))
            hl_l.append(max((int(x["halt_10d"]) for x in recs), default=0))
            zd_l.append(any(bool(x["zdjk_active"]) for x in recs))
            zj_l.append(any(bool(x["zdjk_json_same_dt"]) for x in recs))
        d["space_10d100_t1"] = sp10
        d["space_30d200_t1"] = sp30
        d["reg_risk_10d"] = rr_l
        d["reg_letter_10d"] = rl_l
        d["halt_10d"] = hl_l
        d["zdjk_active"] = zd_l
        d["zdjk_json_same_dt"] = zj_l
        print(f"  attached is_t0={is_tier0} rows={len(d)} miss={miss}", flush=True)
        return d

    out = {
        "df30_9": _attach(bundle["df30_9"], False),
        "df80_9": _attach(bundle["df80_9"], False),
        "df_5b": _attach(bundle["df_5b"], True),
        "df_d20": _attach(bundle["df_d20"], True),
        "abn_pairs_df": abn_map_df,
    }
    pickle.dump(out, open(wlib.CACHE_DIR / "s41_enriched_with_abn.pkl", "wb"))
    print(f"[step0a DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
