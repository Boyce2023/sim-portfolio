

def apply_table2_variant(
    df: pd.DataFrame,
    leg: str,
    var_name: str,
    dev_q: dict[str, float],
    thr_uni: float = 70.0,
    vp: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, int, pd.DataFrame]:
    """Apply Table 2 / Siphon variant independently on ONE leg."""
    p = vp or {}
    s0 = df["score_uni"].to_numpy(float).copy()
    s = s0.copy()
    t4 = df["t4_pct"].to_numpy(float)
    mb = df["mkt_big_core_net"].to_numpy(float)
    mask = np.ones(len(df), dtype=bool)
    trig = 0

    def _run_token(tok: str) -> None:
        nonlocal s, mask, trig
        if tok == "BASE":
            return
        if tok == "A1_Hard50":
            c = p.get("t4_cut50", 0.50)
            m = t4 >= c
            trig += int((~m).sum())
            mask &= m
        elif tok == "A2_Hard40":
            c = p.get("t4_cut40", 0.40)
            m = t4 >= c
            trig += int((~m).sum())
            mask &= m
        elif tok.startswith("A3_SoftPen"):
            pen = p.get("pen_a3", float(tok.replace("A3_SoftPen", "")))
            c = p.get("t4_cut50", 0.50)
            hit = t4 < c
            trig += int(hit.sum())
            s = s - np.where(hit, pen, 0.0)
        elif tok.startswith("A4_LinearTilt"):
            w = p.get("w_tilt", float(tok.replace("A4_LinearTilt", "")))
            c = p.get("t4_cut50", 0.50)
            trig += int(len(df))
            s = s + (t4 - c) * w
        elif tok.startswith("B1_SiphonPen_"):
            _, _, qk, pen_s = tok.split("_")
            pen = p.get("pen_b1", float(pen_s))
            q_thr = dev_q[qk] * p.get("q_mult", 1.0)
            hit = mb > q_thr
            trig += int(hit.sum())
            s = s - np.where(hit, pen, 0.0)
        elif tok.startswith("B2_InvertU_"):
            _, _, band, pen_s = tok.split("_")
            pen = p.get("pen_b2", float(pen_s))
            ql_k, qh_k = ("q33", "q67") if band == "3367" else ("q20", "q80")
            q_lo = dev_q[ql_k] * p.get("q_lo_mult", 1.0)
            q_hi = dev_q[qh_k] * p.get("q_hi_mult", 1.0)
            hit = (mb < q_lo) | (mb > q_hi)
            trig += int(hit.sum())
            s = s - np.where(hit, pen, 0.0)
        else:
            raise ValueError(f"Unknown variant token: {tok}")

    for part in var_name.split("+"):
        _run_token(part)

    keep = (s >= thr_uni) & mask
    f = df[keep].copy()
    f["_sc_var"] = s[keep]
    promoted_mask = (s0 < thr_uni) & keep
    promoted_df = df[promoted_mask].copy()
    if not promoted_df.empty:
        promoted_df["_sc_var"] = s[promoted_mask]

    out = pd.DataFrame({
        "dt": f["dt"], "exit_dt": f["ed_use"], "hhmm": 925, "c6": f["c6"],
        "name": f["name"], "ret_gross": (1.0 + f["ret_use"]) / (1.0 - 0.003) - 1.0,
        "score": f["_sc_var"], "tie_bps": f["tie_bps"],
        "buy_ao": f["adj_open"], "leg": leg,
        "prev_float_mv_yi": f["prev_float_mv_yi"], "prev_zt_cnt_20d": f["prev_zt_cnt_20d"],
        "t4_pct": f["t4_pct"], "mkt_big_core_net": f["mkt_big_core_net"],
    })
    out = out.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    return out.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True), trig, promoted_df
