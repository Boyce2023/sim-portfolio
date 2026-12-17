#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w6_kline_cases.py — 24 cross-worker representative cases for independent raw K-line & notice audit."""
from __future__ import annotations

# (worker, strategy, buy_date, code6, role_note, metric_kind)
CASES_24: list[tuple[str, str, str, str, str, str]] = [
    ("W1", "s_3to4", "2023-08-03", "002084", "W1_zt20eq1_pen10_miskill_002084", "zt20"),
    ("W1", "s_2to3", "2024-06-21", "603496", "W1_shallow_slow_loser_603496", "ret20"),
    ("W1", "s_20cm_l1_lowopen", "2023-05-12", "300637", "W1_stepup20_gt5_miskill_300637", "ret20"),
    ("W1", "s_1to2", "2025-12-03", "603216", "W1_nozt15_miskill_603216", "zt20"),
    ("W2", "s_high", "2025-02-13", "000818", "W2_CProt_aiTop2_winner_000818", "rd076"),
    ("W2", "s_20cm_l1_lowopen", "2025-08-05", "301357", "W2_CProt_aiTop2_winner_301357", "rd076"),
    ("W2", "s_5ban", "2026-08-27", "000017", "W2_protect_5ban_000017", "rd076"),
    ("W2", "s_20cm_l1_lowopen", "2026-09-29", "688244", "W2_TechA_promo_688244", "rd076"),
    ("W3", "s_20cm_l4_v11", "2025-04-15", "300651", "W3_F061_nonmargin_loser_300651", "margin"),
    ("W3", "s_20cm_l4_v11", "2026-08-05", "688808", "W3_tox90_forecast_miskill_688808", "tox"),
    ("W3", "s_20cm_l4_v11", "2026-10-22", "688500", "W3_tox90_term_miskill_688500", "tox"),
    ("W3", "s_20cm_l2_inst", "2025-07-16", "300502", "W3_vs_W5_300502_perm_done_tox", "tox"),
    ("W4", "s_4to5", "2026-04-22", "600961", "W4_4to5_impair_miskill_600961", "tox"),
    ("W4", "s_4to5", "2025-03-07", "603700", "W4_4to5_true_jianchi_loser_603700", "tox"),
    ("W4", "s_abn12", "2025-04-18", "600610", "W4_abn12_S4_lt13T_winner_600610", "open"),
    ("W4", "s_5ban", "2026-12-15", "000721", "W4_5ban_yizi3_loser_000721", "yizi"),
    ("W5", "s_1to2", "2022-02-24", "002354", "W5_1to2_S1c_IS_parity_002354", "open"),
    ("W5", "s_2to3", "2026-12-03", "603711", "W5_2to3_C2_survey20_loser_603711", "open"),
    ("W5", "s_20cm_l2_inst", "2025-08-07", "301076", "W5_L2_tox_A_301076", "tox"),
    ("W5", "s_20cm_l2_inst", "2026-07-02", "688728", "W5_L2_tox_D_pledge_688728", "tox"),
    ("W7", "s_4to5", "2025-05-29", "002366", "W7_thufri_qsell_collapse_002366", "open"),
    ("W8", "s_20cm_l4_v11", "2025-06-11", "300804", "W8_L4_F01_drop_winner_300804", "open"),
    ("W9", "s_20cm_l1_lowopen", "2025-09-02", "300324", "W9_L1_dP2_flip_crowded_loser_300324", "open"),
    ("W9", "s_20cm_l1_lowopen", "2022-03-11", "300261", "W9_L1_dP2_flip_winner_300261", "open"),
]
