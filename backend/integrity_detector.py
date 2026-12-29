"""
Détecteur Statistique d'Anomalies de Marché & Risque d'Intégrité — SportsPredictor Pro
Inspiré des méthodes publiques de surveillance (Sportradar UFDS, IBIA, arXiv 2605.30209, PMC 10948790).

IMPORTANT :
  - Un signal d'anomalie NE PROUVE JAMAIS qu'un match est truqué ! La majorité des chutes de cotes
    proviennent de blessures, rotations d'effectif, météo ou informations légitimes d'avant-match.
  - Objectif : REPÉRER et EXCLURE les matchs statistiquement anormaux / à forte asymétrie
    d'information avant de parier, et tester rigoureusement si ce filtre améliore la précision.
"""
import glob
import json
import math
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.metrics import log_loss

warnings.filterwarnings("ignore")

FB_DIR = "/home/antigravity/sports_lab/data/football"
FIX_CSV = "/home/antigravity/sports_predictor_app/cache/fixtures.csv"
OUT_JSON = "/home/antigravity/sports_lab/results_integrity.json"


def _devig3(h, d, a):
    s = (1.0 / h) + (1.0 / d) + (1.0 / a)
    return (1.0 / h) / s, (1.0 / d) / s, (1.0 / a) / s, s - 1.0


def _devig2(o, u):
    s = (1.0 / o) + (1.0 / u)
    return (1.0 / o) / s, (1.0 / u) / s, s - 1.0


def load_fb_odds():
    dfs = []
    for p in sorted(glob.glob(os.path.join(FB_DIR, "*.csv"))):
        lg, season = os.path.basename(p).replace(".csv", "").split("_")
        df = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
        df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "Date"]).copy()
        df["League"] = lg
        df["Season"] = season
        df["DateParsed"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
        df = df.dropna(subset=["DateParsed"])
        dfs.append(df)
    full = pd.concat(dfs, ignore_index=True)
    cols = [
        "FTHG", "FTAG", "HTHG", "HTAG", "HST", "AST", "HS", "AS", "HR", "AR", "HY", "AY",
        "PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA",
        "AvgH", "AvgD", "AvgA", "AvgCH", "AvgCD", "AvgCA",
        "MaxH", "MaxD", "MaxA", "MaxCH", "MaxCD", "MaxCA",
        "BFEH", "BFED", "BFEA", "BFECH", "BFECD", "BFECA",
        "P>2.5", "P<2.5", "PC>2.5", "PC<2.5", "Avg>2.5", "Avg<2.5", "AvgC>2.5", "AvgC<2.5",
    ]
    for c in cols:
        if c in full.columns:
            full[c] = pd.to_numeric(full[c], errors="coerce")

    # Best opening and closing odds
    full["OpenH"] = full["PSH"].fillna(full["AvgH"])
    full["OpenD"] = full["PSD"].fillna(full["AvgD"])
    full["OpenA"] = full["PSA"].fillna(full["AvgA"])
    full["CloseH"] = full["PSCH"].fillna(full["AvgCH"])
    full["CloseD"] = full["PSCD"].fillna(full["AvgCD"])
    full["CloseA"] = full["PSCA"].fillna(full["AvgCA"])
    full["OpenO25"] = full["P>2.5"].fillna(full["Avg>2.5"])
    full["OpenU25"] = full["P<2.5"].fillna(full["Avg<2.5"])
    full["CloseO25"] = full["PC>2.5"].fillna(full["AvgC>2.5"])
    full["CloseU25"] = full["PC<2.5"].fillna(full["AvgC<2.5"])

    full = full.dropna(subset=["OpenH", "OpenD", "OpenA", "CloseH", "CloseD", "CloseA"]).copy()
    oh, od, oa, v_open = _devig3(full["OpenH"], full["OpenD"], full["OpenA"])
    ch, cd, ca, v_close = _devig3(full["CloseH"], full["CloseD"], full["CloseA"])
    full["op_H"], full["op_D"], full["op_A"], full["vig_open"] = oh, od, oa, v_open
    full["cl_H"], full["cl_D"], full["cl_A"], full["vig_close"] = ch, cd, ca, v_close

    # Line movement features (PRE-MATCH)
    full["dp_H"] = full["cl_H"] - full["op_H"]
    full["dp_D"] = full["cl_D"] - full["op_D"]
    full["dp_A"] = full["cl_A"] - full["op_A"]
    full["max_abs_dp"] = np.maximum.reduce([full["dp_H"].abs(), full["dp_D"].abs(), full["dp_A"].abs()])

    # Relative drop toward UNDERDOG (suspicious when a longshot gets heavily backed!)
    full["open_underdog_side"] = np.where(full["op_H"] < full["op_A"], 0, 2)
    full["dog_dp"] = np.where(full["open_underdog_side"] == 2, full["dp_A"], full["dp_H"])

    # Over/Under 2.5 movement
    m_ou = full["OpenO25"].notna() & full["OpenU25"].notna() & full["CloseO25"].notna() & full["CloseU25"].notna()
    full["dp_O25"] = 0.0
    if m_ou.any():
        oo, _, _ = _devig2(full.loc[m_ou, "OpenO25"], full.loc[m_ou, "OpenU25"])
        co, _, _ = _devig2(full.loc[m_ou, "CloseO25"], full.loc[m_ou, "CloseU25"])
        full.loc[m_ou, "dp_O25"] = co - oo

    # Bookmaker dispersion (Max vs Avg closing spread — huge spread = market disagreement / slow book!)
    disp_h = (full["MaxCH"] - full["AvgCH"]).abs() / full["AvgCH"]
    disp_d = (full["MaxCD"] - full["AvgCD"]).abs() / full["AvgCD"]
    disp_a = (full["MaxCA"] - full["AvgCA"]).abs() / full["AvgCA"]
    full["book_disp"] = np.maximum.reduce([disp_h.fillna(0), disp_d.fillna(0), disp_a.fillna(0)])
    full["vig_jump"] = (full["vig_close"] - full["vig_open"]).abs()
    full["y_1x2"] = full["FTR"].map({"H": 0, "D": 1, "A": 2})

    # Post-match forensic features (NOT used for pre-match filtering!)
    p_actual_open = np.where(full["y_1x2"] == 0, full["op_H"], np.where(full["y_1x2"] == 1, full["op_D"], full["op_A"]))
    full["surprise_nll"] = -np.log(np.clip(p_actual_open, 1e-4, 1.0))
    # Steam confirmed by unlikely result (classic UFDS forensic red flag)
    dp_actual = np.where(full["y_1x2"] == 0, full["dp_H"], np.where(full["y_1x2"] == 1, full["dp_D"], full["dp_A"]))
    full["dp_actual"] = dp_actual
    full["red_cards"] = full["HR"].fillna(0) + full["AR"].fillna(0)
    # Shot-on-target dominance mismatch: team won despite huge SoT deficit
    sot_diff = full["HST"].fillna(0) - full["AST"].fillna(0)
    goal_diff = full["FTHG"] - full["FTAG"]
    full["sot_goal_mismatch"] = np.abs(goal_diff - 0.30 * sot_diff)
    return full.sort_values(["DateParsed", "League"]).reset_index(drop=True)


def compute_prematch_anomaly_scores(df):
    """
    Algorithme 1 : Score de Risque d'Anomalie PRÉ-MATCH (0-100) combinant :
      - Z-score du mouvement maximal de ligne (ouverture -> clôture)
      - Z-score de la chute sur l'outsider ou le nul
      - Z-score de la dispersion inter-bookmakers (Max vs Avg)
      - Z-score du saut de marge (vig_close - vig_open)
      - Isolation Forest (ML non supervisé)
    Entraîné strictement sur 2021-2023 et appliqué hors échantillon sur 2023-2026 !
    """
    feats = ["max_abs_dp", "dog_dp", "dp_O25", "book_disp", "vig_jump"]
    train = df[df["Season"].isin(["2122", "2223"])].copy()
    X_tr = train[feats].fillna(0).values
    X_all = df[feats].fillna(0).values

    # Fit z-score scalers strictly on train
    mu = X_tr.mean(axis=0)
    sd = np.maximum(X_tr.std(axis=0), 1e-6)
    Z = (X_all - mu) / sd
    df["z_line_move"] = Z[:, 0]
    df["z_dog_steam"] = np.maximum(Z[:, 1], 0)
    df["z_ou_move"] = np.abs(Z[:, 2])
    df["z_book_disp"] = np.maximum(Z[:, 3], 0)
    df["z_vig_jump"] = np.maximum(Z[:, 4], 0)

    tr_mask = df["Season"].isin(["2122", "2223"]).values
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    iso.fit(Z[tr_mask])
    # Convert decision_function (lower = more anomalous) to 0..100 using train-only bounds
    raw_iso = -iso.decision_function(Z)
    lo, hi = np.quantile(raw_iso[tr_mask], [0.05, 0.995])
    df["iso_score"] = np.clip((raw_iso - lo) / max(hi - lo, 1e-6) * 100.0, 0.0, 100.0)

    # Transparent composite Risk Score (0-100)
    z_comp = (
        0.32 * np.maximum(df["z_line_move"], 0)
        + 0.20 * df["z_dog_steam"]
        + 0.16 * df["z_ou_move"]
        + 0.18 * df["z_book_disp"]
        + 0.14 * df["z_vig_jump"]
    )
    # Blend 50% parametric z-composite + 50% IsolationForest
    df["pre_risk_score"] = np.clip(0.50 * np.clip(z_comp * 22.0, 0, 100) + 0.50 * df["iso_score"], 0, 100)

    # Post-match Forensic Anomaly Score (for auditing past suspicious outliers ONLY)
    df["forensic_score"] = np.clip(
        0.45 * df["pre_risk_score"]
        + 0.30 * np.clip(df["dp_actual"] * 700.0, 0, 100)  # huge pre-match drop that actually WON!
        + 0.15 * np.clip((df["surprise_nll"] - 1.2) * 35.0, 0, 100)
        + 0.10 * np.clip((df["sot_goal_mismatch"] - 1.5) * 25.0, 0, 100),
        0, 100,
    )
    return df, {"mu": mu.tolist(), "sd": sd.tolist(), "feats": feats}


def scan_live_fixtures():
    """Scanne les 31 matchs à venir de fixtures.csv (Betfair vs Avg vs Max + marge)."""
    if not os.path.exists(FIX_CSV):
        return []
    df = pd.read_csv(FIX_CSV, encoding="utf-8-sig", low_memory=False)
    df = df.dropna(subset=["HomeTeam", "AwayTeam", "AvgH", "AvgD", "AvgA"]).copy()
    for c in ["AvgH", "AvgD", "AvgA", "MaxH", "MaxD", "MaxA", "BFEH", "BFED", "BFEA", "B365H", "B365D", "B365A"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["Div"].isin(["E0", "E1", "SP1", "I1", "D1", "F1", "P1", "SC0"])].copy()
    results = []
    for _, r in df.iterrows():
        _, _, _, vig_avg = _devig3(r["AvgH"], r["AvgD"], r["AvgA"])
        disp_max = max(
            abs(r["MaxH"] - r["AvgH"]) / r["AvgH"] if pd.notna(r.get("MaxH")) else 0,
            abs(r["MaxD"] - r["AvgD"]) / r["AvgD"] if pd.notna(r.get("MaxD")) else 0,
            abs(r["MaxA"] - r["AvgA"]) / r["AvgA"] if pd.notna(r.get("MaxA")) else 0,
        )
        bfe_gap = 0.0
        if pd.notna(r.get("BFEH")) and pd.notna(r.get("BFED")) and pd.notna(r.get("BFEA")):
            ah, ad, aa, _ = _devig3(r["AvgH"], r["AvgD"], r["AvgA"])
            bh, bd, ba, _ = _devig3(r["BFEH"], r["BFED"], r["BFEA"])
            bfe_gap = max(abs(bh - ah), abs(bd - ad), abs(ba - aa))
        # Risk heuristic (0-100) using spread, exchange lag, and elevated bookmaker margin
        risk = min(100.0, max(0.0, (disp_max * 280.0) + (bfe_gap * 650.0) + max(0.0, (vig_avg - 0.045) * 400.0)))
        flag = "Normal" if risk < 35 else ("Vigilance" if risk < 55 else "Anomalie forte (à vérifier)")
        results.append({
            "league": str(r["Div"]),
            "date": str(r["Date"]),
            "time": str(r.get("Time", "")),
            "home": str(r["HomeTeam"]),
            "away": str(r["AwayTeam"]),
            "vig_pct": round(float(vig_avg * 100), 2),
            "max_vs_avg_pct": round(float(disp_max * 100), 2),
            "bfe_vs_avg_pts": round(float(bfe_gap * 100), 2),
            "risk_score": round(float(risk), 1),
            "status": flag,
        })
    results.sort(key=lambda x: -x["risk_score"])
    return results


def main():
    df = load_fb_odds()
    print(f"Loaded {len(df)} matches with Open+Close odds ({df['DateParsed'].min().date()} -> {df['DateParsed'].max().date()})")
    df, scaler = compute_prematch_anomaly_scores(df)

    # Strictly out-of-sample evaluation (2023-24 -> 2026-27)
    test = df[~df["Season"].isin(["2122", "2223"])].copy()
    p_cl = test[["cl_H", "cl_D", "cl_A"]].values
    p_op = test[["op_H", "op_D", "op_A"]].values
    y = test["y_1x2"].values

    # 1. Effect of EXCLUDING high-anomaly matches on model/market accuracy & log-loss!
    filter_impact = []
    for label, mask in [
        ("Tous les matchs (aucun filtre)", np.ones(len(test), dtype=bool)),
        ("Sains (exclu top 5% anomalies)", test["pre_risk_score"] < np.quantile(test["pre_risk_score"], 0.95)),
        ("Très sains (exclu top 15% anomalies)", test["pre_risk_score"] < np.quantile(test["pre_risk_score"], 0.85)),
        ("Uniquement Top 5% Anomalies", test["pre_risk_score"] >= np.quantile(test["pre_risk_score"], 0.95)),
        ("Uniquement Top 1% Anomalies extrêmes", test["pre_risk_score"] >= np.quantile(test["pre_risk_score"], 0.99)),
    ]:
        sub = test[mask]
        ps = sub[["cl_H", "cl_D", "cl_A"]].values
        po = sub[["op_H", "op_D", "op_A"]].values
        ys = sub["y_1x2"].values
        ll_cl = float(log_loss(ys, ps, labels=[0, 1, 2]))
        ll_op = float(log_loss(ys, po, labels=[0, 1, 2]))
        acc = float((np.argmax(ps, axis=1) == ys).mean() * 100)
        # Check flat-stake betting ROI on favorite
        fav_idx = np.argmax(ps, axis=1)
        fav_odds = np.where(fav_idx == 0, sub["CloseH"], np.where(fav_idx == 1, sub["CloseD"], sub["CloseA"]))
        prof_fav = np.where(ys == fav_idx, fav_odds - 1.0, -1.0)
        filter_impact.append({
            "segment": label,
            "n": int(len(sub)),
            "logloss_open": round(ll_op, 4),
            "logloss_close": round(ll_cl, 4),
            "ll_gain_open_to_close": round(ll_op - ll_cl, 4),
            "accuracy_pct": round(acc, 2),
            "avg_max_dp_pct": round(float(sub["max_abs_dp"].mean() * 100), 2),
            "avg_book_disp_pct": round(float(sub["book_disp"].mean() * 100), 2),
            "roi_favorite_pct": round(float(prof_fav.mean() * 100), 2),
        })

    # 2. Can abnormal PRE-MATCH steam toward the UNDERDOG predict an upset?
    # Test backing the underdog at OPENING vs CLOSING odds when dog_dp is high!
    dog_steam_test = []
    for label, thr in [
        ("Gros mouvement vers outsider (Δp ≥ +5%)", 0.05),
        ("Mouvement fort vers outsider (Δp ≥ +3%)", 0.03),
        ("Mouvement normal outsider (-1% à +1%)", None),
    ]:
        if thr is not None:
            sub = test[test["dog_dp"] >= thr]
        else:
            sub = test[(test["dog_dp"] >= -0.01) & (test["dog_dp"] <= 0.01)]
        if len(sub) < 20:
            continue
        dog_side = sub["open_underdog_side"].values
        win = (sub["y_1x2"].values == dog_side)
        op_o = np.where(dog_side == 2, sub["OpenA"], sub["OpenH"])
        cl_o = np.where(dog_side == 2, sub["CloseA"], sub["CloseH"])
        prof_op = np.where(win, op_o - 1.0, -1.0)
        prof_cl = np.where(win, cl_o - 1.0, -1.0)
        p_op = 2 * (1 - stats.norm.cdf(abs(prof_op.mean() / (prof_op.std(ddof=1) / math.sqrt(len(prof_op))))))
        p_cl = 2 * (1 - stats.norm.cdf(abs(prof_cl.mean() / (prof_cl.std(ddof=1) / math.sqrt(len(prof_cl))))))
        dog_steam_test.append({
            "segment": label,
            "n": int(len(sub)),
            "win_pct": round(float(win.mean() * 100), 2),
            "avg_open_prob_pct": round(float(np.where(dog_side == 2, sub["op_A"], sub["op_H"]).mean() * 100), 2),
            "roi_at_open_pct": round(float(prof_op.mean() * 100), 2),
            "p_val_open": round(float(p_op), 4),
            "roi_at_close_pct": round(float(prof_cl.mean() * 100), 2),
            "p_val_close": round(float(p_cl), 4),
        })

    # 2b. Draw steam check (dp_D >= +2.5% or +4%)
    draw_steam_test = []
    for label, thr in [
        ("Chute forte sur le nul (Δp_D ≥ +3%)", 0.03),
        ("Chute modérée sur le nul (Δp_D ≥ +2%)", 0.02),
        ("Nul stable (-1% à +1%)", None),
    ]:
        sub = test[test["dp_D"] >= thr] if thr is not None else test[(test["dp_D"] >= -0.01) & (test["dp_D"] <= 0.01)]
        if len(sub) < 20:
            continue
        win = (sub["y_1x2"].values == 1)
        prof_op = np.where(win, sub["OpenD"].values - 1.0, -1.0)
        prof_cl = np.where(win, sub["CloseD"].values - 1.0, -1.0)
        p_op = 2 * (1 - stats.norm.cdf(abs(prof_op.mean() / (prof_op.std(ddof=1) / math.sqrt(len(prof_op))))))
        p_cl = 2 * (1 - stats.norm.cdf(abs(prof_cl.mean() / (prof_cl.std(ddof=1) / math.sqrt(len(prof_cl))))))
        draw_steam_test.append({
            "segment": label,
            "n": int(len(sub)),
            "draw_pct": round(float(win.mean() * 100), 2),
            "roi_at_open_pct": round(float(prof_op.mean() * 100), 2),
            "p_val_open": round(float(p_op), 4),
            "roi_at_close_pct": round(float(prof_cl.mean() * 100), 2),
            "p_val_close": round(float(p_cl), 4),
        })

    # 3. Historical statistical outliers (NEVER accused of fixing — purely forensic examples!)
    top_outliers = test.sort_values("forensic_score", ascending=False).head(8)
    outliers_list = []
    for _, r in top_outliers.iterrows():
        outliers_list.append({
            "date": r["DateParsed"].strftime("%Y-%m-%d"),
            "league": r["League"],
            "match": f"{r['HomeTeam']} vs {r['AwayTeam']}",
            "score": f"{int(r['FTHG'])}-{int(r['FTAG'])}",
            "ftr": r["FTR"],
            "dp_actual_pts": round(float(r["dp_actual"] * 100), 2),
            "max_abs_dp_pts": round(float(r["max_abs_dp"] * 100), 2),
            "book_disp_pct": round(float(r["book_disp"] * 100), 2),
            "red_cards": int(r["red_cards"]),
            "pre_risk_score": round(float(r["pre_risk_score"]), 1),
            "forensic_score": round(float(r["forensic_score"]), 1),
        })

    # 4. By League anomaly rate (top 5% threshold)
    thr95 = float(np.quantile(test["pre_risk_score"], 0.95))
    by_lg = {}
    for lg, g in test.groupby("League"):
        by_lg[lg] = {
            "n": int(len(g)),
            "pct_flagged_top5": round(float((g["pre_risk_score"] >= thr95).mean() * 100), 2),
            "avg_max_dp_pts": round(float(g["max_abs_dp"].mean() * 100), 2),
            "avg_book_disp_pct": round(float(g["book_disp"].mean() * 100), 2),
        }

    # 5. Live scan of Dec 29-30 fixtures
    live_scan = scan_live_fixtures()

    out = {
        "n_total": int(len(df)),
        "n_test_oos": int(len(test)),
        "threshold_top5_score": round(thr95, 1),
        "filter_impact_oos": filter_impact,
        "underdog_steam_prediction_test": dog_steam_test,
        "draw_steam_prediction_test": draw_steam_test,
        "top_historical_outliers_anonymized_note": "Écarts statistiques purement mathématiques (causes fréquentes : blessures tardives, rotations, cartons rouges, météo). Aucune accusation de fraude.",
        "top_historical_outliers": outliers_list,
        "by_league": by_lg,
        "live_fixtures_scan": live_scan[:10],
        "live_total_scanned": len(live_scan),
        "live_flagged_count": sum(1 for x in live_scan if x["risk_score"] >= 35),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved -> {OUT_JSON}")

    print("\n=== IMPACT OF EXCLUDING HIGH-ANOMALY MATCHES (OOS 2023-2026) ===")
    for r in filter_impact:
        print(f"  {r['segment']:38} | n={r['n']:4} | LL_op={r['logloss_open']} -> LL_cl={r['logloss_close']} (Δ={r['ll_gain_open_to_close']:+.4f}) | Acc={r['accuracy_pct']}% | ROI_fav={r['roi_favorite_pct']:+}%")

    print("\n=== CAN UNDERDOG STEAM PREDICT UPSETS? ===")
    for r in dog_steam_test:
        print(f"  {r['segment']:40} | n={r['n']:4} | OpenP={r['avg_open_prob_pct']}% vs Win={r['win_pct']}% | ROI_open={r['roi_at_open_pct']:+}% (p={r['p_val_open']}) | ROI_close={r['roi_at_close_pct']:+}% (p={r['p_val_close']})")

    print("\n=== CAN DRAW STEAM PREDICT DRAWS? ===")
    for r in draw_steam_test:
        print(f"  {r['segment']:40} | n={r['n']:4} | Draw={r['draw_pct']}% | ROI_open={r['roi_at_open_pct']:+}% (p={r['p_val_open']}) | ROI_close={r['roi_at_close_pct']:+}% (p={r['p_val_close']})")

    print("\n=== BY LEAGUE ANOMALY RATE ===")
    print(json.dumps(by_lg, indent=2))

    print("\n=== TOP 6 LIVE FIXTURE MARKET DIVERGENCES (Dec 29-30 2026) ===")
    for x in live_scan[:6]:
        print(f"  {x['league']:3} {x['date']} | {x['home']:14} vs {x['away']:14} | Risk={x['risk_score']:4.1f} | BFE-Avg={x['bfe_vs_avg_pts']:.2f}pts | Max-Avg={x['max_vs_avg_pct']:.1f}% | Vig={x['vig_pct']:.2f}% | {x['status']}")


if __name__ == "__main__":
    main()
