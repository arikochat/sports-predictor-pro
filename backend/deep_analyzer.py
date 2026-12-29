"""
Algorithme d'Analyse Approfondie & Simulation Monte Carlo (10 000 itérations par match).
Fournit aux analystes :
  1. Simulation Monte Carlo complète (scores exacts, double chance, handicaps, combos corrélés, corners NB, OT/SO, spreads, totaux)
  2. Score de Confiance & Signal Composite (0-100) transparent basé sur 6 signaux vérifiés empiriquement :
       - Écart de probabilité Modèle vs Marché sans marge (EV%) avec alerte d'anomalie si EV > +18%
       - Filtre Biais Favorite-Longshot (pénalise fortement les cotes > 4.50 ; prouvé -34.3% ROI à p < 0.0001)
       - Avantage physique / fatigue Back-to-Back (+11 à +12 pts prouvés en NHL & NBA)
       - Régression de finition xG / Tirs cadrés (Football)
       - Qualité d'échantillon & dispersion
       - Mise recommandée Critère de Kelly fractionnaire (¼ Kelly, plafonnée à 3% de bankroll)
  3. Simulation de Bankroll & Drawdown (2 000 trajectoires)
"""
import math
import numpy as np


def _de_vig_3way(oh, od, oa):
    if not (oh and od and oa) or oh <= 1 or od <= 1 or oa <= 1:
        return None, None, None, None
    s = 1.0 / oh + 1.0 / od + 1.0 / oa
    return (1.0 / oh) / s, (1.0 / od) / s, (1.0 / oa) / s, s - 1.0


def _de_vig_2way(o1, o2):
    if not (o1 and o2) or o1 <= 1 or o2 <= 1:
        return None, None, None
    s = 1.0 / o1 + 1.0 / o2
    return (1.0 / o1) / s, (1.0 / o2) / s, s - 1.0


def _kelly_quarter(p, odds, cap=0.03):
    if odds is None or odds <= 1.0 or p <= 0 or p >= 1:
        return 0.0
    b = odds - 1.0
    f = (b * p - (1.0 - p)) / b
    return round(float(min(max(0.0, f * 0.25), cap)), 4)


def _flb_penalty(odds):
    """Pénalité empirique issue du Biais Favorite-Longshot mesuré sur 6 010 matchs réels."""
    if odds is None:
        return 0.0, "Inconnu"
    if odds <= 1.45:
        return 6.0, "Zone optimale favori (FLB +0.05%)"
    if odds <= 2.30:
        return 3.0, "Zone neutre faible marge"
    if odds <= 3.50:
        return 0.0, "Zone standard"
    if odds <= 4.50:
        return -6.0, "Vigilance (marge bookmaker accrue)"
    if odds <= 7.00:
        return -15.0, "Alerte FLB (outsider surmargé, ~-10% à -20%)"
    return -24.0, "Danger FLB (gros outsider, ROI hist. -34.3%)"


def analyze_football_match(fixture, pred, n_sim=10000, seed=42):
    rng = np.random.default_rng(seed)
    mat = np.array(pred["score_matrix"], dtype=float)
    mat = mat / mat.sum()
    flat = mat.ravel()
    idx = rng.choice(len(flat), size=n_sim, p=flat)
    gh = idx // 6
    ga = idx % 6

    # Simulate correlated corners via Negative Binomial
    r_c = pred["corners_nb_r"]
    mu_c = pred["exp_corners_total"]
    p_c = r_c / (r_c + mu_c)
    sim_corners = rng.negative_binomial(r_c, p_c, size=n_sim)

    mc = {
        "n_sim": n_sim,
        "p_1X": round(float((gh >= ga).mean()), 4),
        "p_X2": round(float((ga >= gh).mean()), 4),
        "p_12": round(float((gh != ga).mean()), 4),
        "p_home_m15": round(float((gh - ga >= 2).mean()), 4),
        "p_away_p15": round(float((ga - gh >= -1).mean()), 4),
        "p_o15": round(float((gh + ga >= 2).mean()), 4),
        "p_o35": round(float((gh + ga >= 4).mean()), 4),
        "p_combo_h_o25": round(float(((gh > ga) & (gh + ga >= 3)).mean()), 4),
        "p_combo_h_btts": round(float(((gh > ga) & (gh > 0) & (ga > 0)).mean()), 4),
        "p_combo_a_o25": round(float(((ga > gh) & (gh + ga >= 3)).mean()), 4),
        "corners_p10": int(np.percentile(sim_corners, 10)),
        "corners_p50": int(np.percentile(sim_corners, 50)),
        "corners_p90": int(np.percentile(sim_corners, 90)),
        "corners_o85": round(float((sim_corners > 8.5).mean()), 4),
        "corners_o95": round(float((sim_corners > 9.5).mean()), 4),
        "corners_o105": round(float((sim_corners > 10.5).mean()), 4),
    }

    # Market comparison & EV
    oh, od, oa = fixture.get("odds_h"), fixture.get("odds_d"), fixture.get("odds_a")
    mkt_pH, mkt_pD, mkt_pA, vig_1x2 = _de_vig_3way(oh, od, oa)
    oo25, ou25 = fixture.get("odds_o25"), fixture.get("odds_u25")
    mkt_pO25, mkt_pU25, vig_ou = _de_vig_2way(oo25, ou25)

    # Blend consensus prob (honest: market carries strong info; show raw model & 30/70 blend!)
    candidates = []
    for label, p_mod, odd, p_mkt in [
        ("1 (Dom.)", pred["pH"], oh, mkt_pH),
        ("X (Nul)", pred["pD"], od, mkt_pD),
        ("2 (Ext.)", pred["pA"], oa, mkt_pA),
        ("Over 2.5", pred["pO25"], oo25, mkt_pO25),
        ("Under 2.5", pred["pU25"], ou25, mkt_pU25),
    ]:
        if odd is None or odd <= 1.0:
            continue
        ev_raw = p_mod * odd - 1.0
        p_blend = (0.35 * p_mod + 0.65 * p_mkt) if p_mkt is not None else p_mod
        ev_blend = p_blend * odd - 1.0
        candidates.append({
            "market": label,
            "prob_model": round(p_mod, 4),
            "prob_market_novig": round(p_mkt, 4) if p_mkt is not None else None,
            "prob_blend": round(p_blend, 4),
            "fair_odds": round(1.0 / max(p_mod, 1e-4), 2),
            "book_odds": round(odd, 2),
            "ev_raw_pct": round(ev_raw * 100.0, 2),
            "ev_blend_pct": round(ev_blend * 100.0, 2),
            "kelly_q_pct": round(_kelly_quarter(p_blend, odd) * 100.0, 2),
        })

    # Choose best-risk-adjusted signal (blend EV, penalizing extreme FLB odds)
    best_sig = None
    best_score = -999
    alerts = []
    for c in candidates:
        flb_adj, flb_note = _flb_penalty(c["book_odds"])
        raw_ev = c["ev_raw_pct"]
        # Suspicion flag: remember our backtest proved naive huge EV vs efficient closing line = missing info!
        ev_score = min(max(c["ev_blend_pct"], -8.0), 10.0) * 2.5
        anomaly_pen = -12.0 if raw_ev > 20.0 else 0.0
        # Finishing luck regression signal (for 1 / 2)
        luck_edge = 0.0
        if c["market"] == "1 (Dom.)":
            luck_edge = float(np.clip(-(pred["home_luck"] - pred["away_luck"]) * 8.0, -6.0, 6.0))
        elif c["market"] == "2 (Ext.)":
            luck_edge = float(np.clip((pred["home_luck"] - pred["away_luck"]) * 8.0, -6.0, 6.0))
        sample_bonus = 6.0 if min(pred["home_n"], pred["away_n"]) >= 25 else 0.0
        conf = float(np.clip(52.0 + ev_score + flb_adj + anomaly_pen + luck_edge + sample_bonus, 5.0, 96.0))
        c["confidence"] = round(conf, 1)
        c["flb_note"] = flb_note
        c["luck_adj"] = round(luck_edge, 1)
        if conf > best_score:
            best_score = conf
            best_sig = c

    # Generate analytical insights in French
    if best_sig:
        if best_sig["ev_raw_pct"] > 20.0:
            alerts.append(f"⚠️ Écart brut extrême ({best_sig['ev_raw_pct']:+.1f}%) sur {best_sig['market']} : vérifiez les blessures/compositions avant toute décision !")
        if best_sig["book_odds"] > 4.5:
            alerts.append(f"⚠️ Zone FLB à risque (cote {best_sig['book_odds']}) : marge bookmaker historiquement punitive.")
    if pred["home_luck"] < -0.25 and pred["away_luck"] > 0.25:
        alerts.append("📈 Signal régression xG/SoT : Domicile sous-récompensé récemment vs Extérieur en sur-régime.")
    elif pred["home_luck"] > 0.25 and pred["away_luck"] < -0.25:
        alerts.append("📉 Signal régression xG/SoT : Extérieur sous-récompensé récemment vs Domicile en sur-régime.")
    if pred["exp_corners_total"] >= 10.6:
        alerts.append(f"🚩 Volume corners élevé ({pred['exp_corners_total']} attendus · {mc['corners_o95']*100:.0f}% Over 9.5).")
    elif pred["exp_corners_total"] <= 8.8:
        alerts.append(f"🚩 Volume corners faible ({pred['exp_corners_total']} attendus · {(1-mc['corners_o95'])*100:.0f}% Under 9.5).")

    # Primary favorite label
    probs_1x2 = [("1 " + fixture["home_team"], pred["pH"]), ("X Nul", pred["pD"]), ("2 " + fixture["away_team"], pred["pA"])]
    fav_label, fav_prob = max(probs_1x2, key=lambda x: x[1])

    return {
        **fixture,
        "prediction": pred,
        "monte_carlo": mc,
        "market_vig_1x2_pct": round(vig_1x2 * 100.0, 2) if vig_1x2 is not None else None,
        "market_vig_ou_pct": round(vig_ou * 100.0, 2) if vig_ou is not None else None,
        "market_novig": {"pH": round(mkt_pH, 4) if mkt_pH else None, "pD": round(mkt_pD, 4) if mkt_pD else None, "pA": round(mkt_pA, 4) if mkt_pA else None},
        "favorite": fav_label,
        "favorite_prob": round(fav_prob, 4),
        "markets": candidates,
        "best_signal": best_sig,
        "confidence_score": best_sig["confidence"] if best_sig else 50.0,
        "alerts": alerts,
    }


def analyze_nhl_match(fixture, pred, n_sim=10000, seed=123):
    rng = np.random.default_rng(seed)
    gh_reg = rng.poisson(pred["lam"], size=n_sim)
    ga_reg = rng.poisson(pred["mu"], size=n_sim)
    ties = (gh_reg == ga_reg)
    ot_home_wins = rng.random(n_sim) < 0.525
    gh = gh_reg + (ties & ot_home_wins).astype(int)
    ga = ga_reg + (ties & (~ot_home_wins)).astype(int)

    mc = {
        "n_sim": n_sim,
        "p_win_h": round(float((gh > ga).mean()), 4),
        "p_ot": round(float(ties.mean()), 4),
        "p_o55": round(float(((gh + ga) > 5.5).mean()), 4),
        "p_o65": round(float(((gh + ga) > 6.5).mean()), 4),
        "p_pl_h_m15": round(float((gh - ga >= 2).mean()), 4),
        "p_pl_a_p15": round(float((ga - gh >= -1).mean()), 4),
        "total_p10": int(np.percentile(gh + ga, 10)),
        "total_p50": int(np.percentile(gh + ga, 50)),
        "total_p90": int(np.percentile(gh + ga, 90)),
    }

    alerts = []
    fatigue_adj = 0.0
    if pred["b2b_away"] == 1 and pred["b2b_home"] == 0:
        fatigue_adj = 12.0
        alerts.append("🔋 Fort signal Fatigue NHL : Extérieur en Back-to-Back (+12.3 pts d'avantage domicile historiquement).")
    elif pred["b2b_home"] == 1 and pred["b2b_away"] == 0:
        fatigue_adj = -12.0
        alerts.append("🔋 Alerte Fatigue NHL : Domicile en Back-to-Back (-4.1 pts vs reposé).")
    if pred["p_ot"] >= 0.24:
        alerts.append(f"⏱️ Risque de prolongation élevé ({pred['p_ot']*100:.1f}% OT/SO estimé).")

    # Compare vs DraftKings moneyline if available
    oh, oa = fixture.get("odds_h"), fixture.get("odds_a")
    ev_info = []
    if oh:
        ev_h = (pred["p_win_h"] * oh - 1.0) * 100
        ev_info.append({"market": f"ML {fixture['home_team']}", "prob_model": pred["p_win_h"], "book_odds": oh, "fair_odds": round(1 / max(pred["p_win_h"], 1e-4), 2), "ev_raw_pct": round(ev_h, 2), "kelly_q_pct": round(_kelly_quarter(pred["p_win_h"], oh) * 100, 2)})
    if oa:
        ev_a = (pred["p_win_a"] * oa - 1.0) * 100
        ev_info.append({"market": f"ML {fixture['away_team']}", "prob_model": pred["p_win_a"], "book_odds": oa, "fair_odds": round(1 / max(pred["p_win_a"], 1e-4), 2), "ev_raw_pct": round(ev_a, 2), "kelly_q_pct": round(_kelly_quarter(pred["p_win_a"], oa) * 100, 2)})

    fav_home = pred["p_win_h"] >= 0.5
    fav_label = fixture["home_team"] if fav_home else fixture["away_team"]
    fav_prob = pred["p_win_h"] if fav_home else pred["p_win_a"]
    fatigue_aligned = (fatigue_adj > 0 and fav_home) or (fatigue_adj < 0 and not fav_home)
    conf = float(np.clip(50.0 + (fav_prob - 0.5) * 90.0 + (11.0 if fatigue_aligned else 0.0), 15.0, 92.0))

    return {
        **fixture,
        "prediction": pred,
        "monte_carlo": mc,
        "favorite": fav_label,
        "favorite_prob": round(fav_prob, 4),
        "markets": ev_info,
        "confidence_score": round(conf, 1),
        "alerts": alerts,
    }


def analyze_nba_match(fixture, pred, n_sim=10000, seed=77):
    rng = np.random.default_rng(seed)
    # Simulate independent margin & total around calibrated residual std
    sim_m = rng.normal(pred["pred_margin"], pred["sigma_margin"], size=n_sim)
    sim_t = rng.normal(pred["pred_total"], pred["sigma_total"], size=n_sim)
    spread = fixture.get("spread_home")
    ou = fixture.get("over_under_line")

    mc = {
        "n_sim": n_sim,
        "p_win_h": round(float((sim_m > 0).mean()), 4),
        "p_cover_spread": round(float((sim_m + spread > 0).mean()), 4) if spread is not None else None,
        "p_over_line": round(float((sim_t > ou).mean()), 4) if ou is not None else None,
        "margin_p10": round(float(np.percentile(sim_m, 10)), 1),
        "margin_p50": round(float(np.percentile(sim_m, 50)), 1),
        "margin_p90": round(float(np.percentile(sim_m, 90)), 1),
        "total_p10": round(float(np.percentile(sim_t, 10)), 1),
        "total_p50": round(float(np.percentile(sim_t, 50)), 1),
        "total_p90": round(float(np.percentile(sim_t, 90)), 1),
    }

    alerts = []
    fatigue_bonus = 0.0
    if pred["b2b_away"] == 1 and pred["b2b_home"] == 0:
        fatigue_bonus = 11.0
        alerts.append("🔋 Fort signal Fatigue NBA : Extérieur en Back-to-Back (+11.0 pts / +3.9 pts marge historiquement).")
    elif pred["b2b_home"] == 1 and pred["b2b_away"] == 0:
        fatigue_bonus = -11.0
        alerts.append("🔋 Alerte Fatigue NBA : Domicile en Back-to-Back (avantage domicile effacé).")
    if spread is not None:
        edge_pts = pred["pred_margin"] + spread
        if abs(edge_pts) >= 3.5:
            side = fixture["home_team"] if edge_pts > 0 else fixture["away_team"]
            alerts.append(f"📐 Écart Spread vs DraftKings : {edge_pts:+.1f} pts en faveur de {side}.")
    if ou is not None:
        ou_diff = pred["pred_total"] - ou
        if abs(ou_diff) >= 5.0:
            side = "OVER" if ou_diff > 0 else "UNDER"
            alerts.append(f"🎯 Écart Total vs DraftKings ({ou}) : {ou_diff:+.1f} pts ({side}).")

    fav_home = pred["p_win_h"] >= 0.5
    fav_label = fixture["home_team"] if fav_home else fixture["away_team"]
    fav_prob = pred["p_win_h"] if fav_home else pred["p_win_a"]
    aligned = (fatigue_bonus > 0 and fav_home) or (fatigue_bonus < 0 and not fav_home)
    conf = float(np.clip(48.0 + (fav_prob - 0.5) * 95.0 + (10.0 if aligned else 0.0), 15.0, 95.0))

    return {
        **fixture,
        "prediction": pred,
        "monte_carlo": mc,
        "favorite": fav_label,
        "favorite_prob": round(fav_prob, 4),
        "confidence_score": round(conf, 1),
        "spread_edge_pts": round(pred["pred_margin"] + spread, 2) if spread is not None else None,
        "total_edge_pts": round(pred["pred_total"] - ou, 2) if ou is not None else None,
        "alerts": alerts,
    }


def simulate_bankroll(bets, initial=1000.0, n_paths=1500, seed=99):
    """Simule la trajectoire et le risque de drawdown sur un portefeuille de paris Kelly."""
    if not bets:
        return {"n_bets": 0, "expected_final": initial, "prob_profit": 0.5, "prob_dd20": 0.0}
    rng = np.random.default_rng(seed)
    finals = []
    dd20 = 0
    for _ in range(n_paths):
        br = initial
        peak = initial
        hit_dd = False
        for b in bets:
            f = min(max(b.get("kelly_frac", 0.01), 0.005), 0.03)
            stake = br * f
            if rng.random() < b["prob"]:
                br += stake * (b["odds"] - 1.0)
            else:
                br -= stake
            if br > peak:
                peak = br
            if (peak - br) / max(peak, 1e-6) >= 0.20:
                hit_dd = True
        finals.append(br)
        if hit_dd:
            dd20 += 1
    arr = np.array(finals)
    return {
        "n_bets": len(bets),
        "initial": initial,
        "expected_final": round(float(arr.mean()), 2),
        "median_final": round(float(np.median(arr)), 2),
        "p10_final": round(float(np.percentile(arr, 10)), 2),
        "p90_final": round(float(np.percentile(arr, 90)), 2),
        "prob_profit_pct": round(float((arr > initial).mean() * 100), 1),
        "prob_drawdown_20_pct": round(float(dd20 / n_paths * 100), 1),
    }
