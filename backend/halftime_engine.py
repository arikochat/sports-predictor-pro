"""
Module 1ère Mi-Temps (HT) pour SportsPredictor Pro :
Calcule les probabilités fermées Dixon-Coles 1ère MT pour :
  - BTTS-NON MT (au moins une équipe à 0 but OU 0-0)
  - 0-0 à la mi-temps
  - Under 1.5 MT (0-0, 1-0, 0-1)
  - Écart < 2 buts MT (|HTHG - HTAG| <= 1)
  - Aucune équipe >= 2 buts MT (max(HTHG, HTAG) <= 1)
"""
import math
import numpy as np
from scipy.stats import poisson


def compute_halftime_probabilities(lam_ft, mu_ft, ht_goal_share=0.4464, rho_ht=0.03, max_g=5):
    """
    À partir de λ, μ match complet (ou λ_HT, μ_HT directs), calcule exactement
    la distribution de la 1ère mi-temps (part empirique réelle mesurée : 44.64%).
    """
    lam = lam_ft * ht_goal_share
    mu = mu_ft * ht_goal_share
    xs = np.arange(max_g + 1)
    mat = np.outer(poisson.pmf(xs, lam), poisson.pmf(xs, mu))
    mat[0, 0] *= max(1e-6, 1.0 - lam * mu * rho_ht)
    mat[0, 1] *= max(1e-6, 1.0 + lam * rho_ht)
    mat[1, 0] *= max(1e-6, 1.0 + mu * rho_ht)
    mat[1, 1] *= max(1e-6, 1.0 - rho_ht)
    mat /= mat.sum()
    return {
        "lam_ht": round(lam, 3),
        "mu_ht": round(mu, 3),
        "p_ht_btts_no": round(float(mat[0, :].sum() + mat[:, 0].sum() - mat[0, 0]), 4),
        "p_ht_0_0": round(float(mat[0, 0]), 4),
        "p_ht_under_1_5": round(float(mat[0, 0] + mat[1, 0] + mat[0, 1]), 4),
        "p_ht_diff_lt_2": round(float(sum(mat[i, j] for i in range(max_g + 1) for j in range(max_g + 1) if abs(i - j) <= 1)), 4),
        "p_ht_max_lt_2": round(float(mat[0:2, 0:2].sum()), 4),
        "p_ht_home_0": round(float(mat[0, :].sum()), 4),
        "p_ht_away_0": round(float(mat[:, 0].sum()), 4),
    }


def predict_halftime_btts_no_rule(mkt_u25_prob, mkt_draw_prob, away_sot_avg, home_fouls_avg):
    """Score heuristique rapide de sélection pour les matchs fermés en 1ère MT."""
    score = 0
    if mkt_u25_prob >= 0.53:
        score += 35
    elif mkt_u25_prob >= 0.50:
        score += 22
    if mkt_draw_prob >= 0.29:
        score += 30
    elif mkt_draw_prob >= 0.27:
        score += 18
    if away_sot_avg <= 3.5:
        score += 20
    if home_fouls_avg >= 12.5:
        score += 15
    return score
