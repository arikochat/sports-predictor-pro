"""
CLI & Pipeline Automatique — SportsPredictor Pro
Exemples :
  python predictor_cli.py --refresh          # Met à jour toutes les données + prédictions + CSV + HTML
  python predictor_cli.py --sport football   # Uniquement Football
  python predictor_cli.py --analyze football E0 Arsenal Man City
"""
import argparse
import csv
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data_loader
from models import FootballEngine, NHLEngine, NBAEngine
from deep_analyzer import analyze_football_match, analyze_nhl_match, analyze_nba_match, simulate_bankroll

OUT_DIR = "/home/antigravity/sports_predictor_app/outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def run_pipeline(refresh=False, days_ahead=3):
    if refresh:
        data_loader.refresh_all(force=True)
    else:
        data_loader.refresh_all(force=False)

    print("[engine] Entraînement des modèles mathématiques sur les historiques à jour...")
    fb_hist = data_loader.load_football_history()
    fb_engine = FootballEngine(fb_hist)
    print(f"  Football : {len(fb_hist)} matchs historiques, {len(fb_engine.models)} ligues entraînées")

    nhl_hist = data_loader.load_nhl_history()
    nhl_engine = NHLEngine(nhl_hist)
    print(f"  NHL      : {len(nhl_hist)} matchs (2023–déc. 2026), {len(nhl_engine.teams)} équipes")

    nba_hist = data_loader.load_nba_recent_games()
    nba_engine = NBAEngine(nba_hist)
    print(f"  NBA      : {len(nba_hist)} matchs saison 2026–27 à jour, {len(nba_engine.teams)} équipes")

    # Fetch live upcoming fixtures
    fb_fix = data_loader.load_football_fixtures()
    nhl_fix = data_loader.fetch_nhl_fixtures(days_ahead=days_ahead)
    nba_fix = data_loader.fetch_nba_fixtures(days_ahead=days_ahead)

    print(f"[fixtures] Football={len(fb_fix)} | NHL={len(nhl_fix)} | NBA={len(nba_fix)}")

    # Scan live market divergences / integrity risk scores (Football)
    try:
        import integrity_detector
        integ_list = integrity_detector.scan_live_fixtures()
        integ_map = {(x["league"], x["home"], x["away"]): x for x in integ_list}
    except Exception as e:
        print(f"[warn] integrity_detector skipped: {e}")
        integ_map = {}

    fb_preds = []
    for i, f in enumerate(fb_fix):
        pr = fb_engine.predict(f["league"], f["home_team"], f["away_team"])
        if pr is None:
            continue
        item = analyze_football_match(f, pr, n_sim=10000, seed=100 + i)
        info = integ_map.get((f["league"], f["home_team"], f["away_team"]))
        if info:
            item["integrity"] = {
                "risk_score": info["risk_score"],
                "status": info["status"],
                "vig_pct": info["vig_pct"],
                "max_vs_avg_pct": info["max_vs_avg_pct"],
                "bfe_vs_avg_pts": info["bfe_vs_avg_pts"],
            }
            if info["risk_score"] >= 55:
                item.setdefault("alerts", []).append(
                    f"🛡️ Anomalie marché forte ({info['risk_score']}/100) — vérifier compos/blessures"
                )
            elif info["risk_score"] >= 35:
                item.setdefault("alerts", []).append(
                    f"🛡️ Vigilance marché ({info['risk_score']}/100) — écart BFE/books"
                )
        fb_preds.append(item)

    nhl_preds = []
    for i, f in enumerate(nhl_fix):
        pr = nhl_engine.predict(f["home_team"], f["away_team"], game_date=f["date"])
        nhl_preds.append(analyze_nhl_match(f, pr, n_sim=10000, seed=500 + i))

    nba_preds = []
    for i, f in enumerate(nba_fix):
        pr = nba_engine.predict(f["home_team"], f["away_team"], game_date=f["date"],
                                spread_home=f.get("spread_home"), ou_line=f.get("over_under_line"))
        nba_preds.append(analyze_nba_match(f, pr, n_sim=10000, seed=900 + i))

    # Build top portfolio simulation from football blend EV > 0% signals
    portfolio_bets = []
    for m in fb_preds:
        bs = m.get("best_signal")
        if bs and bs["ev_blend_pct"] > 0.5 and bs["book_odds"] <= 3.8 and bs["kelly_q_pct"] > 0:
            portfolio_bets.append({
                "match": f"{m['home_team']} vs {m['away_team']}",
                "market": bs["market"],
                "prob": bs["prob_blend"],
                "odds": bs["book_odds"],
                "kelly_frac": bs["kelly_q_pct"] / 100.0,
            })
    br_sim = simulate_bankroll(portfolio_bets, initial=1000.0)

    # Rankings for Custom Matchup Analyzer
    teams_catalog = {
        "football": {lg: fb_engine.teams_by_league[lg] for lg in sorted(fb_engine.teams_by_league)},
        "nhl": nhl_engine.teams,
        "nba": nba_engine.teams,
    }
    team_ratings = {
        "football": {
            lg: {
                t: {
                    "att": round(fb_engine.models[lg]["att"][t], 4),
                    "def": round(fb_engine.models[lg]["defn"][t], 4),
                    "sotf": round(fb_engine.team_ewm[lg][t]["sotf"], 2) if t in fb_engine.team_ewm[lg] else 4.0,
                    "sota": round(fb_engine.team_ewm[lg][t]["sota"], 2) if t in fb_engine.team_ewm[lg] else 4.0,
                    "cf": round(fb_engine.team_ewm[lg][t]["cf"], 2) if t in fb_engine.team_ewm[lg] else 5.0,
                    "ca": round(fb_engine.team_ewm[lg][t]["ca"], 2) if t in fb_engine.team_ewm[lg] else 5.0,
                } for t in fb_engine.teams_by_league[lg]
            } for lg in fb_engine.models
        },
        "football_meta": {
            lg: {
                "mu0": round(fb_engine.models[lg]["mu0"], 4),
                "home_adv": round(fb_engine.models[lg]["home_adv"], 4),
                "rho": round(fb_engine.models[lg]["rho"], 4),
                "corner_mean": round(fb_engine.corner_stats[lg]["mean"], 2),
                "corner_r": round(fb_engine.corner_stats[lg]["r"], 1),
            } for lg in fb_engine.models
        },
        "nhl": {
            t: {
                "att": round(nhl_engine.att[t], 4),
                "def": round(nhl_engine.defn[t], 4),
                "elo": round(nhl_engine.elo.get(t, 1500.0), 1),
            } for t in nhl_engine.teams
        },
        "nhl_meta": {"mu0": round(nhl_engine.mu0, 4), "home_adv": round(nhl_engine.home_adv, 4), "b_rest": round(nhl_engine.b_rest, 4)},
        "nba": {
            t: {
                "elo": round(nba_engine.elo.get(t, 1500.0), 1),
                "pf": round(nba_engine.pts_for.get(t, nba_engine.lg_pts), 1),
                "pa": round(nba_engine.pts_ag.get(t, nba_engine.lg_pts), 1),
            } for t in nba_engine.teams
        },
        "nba_meta": {"lg_pts": round(nba_engine.lg_pts, 2)},
    }

    payload = {
        "generated_at": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "counts": {
            "football_hist": int(len(fb_hist)),
            "nhl_hist": int(len(nhl_hist)),
            "nba_hist_2627": int(len(nba_hist)),
            "football_upcoming": len(fb_preds),
            "nhl_upcoming": len(nhl_preds),
            "nba_upcoming": len(nba_preds),
            "integrity_vigilance": sum(1 for m in fb_preds if (m.get("integrity") or {}).get("risk_score", 0) >= 35),
            "integrity_strong": sum(1 for m in fb_preds if (m.get("integrity") or {}).get("risk_score", 0) >= 55),
        },
        "football": fb_preds,
        "nhl": nhl_preds,
        "nba": nba_preds,
        "bankroll_simulation": br_sim,
        "teams_catalog": teams_catalog,
        "team_ratings": team_ratings,
    }

    json_path = os.path.join(OUT_DIR, "predictions_latest.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # Export clean CSV summary
    csv_path = os.path.join(OUT_DIR, "predictions_latest.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Sport", "Ligue", "Date", "Heure", "Domicile", "Exterieur", "Favori", "Prob_Favori",
                    "Score_Exact_Pred", "Total_Attendu", "Corners_Attendus", "Confiance_0_100", "Risque_Anomalie", "Statut_Integrite", "Meilleur_Signal", "EV_Blend_Pct", "Kelly_Quart_Pct", "Alertes"])
        for m in fb_preds:
            bs = m.get("best_signal") or {}
            ig = m.get("integrity") or {}
            w.writerow([
                "Football", m["league_name"], m["date"], m["time"], m["home_team"], m["away_team"],
                m["favorite"], f"{m['favorite_prob']*100:.1f}%",
                m["prediction"]["top_scores"][0]["score"],
                f"{m['prediction']['lam']+m['prediction']['mu']:.2f}",
                m["prediction"]["exp_corners_total"],
                m["confidence_score"], ig.get("risk_score", ""), ig.get("status", ""),
                bs.get("market", ""), bs.get("ev_blend_pct", ""), bs.get("kelly_q_pct", ""),
                " | ".join(m["alerts"]),
            ])
        for m in nhl_preds:
            w.writerow([
                "NHL", "NHL", m["date"], m["time"], m["home_team"], m["away_team"],
                m["favorite"], f"{m['favorite_prob']*100:.1f}%",
                m["prediction"]["top_scores"][0]["score"],
                m["prediction"]["exp_total"], "", m["confidence_score"],
                f"OT/SO {m['prediction']['p_ot']*100:.0f}%", "", "", " | ".join(m["alerts"]),
            ])
        for m in nba_preds:
            w.writerow([
                "NBA", "NBA", m["date"], m["time"], m["home_team"], m["away_team"],
                m["favorite"], f"{m['favorite_prob']*100:.1f}%",
                m["prediction"]["pred_score"], m["prediction"]["pred_total"], "",
                m["confidence_score"], f"Spread {m.get('spread_home')}", "", "", " | ".join(m["alerts"]),
            ])

    print(f"[export] JSON -> {json_path}")
    print(f"[export] CSV  -> {csv_path}")
    try:
        import build_html
        build_html.build()
    except Exception as e:
        print(f"[warn] build_html skipped: {e}")
    return payload, fb_engine, nhl_engine, nba_engine


def main():
    parser = argparse.ArgumentParser(description="SportsPredictor Pro CLI")
    parser.add_argument("--refresh", action="store_true", help="Forcer le re-téléchargement des flux live")
    parser.add_argument("--days", type=int, default=3, help="Nombre de jours à venir (NHL/NBA)")
    args = parser.parse_args()
    payload, *_ = run_pipeline(refresh=args.refresh, days_ahead=args.days)

    print("\n=== TOP PRÉDICTIONS PREMIER LEAGUE (E0) ===")
    for m in [x for x in payload["football"] if x["league"] == "E0"][:10]:
        bs = m.get("best_signal") or {}
        print(f"  {m['date']} {m['time']} | {m['home_team']:14} vs {m['away_team']:14} | TopScore={m['prediction']['top_scores'][0]['score']} | Fav={m['favorite']} ({m['favorite_prob']*100:.0f}%) | Corners={m['prediction']['exp_corners_total']} | Conf={m['confidence_score']} | Sig={bs.get('market')} EVb={bs.get('ev_blend_pct')}%")

    print("\n=== TOP PRÉDICTIONS NHL ===")
    for m in payload["nhl"][:8]:
        print(f"  {m['date']} | {m['home_team']} vs {m['away_team']} | Fav={m['favorite']} ({m['favorite_prob']*100:.0f}%) | OT={m['prediction']['p_ot']*100:.0f}% | TopScore={m['prediction']['top_scores'][0]['score']} | O5.5={m['prediction']['p_o55']*100:.0f}% | Conf={m['confidence_score']}")

    print("\n=== TOP PRÉDICTIONS NBA ===")
    for m in payload["nba"][:8]:
        print(f"  {m['date']} | {m['home_team']} vs {m['away_team']} | Score={m['prediction']['pred_score']} | Marge={m['prediction']['pred_margin']:+.1f} (DK:{m.get('spread_home')}) | Tot={m['prediction']['pred_total']} (DK:{m.get('over_under_line')}) | Conf={m['confidence_score']}")


if __name__ == "__main__":
    main()
