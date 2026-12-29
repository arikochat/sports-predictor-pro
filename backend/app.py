"""
Serveur Web & API REST locale — SportsPredictor Pro
Endpoints :
  GET  /                       -> Interface web interactive HTML
  GET  /api/predictions        -> Dernières prédictions JSON (Football, NHL, NBA)
  POST /api/refresh            -> Relance le téléchargement live + ré-entraînement + Monte Carlo
  GET  /api/predict_custom     -> Prédiction personnalisée (sport, league, home, away, b2b_h, b2b_a)
  GET  /api/export/csv         -> Télécharge le CSV complet des prédictions
"""
import json
import os
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predictor_cli import run_pipeline, OUT_DIR
from deep_analyzer import analyze_football_match, analyze_nhl_match, analyze_nba_match

STATE = {"payload": None, "fb": None, "nhl": None, "nba": None}
HTML_PATH = os.path.join(OUT_DIR, "sports_predictor_pro.html")
JSON_PATH = os.path.join(OUT_DIR, "predictions_latest.json")
CSV_PATH = os.path.join(OUT_DIR, "predictions_latest.csv")


def load_or_build(force_refresh=False):
    if force_refresh or not os.path.exists(JSON_PATH) or STATE["fb"] is None:
        payload, fb, nhl, nba = run_pipeline(refresh=force_refresh)
        STATE["payload"] = payload
        STATE["fb"] = fb
        STATE["nhl"] = nhl
        STATE["nba"] = nba
    return STATE["payload"]


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return

        if path in ("/", "/index.html"):
            if os.path.exists(HTML_PATH):
                with open(HTML_PATH, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self._send_json({"error": "HTML interface not generated yet. Run predictor_cli.py first."}, 404)
            return

        if path == "/api/predictions":
            payload = load_or_build(force_refresh=False)
            self._send_json(payload)
            return

        if path == "/api/export/csv":
            if os.path.exists(CSV_PATH):
                with open(CSV_PATH, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="predictions_latest.csv"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self._send_json({"error": "CSV missing"}, 404)
            return

        if path == "/api/predict_custom":
            load_or_build(force_refresh=False)
            sport = qs.get("sport", ["football"])[0]
            home = qs.get("home", [""])[0]
            away = qs.get("away", [""])[0]
            league = qs.get("league", ["E0"])[0]
            b2b_h = int(qs.get("b2b_h", ["0"])[0])
            b2b_a = int(qs.get("b2b_a", ["0"])[0])
            if sport == "football":
                pr = STATE["fb"].predict(league, home, away)
                if not pr:
                    self._send_json({"error": "Ligue ou équipes inconnues"}, 400)
                    return
                res = analyze_football_match({"sport": "football", "league": league, "home_team": home, "away_team": away}, pr)
                self._send_json(res)
            elif sport == "nhl":
                pr = STATE["nhl"].predict(home, away, force_b2b_h=b2b_h, force_b2b_a=b2b_a)
                res = analyze_nhl_match({"sport": "nhl", "league": "NHL", "home_team": home, "away_team": away}, pr)
                self._send_json(res)
            elif sport == "nba":
                pr = STATE["nba"].predict(home, away, force_b2b_h=b2b_h, force_b2b_a=b2b_a)
                res = analyze_nba_match({"sport": "nba", "league": "NBA", "home_team": home, "away_team": away}, pr)
                self._send_json(res)
            else:
                self._send_json({"error": "Sport invalide"}, 400)
            return

        self._send_json({"error": "Route introuvable"}, 404)

    def do_POST(self):
        if self.path == "/api/refresh":
            payload = load_or_build(force_refresh=True)
            self._send_json({"status": "ok", "generated_at": payload["generated_at"], "counts": payload["counts"]})
            return
        self._send_json({"error": "Route introuvable"}, 404)

    def log_message(self, fmt, *args):
        print(f"[HTTP] {self.address_string()} - {fmt % args}")


def main():
    port = int(os.environ.get("PORT", "8765"))
    print(f"[SportsPredictor Pro] Initialisation des modèles sur http://0.0.0.0:{port} ...")
    load_or_build(force_refresh=False)
    srv = HTTPServer(("0.0.0.0", port), Handler)
    print(f"[SportsPredictor Pro] Serveur prêt sur http://localhost:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt du serveur.")


if __name__ == "__main__":
    main()
