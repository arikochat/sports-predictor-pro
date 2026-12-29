# SportsPredictor Pro

Interface web interactive autonome (Football, Hockey NHL, Basket NBA) avec prédictions mathématiques, simulations Monte Carlo (10 000 tirages par match), analyse des patterns de 1re mi-temps et **détecteur de vigilance marché / anomalies (0–100)**.

## Liens directs (GitHub Pages)

- **Application principale (`SportsPredictor Pro`)** : https://arikochat.github.io/sports-predictor-pro/
- **Laboratoire 1re mi-temps (`BTTS-NO MT` & `0-0`)** : https://arikochat.github.io/sports-predictor-pro/halftime_pattern_lab.html
- **Laboratoire backtest (30 256 matchs)** : https://arikochat.github.io/sports-predictor-pro/sports_math_lab.html
- **Données JSON / CSV** : `predictions_latest.json`, `predictions_latest.csv`, `results_integrity.json`

## Architecture : Front-end vs Back-end

- **Front-end statique (hébergé sur GitHub Pages)** : `index.html` embarque toutes les prédictions, le moteur Monte Carlo JS côté client (analyseur de duel personnalisé et simulateur de bankroll/Kelly), ainsi que le **score de vigilance marché** pour chaque match de football. Aucun serveur Python n'est requis pour utiliser l'interface.
- **Back-end Python (`backend/`)** : contient `predictor_cli.py`, `models.py`, `deep_analyzer.py`, `halftime_engine.py`, `integrity_detector.py`, `build_html.py`, `data_loader.py` et `app.py` (API REST locale). Pour rafraîchir automatiquement les données en ligne sans serveur dédié, il est possible d'exécuter `predictor_cli.py` via un workflow **GitHub Actions** quotidien (après adaptation des chemins locaux en chemins relatifs), ou d'héberger `app.py` sur un serveur Linux / PaaS Python (Render, Railway, Fly.io, etc.).

## Avertissement

Le score de vigilance marché (`0–100`) mesure uniquement des écarts statistiques entre sources de cotes (`Betfair Exchange`, moyenne, maximum et marge). Il sert de **filtre de prudence** (blessures tardives, rotations, informations asymétriques) et **ne prouve jamais** une fraude ou un match truqué. Aucun gain n'est garanti.
