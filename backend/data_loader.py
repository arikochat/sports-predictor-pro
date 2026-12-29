"""
Chargeur automatique de données historiques et de matchs à venir réels (Football, NHL, NBA).
Sources gratuites sans clé API :
  - Football : football-data.co.uk (historiques CSV + fixtures.csv avec cotes d'ouverture)
  - NHL      : API officielle api-web.nhle.com + ESPN NHL scoreboard (cotes DraftKings)
  - NBA      : ESPN NBA scoreboard (historique saison courante + matchs à venir + cotes DraftKings)
"""
import concurrent.futures
import csv
import datetime as dt
import json
import os
import urllib.request
import pandas as pd

BASE_DIR = "/home/antigravity/sports_predictor_app"
CACHE_DIR = os.path.join(BASE_DIR, "cache")
HIST_FOOTBALL_DIR = "/home/antigravity/sports_lab/data/football"
HIST_NHL_DIR = "/home/antigravity/sports_lab/data/nhl"
HIST_NBA_FILE = "/home/antigravity/sports_lab/data/nba/nba_2010_2024.csv"

FOOTBALL_LEAGUES = ["E0", "E1", "SP1", "I1", "D1", "F1", "P1", "SC0"]
LEAGUE_NAMES = {
    "E0": "Premier League",
    "E1": "Championship",
    "SP1": "La Liga",
    "I1": "Serie A",
    "D1": "Bundesliga",
    "F1": "Ligue 1",
    "P1": "Liga Portugal",
    "SC0": "Scottish Prem.",
}

# ESPN -> NHL/NBA standard abbreviation normalization
NHL_ABBR_MAP = {
    "TB": "TBL", "LA": "LAK", "NJ": "NJD", "SJ": "SJS",
    "UTAH": "UTA", "VEG": "VGK", "MON": "MTL", "WAS": "WSH",
    "CLS": "CBJ", "NAS": "NSH", "WIN": "WPG", "CLB": "CBJ",
}
NBA_ABBR_MAP = {
    "GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS",
    "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX", "BKN": "BKN",
}

os.makedirs(CACHE_DIR, exist_ok=True)


def _http_get(url, timeout=12):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 SportsPredictorPro/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def refresh_football_data(force=False):
    """Télécharge fixtures.csv et les CSV de la saison 2026-27 (plus 2025-26 pour ligues secondaires)."""
    out_fix = os.path.join(CACHE_DIR, "fixtures.csv")
    if force or not os.path.exists(out_fix):
        raw = _http_get("https://www.football-data.co.uk/fixtures.csv")
        with open(out_fix, "wb") as f:
            f.write(raw)

    for lg in FOOTBALL_LEAGUES:
        for season in ["2526", "2627"]:
            local_lab = os.path.join(HIST_FOOTBALL_DIR, f"{lg}_{season}.csv")
            local_cache = os.path.join(CACHE_DIR, f"fb_{lg}_{season}.csv")
            if season == "2526" and os.path.exists(local_lab) and not force:
                continue
            if not force and os.path.exists(local_cache):
                continue
            url = f"https://www.football-data.co.uk/mmz4281/{season}/{lg}.csv"
            try:
                raw = _http_get(url, timeout=12)
                if raw.startswith(b"Div") or raw.startswith(b"\xef\xbb\xbfDiv"):
                    with open(local_cache, "wb") as f:
                        f.write(raw)
            except Exception:
                pass


def load_football_history():
    dfs = []
    seen = set()
    for lg in FOOTBALL_LEAGUES:
        for season in ["2223", "2324", "2425", "2526", "2627"]:
            # Prefer fresh cache over older lab snapshot
            c_path = os.path.join(CACHE_DIR, f"fb_{lg}_{season}.csv")
            l_path = os.path.join(HIST_FOOTBALL_DIR, f"{lg}_{season}.csv")
            path = c_path if os.path.exists(c_path) else (l_path if os.path.exists(l_path) else None)
            if not path or (lg, season) in seen:
                continue
            seen.add((lg, season))
            try:
                df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
                df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "Date"]).copy()
                df["League"] = lg
                df["Season"] = season
                df["DateParsed"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
                df = df.dropna(subset=["DateParsed"])
                for col in ["FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC", "HxG", "AxG"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                dfs.append(df)
            except Exception:
                continue
    if not dfs:
        return pd.DataFrame()
    full = pd.concat(dfs, ignore_index=True).sort_values(["DateParsed", "League"]).reset_index(drop=True)
    return full


def load_football_fixtures():
    path = os.path.join(CACHE_DIR, "fixtures.csv")
    if not os.path.exists(path):
        refresh_football_data(force=True)
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    df = df.dropna(subset=["Div", "HomeTeam", "AwayTeam", "Date"]).copy()
    df = df[df["Div"].isin(FOOTBALL_LEAGUES)].copy()
    for col in ["B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA", "MaxH", "MaxD", "MaxA",
                "BFEH", "BFED", "BFEA", "Avg>2.5", "Avg<2.5", "B365>2.5", "B365<2.5",
                "BFE>2.5", "BFE<2.5", "AHh", "AvgAHH", "AvgAHA", "PSH", "PSD", "PSA"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["DateParsed"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.sort_values(["DateParsed", "Time", "Div"]).reset_index(drop=True)
    fixtures = []
    for _, r in df.iterrows():
        oh = r.get("BFEH") if pd.notna(r.get("BFEH")) else (r.get("AvgH") if pd.notna(r.get("AvgH")) else r.get("B365H"))
        od = r.get("BFED") if pd.notna(r.get("BFED")) else (r.get("AvgD") if pd.notna(r.get("AvgD")) else r.get("B365D"))
        oa = r.get("BFEA") if pd.notna(r.get("BFEA")) else (r.get("AvgA") if pd.notna(r.get("AvgA")) else r.get("B365A"))
        avg_h = r.get("AvgH") if pd.notna(r.get("AvgH")) else oh
        avg_d = r.get("AvgD") if pd.notna(r.get("AvgD")) else od
        avg_a = r.get("AvgA") if pd.notna(r.get("AvgA")) else oa
        oo25 = r.get("BFE>2.5") if pd.notna(r.get("BFE>2.5")) else (r.get("Avg>2.5") if pd.notna(r.get("Avg>2.5")) else r.get("B365>2.5"))
        ou25 = r.get("BFE<2.5") if pd.notna(r.get("BFE<2.5")) else (r.get("Avg<2.5") if pd.notna(r.get("Avg<2.5")) else r.get("B365<2.5"))
        fixtures.append({
            "sport": "football",
            "league": r["Div"],
            "league_name": LEAGUE_NAMES.get(r["Div"], r["Div"]),
            "date": r["DateParsed"].strftime("%Y-%m-%d") if pd.notna(r["DateParsed"]) else str(r["Date"]),
            "time": str(r.get("Time", "")),
            "home_team": str(r["HomeTeam"]),
            "away_team": str(r["AwayTeam"]),
            "referee": str(r.get("Referee", "")) if pd.notna(r.get("Referee")) else "",
            "odds_h": float(oh) if pd.notna(oh) else None,
            "odds_d": float(od) if pd.notna(od) else None,
            "odds_a": float(oa) if pd.notna(oa) else None,
            "avg_odds_h": float(avg_h) if pd.notna(avg_h) else None,
            "avg_odds_d": float(avg_d) if pd.notna(avg_d) else None,
            "avg_odds_a": float(avg_a) if pd.notna(avg_a) else None,
            "odds_source": "Betfair Exch." if pd.notna(r.get("BFEH")) else "Moyenne marché",
            "odds_o25": float(oo25) if pd.notna(oo25) else None,
            "odds_u25": float(ou25) if pd.notna(ou25) else None,
            "ah_line": float(r["AHh"]) if pd.notna(r.get("AHh")) else None,
            "ah_odds_h": float(r["AvgAHH"]) if pd.notna(r.get("AvgAHH")) else None,
            "ah_odds_a": float(r["AvgAHA"]) if pd.notna(r.get("AvgAHA")) else None,
        })
    return fixtures


def american_to_decimal(am):
    if am is None:
        return None
    try:
        v = float(am)
    except Exception:
        return None
    if v == 0:
        return None
    if v > 0:
        return round(1.0 + v / 100.0, 3)
    return round(1.0 + 100.0 / abs(v), 3)


def refresh_nhl_current_season(force=False):
    out_path = os.path.join(CACHE_DIR, "nhl_api_2627.csv")
    if not force and os.path.exists(out_path):
        return out_path
    today = dt.date.today()
    start = dt.date(2026, 10, 1)
    url = f"https://api-web.nhle.com/v1/schedule/{start.isoformat()}"
    seen = set()
    rows = []
    req_count = 0
    while url and req_count < 25:
        try:
            data = json.loads(_http_get(url, timeout=12).decode())
        except Exception:
            break
        req_count += 1
        stop = False
        for day in data.get("gameWeek", []):
            d_str = day.get("date", "")
            for g in day.get("games", []):
                if g.get("season") != 20262027 or g.get("gameType") != 2:
                    continue
                if g.get("gameState") not in ("OFF", "FINAL"):
                    continue
                gid = g.get("id")
                if gid in seen:
                    continue
                seen.add(gid)
                h = g.get("homeTeam", {})
                a = g.get("awayTeam", {})
                rows.append({
                    "game_id": gid,
                    "date": d_str,
                    "season": 20262027,
                    "home_team": h.get("abbrev"),
                    "away_team": a.get("abbrev"),
                    "home_score": h.get("score"),
                    "away_score": a.get("score"),
                    "last_period_type": g.get("gameOutcome", {}).get("lastPeriodType", "REG"),
                    "neutral_site": int(bool(g.get("neutralSite", False))),
                })
            if d_str and d_str >= today.isoformat():
                stop = True
        nxt = data.get("nextStartDate")
        if stop or not nxt or nxt > (today + dt.timedelta(days=2)).isoformat():
            break
        url = f"https://api-web.nhle.com/v1/schedule/{nxt}"
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["game_id", "date", "season", "home_team", "away_team",
                                          "home_score", "away_score", "last_period_type", "neutral_site"])
        w.writeheader()
        w.writerows(rows)
    return out_path


def load_nhl_history():
    dfs = []
    for fname in ["nhl_api_2324.csv", "nhl_api_2425.csv", "nhl_api_2526.csv"]:
        p = os.path.join(HIST_NHL_DIR, fname)
        if os.path.exists(p):
            dfs.append(pd.read_csv(p))
    p26 = os.path.join(CACHE_DIR, "nhl_api_2627.csv")
    if os.path.exists(p26):
        dfs.append(pd.read_csv(p26))
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["game_id"])
    df["DateParsed"] = pd.to_datetime(df["date"])
    df = df.sort_values(["DateParsed", "game_id"]).reset_index(drop=True)
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    return df


def _fetch_espn_scoreboard(sport_path, date_str):
    url = f"https://site.api.espn.com/apis/site/v2/sports/{sport_path}/scoreboard?dates={date_str}"
    try:
        return date_str, json.loads(_http_get(url, timeout=10).decode())
    except Exception:
        return date_str, {"events": []}


def fetch_nhl_fixtures(days_ahead=3):
    today = dt.date.today()
    dates = [(today + dt.timedelta(days=i)).strftime("%Y%m%d") for i in range(days_ahead)]
    fixtures = []
    for ds in dates:
        _, data = _fetch_espn_scoreboard("hockey/nhl", ds)
        for ev in data.get("events", []):
            st_name = ev.get("status", {}).get("type", {}).get("name", "")
            if st_name == "STATUS_FINAL":
                continue
            comp = ev["competitions"][0]
            comps = {c["homeAway"]: c for c in comp["competitors"]}
            hc, ac = comps.get("home"), comps.get("away")
            if not hc or not ac:
                continue
            h_raw = hc["team"]["abbreviation"]
            a_raw = ac["team"]["abbreviation"]
            h_ab = NHL_ABBR_MAP.get(h_raw, h_raw)
            a_ab = NHL_ABBR_MAP.get(a_raw, a_raw)
            odds_list = comp.get("odds", [])
            ou_line = None
            fav_ml_details = None
            ml_home = None
            ml_away = None
            if odds_list:
                o0 = odds_list[0]
                ou_line = float(o0["overUnder"]) if o0.get("overUnder") is not None else None
                fav_ml_details = o0.get("details")
                # Try reading explicit moneyline from ESPN payload
                hm_obj = o0.get("homeTeamOdds", {})
                am_obj = o0.get("awayTeamOdds", {})
                if hm_obj.get("moneyLine") is not None:
                    ml_home = american_to_decimal(hm_obj.get("moneyLine"))
                if am_obj.get("moneyLine") is not None:
                    ml_away = american_to_decimal(am_obj.get("moneyLine"))
                # Fallback parse "OTT -148"
                if (ml_home is None or ml_away is None) and fav_ml_details:
                    parts = fav_ml_details.split()
                    if len(parts) == 2:
                        try:
                            am = float(parts[1])
                            fav_ab = NHL_ABBR_MAP.get(parts[0], parts[0])
                            if fav_ab == h_ab:
                                ml_home = american_to_decimal(am)
                            elif fav_ab == a_ab:
                                ml_away = american_to_decimal(am)
                        except Exception:
                            pass
            fixtures.append({
                "sport": "nhl",
                "league": "NHL",
                "league_name": "NHL",
                "date": f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}",
                "time": ev["date"][11:16] + " UTC",
                "home_team": h_ab,
                "away_team": a_ab,
                "home_name": hc["team"].get("shortDisplayName", h_ab),
                "away_name": ac["team"].get("shortDisplayName", a_ab),
                "home_record": hc.get("records", [{}])[0].get("summary", ""),
                "away_record": ac.get("records", [{}])[0].get("summary", ""),
                "over_under_line": ou_line,
                "odds_details": fav_ml_details or "",
                "odds_h": ml_home,
                "odds_a": ml_away,
            })
    return fixtures


def refresh_nba_current_season(force=False):
    """Récupère les matchs NBA 2026-27 joués depuis octobre 2026 via l'API ESPN en parallèle."""
    out_path = os.path.join(CACHE_DIR, "nba_espn_2627.csv")
    if not force and os.path.exists(out_path):
        return out_path
    start = dt.date(2026, 10, 20)
    end = dt.date.today()
    date_list = []
    cur = start
    while cur <= end:
        date_list.append(cur.strftime("%Y%m%d"))
        cur += dt.timedelta(days=1)

    rows = []
    seen = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(lambda ds: _fetch_espn_scoreboard("basketball/nba", ds), date_list))
    for ds, data in results:
        for ev in data.get("events", []):
            if ev.get("status", {}).get("type", {}).get("name") != "STATUS_FINAL":
                continue
            gid = ev.get("id")
            if gid in seen:
                continue
            seen.add(gid)
            comp = ev["competitions"][0]
            comps = {c["homeAway"]: c for c in comp["competitors"]}
            hc, ac = comps.get("home"), comps.get("away")
            if not hc or not ac:
                continue
            try:
                hs = int(hc["score"])
                as_ = int(ac["score"])
            except Exception:
                continue
            rows.append({
                "GAME_ID": gid,
                "GAME_DATE": f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}",
                "HOME": NBA_ABBR_MAP.get(hc["team"]["abbreviation"], hc["team"]["abbreviation"]),
                "AWAY": NBA_ABBR_MAP.get(ac["team"]["abbreviation"], ac["team"]["abbreviation"]),
                "PTS_H": hs,
                "PTS_A": as_,
            })
    rows.sort(key=lambda x: (x["GAME_DATE"], x["GAME_ID"]))
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["GAME_ID", "GAME_DATE", "HOME", "AWAY", "PTS_H", "PTS_A"])
        w.writeheader()
        w.writerows(rows)
    return out_path


def load_nba_recent_games():
    p = os.path.join(CACHE_DIR, "nba_espn_2627.csv")
    if not os.path.exists(p):
        refresh_nba_current_season(force=True)
    df = pd.read_csv(p)
    df["DateParsed"] = pd.to_datetime(df["GAME_DATE"])
    return df.sort_values(["DateParsed", "GAME_ID"]).reset_index(drop=True)


def fetch_nba_fixtures(days_ahead=3):
    today = dt.date.today()
    dates = [(today + dt.timedelta(days=i)).strftime("%Y%m%d") for i in range(days_ahead)]
    fixtures = []
    for ds in dates:
        _, data = _fetch_espn_scoreboard("basketball/nba", ds)
        for ev in data.get("events", []):
            st_name = ev.get("status", {}).get("type", {}).get("name", "")
            if st_name == "STATUS_FINAL":
                continue
            comp = ev["competitions"][0]
            comps = {c["homeAway"]: c for c in comp["competitors"]}
            hc, ac = comps.get("home"), comps.get("away")
            if not hc or not ac:
                continue
            h_ab = NBA_ABBR_MAP.get(hc["team"]["abbreviation"], hc["team"]["abbreviation"])
            a_ab = NBA_ABBR_MAP.get(ac["team"]["abbreviation"], ac["team"]["abbreviation"])
            odds_list = comp.get("odds", [])
            spread_home = None
            ou_line = None
            details = ""
            ml_home = None
            ml_away = None
            if odds_list:
                o0 = odds_list[0]
                details = o0.get("details") or ""
                ou_line = float(o0["overUnder"]) if o0.get("overUnder") is not None else None
                if o0.get("spread") is not None:
                    # ESPN 'spread' is usually signed for home team or unsigned with details; parse details first!
                    parts = details.split()
                    if len(parts) == 2:
                        try:
                            fav_ab = NBA_ABBR_MAP.get(parts[0], parts[0])
                            val = float(parts[1])
                            spread_home = val if fav_ab == h_ab else -val
                        except Exception:
                            spread_home = float(o0["spread"])
                    else:
                        spread_home = float(o0["spread"])
                hm_obj = o0.get("homeTeamOdds", {})
                am_obj = o0.get("awayTeamOdds", {})
                if hm_obj.get("moneyLine") is not None:
                    ml_home = american_to_decimal(hm_obj.get("moneyLine"))
                if am_obj.get("moneyLine") is not None:
                    ml_away = american_to_decimal(am_obj.get("moneyLine"))
            fixtures.append({
                "sport": "nba",
                "league": "NBA",
                "league_name": "NBA",
                "date": f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}",
                "time": ev["date"][11:16] + " UTC",
                "home_team": h_ab,
                "away_team": a_ab,
                "home_name": hc["team"].get("shortDisplayName", h_ab),
                "away_name": ac["team"].get("shortDisplayName", a_ab),
                "home_record": hc.get("records", [{}])[0].get("summary", ""),
                "away_record": ac.get("records", [{}])[0].get("summary", ""),
                "spread_home": spread_home,
                "over_under_line": ou_line,
                "odds_details": details,
                "odds_h": ml_home,
                "odds_a": ml_away,
            })
    return fixtures


def refresh_all(force=False):
    print("[data_loader] Mise à jour Football (football-data.co.uk)...")
    refresh_football_data(force=force)
    print("[data_loader] Mise à jour NHL 2026-27 (API officielle NHL)...")
    refresh_nhl_current_season(force=force)
    print("[data_loader] Mise à jour NBA 2026-27 (API ESPN)...")
    refresh_nba_current_season(force=force)
    print("[data_loader] Synchronisation terminée.")


if __name__ == "__main__":
    refresh_all(force=True)
    print("Football fixtures:", len(load_football_fixtures()))
    print("NHL 2026-27 games:", len(load_nhl_history()))
    print("NHL fixtures:", len(fetch_nhl_fixtures()))
    print("NBA 2026-27 games:", len(load_nba_recent_games()))
    print("NBA fixtures:", len(fetch_nba_fixtures()))
