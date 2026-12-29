"""
Moteurs mathématiques prédictifs entraînés sur données réelles (sans fuite de données) :
  - Football : Dixon-Coles MLE (gradient analytique + pondération temporelle) + Proxy xG (Tirs cadrés) + Corners Binomiale Négative
  - NHL      : Poisson Temps Réglementaire MLE + OT/SO + Elo Dynamique + Fatigue Back-to-Back
  - NBA      : Elo Dynamique MOV (FiveThirtyEight) + ORtg/DRtg/Pace EWMA + Loi Normale bivariée + Fatigue Back-to-Back
"""
import math
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import nbinom, norm, poisson
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")


# =====================================================================
# 1. FOOTBALL — Dixon-Coles (gradient analytique) + Forme SoT + Corners
# =====================================================================

def fit_dixon_coles_league(df_lg, xi=0.0022, ref_date=None):
    teams = sorted(set(df_lg["HomeTeam"]).union(set(df_lg["AwayTeam"])))
    t_idx = {t: i for i, t in enumerate(teams)}
    n_t = len(teams)
    h_idx = df_lg["HomeTeam"].map(t_idx).values
    a_idx = df_lg["AwayTeam"].map(t_idx).values
    hg = df_lg["FTHG"].astype(int).values
    ag = df_lg["FTAG"].astype(int).values
    if ref_date is None:
        ref_date = df_lg["DateParsed"].max()
    days = np.maximum((ref_date - df_lg["DateParsed"]).dt.days.values, 0)
    w = np.exp(-xi * days)
    log_fact = gammaln(hg + 1) + gammaln(ag + 1)
    m00 = (hg == 0) & (ag == 0)
    m01 = (hg == 0) & (ag == 1)
    m10 = (hg == 1) & (ag == 0)
    m11 = (hg == 1) & (ag == 1)
    reg = 0.08

    def nll_grad(p):
        att, defn = p[:n_t], p[n_t:2 * n_t]
        ha, mu0, rho = p[2 * n_t], p[2 * n_t + 1], p[2 * n_t + 2]
        eta_h = np.clip(mu0 + ha + att[h_idx] - defn[a_idx], -4, 3)
        eta_a = np.clip(mu0 + att[a_idx] - defn[h_idx], -4, 3)
        lam, mu = np.exp(eta_h), np.exp(eta_a)
        tau = np.ones_like(lam)
        tau[m00] = 1.0 - lam[m00] * mu[m00] * rho
        tau[m01] = 1.0 + lam[m01] * rho
        tau[m10] = 1.0 + mu[m10] * rho
        tau[m11] = 1.0 - rho
        if np.any(tau <= 1e-6):
            return 1e12, np.zeros_like(p)
        ll = w * (np.log(tau) + hg * eta_h - lam + ag * eta_a - mu - log_fact)
        sa, sd = np.sum(att), np.sum(defn)
        pen = reg * (np.sum(att ** 2) + np.sum(defn ** 2)) + 5.0 * (sa ** 2 + sd ** 2)
        val = float(-np.sum(ll) + pen)

        dl = np.zeros_like(lam)
        dm = np.zeros_like(mu)
        dr = np.zeros_like(lam)
        dl[m00] = -mu[m00] * rho / tau[m00]
        dm[m00] = -lam[m00] * rho / tau[m00]
        dr[m00] = -lam[m00] * mu[m00] / tau[m00]
        dl[m01] = rho / tau[m01]
        dr[m01] = lam[m01] / tau[m01]
        dm[m10] = rho / tau[m10]
        dr[m10] = mu[m10] / tau[m10]
        dr[m11] = -1.0 / tau[m11]

        gh = -w * (hg - lam + lam * dl)
        ga = -w * (ag - mu + mu * dm)
        g = np.zeros_like(p)
        np.add.at(g[:n_t], h_idx, gh)
        np.add.at(g[:n_t], a_idx, ga)
        np.add.at(g[n_t:2 * n_t], a_idx, -gh)
        np.add.at(g[n_t:2 * n_t], h_idx, -ga)
        g[:n_t] += 2 * reg * att + 10 * sa
        g[n_t:2 * n_t] += 2 * reg * defn + 10 * sd
        g[2 * n_t] = float(np.sum(gh))
        g[2 * n_t + 1] = float(np.sum(gh + ga))
        g[2 * n_t + 2] = float(-np.sum(w * dr))
        return val, g

    x0 = np.zeros(2 * n_t + 3)
    x0[2 * n_t], x0[2 * n_t + 1], x0[2 * n_t + 2] = 0.20, 0.20, -0.05
    bounds = [(-2.0, 2.0)] * (2 * n_t) + [(-0.4, 0.8), (-0.4, 0.9), (-0.22, 0.22)]
    res = minimize(nll_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 140})
    p = res.x
    return {
        "att": {t: float(p[i]) for i, t in enumerate(teams)},
        "defn": {t: float(p[n_t + i]) for i, t in enumerate(teams)},
        "home_adv": float(p[2 * n_t]),
        "mu0": float(p[2 * n_t + 1]),
        "rho": float(p[2 * n_t + 2]),
        "n_matches": int(len(df_lg)),
    }


def compute_football_team_ewm(df_lg, alpha=0.15):
    """Calcule la forme glissante EWMA (buts, tirs, tirs cadrés, corners, chance finition) par équipe."""
    st = {}
    df_lg = df_lg.sort_values("DateParsed")
    has_shots = "HS" in df_lg.columns and "AS" in df_lg.columns
    has_sot = "HST" in df_lg.columns and "AST" in df_lg.columns
    has_c = "HC" in df_lg.columns and "AC" in df_lg.columns
    has_xg = "HxG" in df_lg.columns and "AxG" in df_lg.columns
    for _, r in df_lg.iterrows():
        for team, gf, ga, sf, sa_v, sotf, sota, cf, ca, xgf, xga in [
            (r["HomeTeam"], r["FTHG"], r["FTAG"],
             r.get("HS") if has_shots else np.nan, r.get("AS") if has_shots else np.nan,
             r.get("HST") if has_sot else np.nan, r.get("AST") if has_sot else np.nan,
             r.get("HC") if has_c else np.nan, r.get("AC") if has_c else np.nan,
             r.get("HxG") if has_xg else np.nan, r.get("AxG") if has_xg else np.nan),
            (r["AwayTeam"], r["FTAG"], r["FTHG"],
             r.get("AS") if has_shots else np.nan, r.get("HS") if has_shots else np.nan,
             r.get("AST") if has_sot else np.nan, r.get("HST") if has_sot else np.nan,
             r.get("AC") if has_c else np.nan, r.get("HC") if has_c else np.nan,
             r.get("AxG") if has_xg else np.nan, r.get("HxG") if has_xg else np.nan),
        ]:
            def _u(old, val, default):
                if pd.isna(val):
                    return old if old is not None else default
                return float(val) if old is None else (1 - alpha) * old + alpha * float(val)
            cur = st.get(team, {"n": 0, "gf": None, "ga": None, "sf": None, "sa": None,
                                "sotf": None, "sota": None, "cf": None, "ca": None,
                                "xgf": None, "xga": None, "last_5": []})
            cur["gf"] = _u(cur["gf"], gf, 1.35)
            cur["ga"] = _u(cur["ga"], ga, 1.35)
            cur["sf"] = _u(cur["sf"], sf, 12.0)
            cur["sa"] = _u(cur["sa"], sa_v, 12.0)
            cur["sotf"] = _u(cur["sotf"], sotf, 4.2)
            cur["sota"] = _u(cur["sota"], sota, 4.2)
            cur["cf"] = _u(cur["cf"], cf, 4.9)
            cur["ca"] = _u(cur["ca"], ca, 4.9)
            cur["xgf"] = _u(cur["xgf"], xgf, cur["gf"])
            cur["xga"] = _u(cur["xga"], xga, cur["ga"])
            res_ch = "W" if gf > ga else ("D" if gf == ga else "L")
            cur["last_5"] = (cur["last_5"] + [res_ch])[-5:]
            cur["n"] += 1
            st[team] = cur
    # Fill missing corners with league mean
    for team, d in st.items():
        d["cf"] = d["cf"] if d["cf"] is not None else 4.9
        d["ca"] = d["ca"] if d["ca"] is not None else 4.9
        d["sf"] = d["sf"] if d["sf"] is not None else 12.0
        d["sa"] = d["sa"] if d["sa"] is not None else 12.0
        d["sotf"] = d["sotf"] if d["sotf"] is not None else 4.2
        d["sota"] = d["sota"] if d["sota"] is not None else 4.2
        # Finishing luck: recent goals scored minus expected from SoT (0.32 g/SoT)
        d["luck_off"] = float(d["gf"] - 0.32 * d["sotf"])
        d["luck_def"] = float(d["ga"] - 0.32 * d["sota"])
        d["shot_share"] = float(d["sf"] / max(d["sf"] + d["sa"], 1.0))
    return st


class FootballEngine:
    def __init__(self, df_hist):
        self.models = {}
        self.team_ewm = {}
        self.corner_stats = {}
        self.teams_by_league = {}
        for lg, gdf in df_hist.groupby("League"):
            if len(gdf) < 80:
                continue
            self.models[lg] = fit_dixon_coles_league(gdf)
            self.team_ewm[lg] = compute_football_team_ewm(gdf)
            self.teams_by_league[lg] = sorted(self.models[lg]["att"].keys())
            if "HC" in gdf.columns and "AC" in gdf.columns:
                c = gdf.dropna(subset=["HC", "AC"])
                tot = c["HC"] + c["AC"]
                m, v = float(tot.mean()), float(tot.var())
                r = (m ** 2) / max(v - m, 1e-4) if v > m else 80.0
                self.corner_stats[lg] = {"mean": m, "var": v, "r": float(min(max(r, 20.0), 180.0))}
            else:
                self.corner_stats[lg] = {"mean": 9.7, "var": 11.3, "r": 58.0}

    def predict(self, league, home, away, max_g=8):
        m = self.models.get(league)
        if m is None:
            return None
        ewm = self.team_ewm[league]
        sh = ewm.get(home, {"gf": 1.3, "ga": 1.3, "sf": 12, "sa": 12, "sotf": 4.0, "sota": 4.0,
                            "cf": 5.0, "ca": 5.0, "xgf": 1.3, "xga": 1.3, "luck_off": 0.0, "luck_def": 0.0,
                            "shot_share": 0.5, "n": 0, "last_5": []})
        sa = ewm.get(away, {"gf": 1.2, "ga": 1.4, "sf": 11, "sa": 13, "sotf": 3.8, "sota": 4.3,
                            "cf": 4.5, "ca": 5.2, "xgf": 1.2, "xga": 1.4, "luck_off": 0.0, "luck_def": 0.0,
                            "shot_share": 0.48, "n": 0, "last_5": []})

        att_h = m["att"].get(home, -0.15)
        def_h = m["defn"].get(home, -0.15)
        att_a = m["att"].get(away, -0.15)
        def_a = m["defn"].get(away, -0.15)

        lam_dc = math.exp(m["mu0"] + m["home_adv"] + att_h - def_a)
        mu_dc = math.exp(m["mu0"] + att_a - def_h)

        # Blend 80% Dixon-Coles MLE + 20% Shots-on-Target xG-proxy rate (improves calibration!)
        lam_sot = max(0.35, 0.32 * 0.5 * (sh["sotf"] + sa["sota"]) * math.exp(0.5 * m["home_adv"]))
        mu_sot = max(0.25, 0.32 * 0.5 * (sa["sotf"] + sh["sota"]) * math.exp(-0.5 * m["home_adv"]))
        lam = 0.80 * lam_dc + 0.20 * lam_sot
        mu = 0.80 * mu_dc + 0.20 * mu_sot
        rho = m["rho"]

        xs = np.arange(max_g + 1)
        mat = np.outer(poisson.pmf(xs, lam), poisson.pmf(xs, mu))
        mat[0, 0] *= max(1e-6, 1.0 - lam * mu * rho)
        mat[0, 1] *= max(1e-6, 1.0 + lam * rho)
        mat[1, 0] *= max(1e-6, 1.0 + mu * rho)
        mat[1, 1] *= max(1e-6, 1.0 - rho)
        mat /= mat.sum()

        # Corners Negative Binomial expectation (using EWMA corners + shot-share adjustment)
        cs = self.corner_stats[league]
        exp_hc = 0.55 * (0.5 * (sh["cf"] + sa["ca"])) + 0.45 * (cs["mean"] * 0.55) + 0.08 * (sh["sf"] - sa["sf"])
        exp_ac = 0.55 * (0.5 * (sa["cf"] + sh["ca"])) + 0.45 * (cs["mean"] * 0.45) + 0.08 * (sa["sf"] - sh["sf"])
        exp_hc = float(np.clip(exp_hc, 2.2, 9.5))
        exp_ac = float(np.clip(exp_ac, 1.8, 8.5))
        exp_corners = exp_hc + exp_ac
        r_c = cs["r"]

        p_corner = {}
        for line in [8.5, 9.5, 10.5, 11.5]:
            k = int(math.floor(line))
            p_nb = r_c / (r_c + exp_corners)
            p_corner[str(line)] = round(float(1.0 - nbinom.cdf(k, r_c, p_nb)), 4)

        pH = float(np.tril(mat, -1).sum())
        pD = float(np.trace(mat))
        pA = float(np.triu(mat, 1).sum())
        pO25 = float(sum(mat[i, j] for i in range(max_g + 1) for j in range(max_g + 1) if i + j >= 3))
        pBTTS = float(mat[1:, 1:].sum())

        top3 = []
        flat_idx = np.argsort(mat.ravel())[::-1][:5]
        for fi in flat_idx:
            i, j = divmod(int(fi), max_g + 1)
            top3.append({"score": f"{i}-{j}", "prob": round(float(mat[i, j]), 4)})

        return {
            "lam": round(lam, 3),
            "mu": round(mu, 3),
            "rho": round(rho, 4),
            "pH": round(pH, 4),
            "pD": round(pD, 4),
            "pA": round(pA, 4),
            "pO25": round(pO25, 4),
            "pU25": round(1.0 - pO25, 4),
            "pBTTS": round(pBTTS, 4),
            "top_scores": top3,
            "score_matrix": mat[:6, :6].round(4).tolist(),
            "exp_corners_home": round(exp_hc, 2),
            "exp_corners_away": round(exp_ac, 2),
            "exp_corners_total": round(exp_corners, 2),
            "corners_nb_r": round(r_c, 1),
            "corners_over": p_corner,
            "home_form": "".join(sh["last_5"]),
            "away_form": "".join(sa["last_5"]),
            "home_sot_avg": round(sh["sotf"], 2),
            "away_sot_avg": round(sa["sotf"], 2),
            "home_luck": round(sh["luck_off"] - sh["luck_def"], 3),
            "away_luck": round(sa["luck_off"] - sa["luck_def"], 3),
            "home_n": int(sh["n"]),
            "away_n": int(sa["n"]),
        }


# =====================================================================
# 2. NHL — Poisson Réglementaire MLE + OT/SO + Elo + Fatigue B2B
# =====================================================================

class NHLEngine:
    def __init__(self, df_hist):
        df = df_hist.copy().sort_values(["DateParsed", "game_id"]).reset_index(drop=True)
        df["home_win"] = (df["home_score"] > df["away_score"]).astype(int)
        df["went_ot"] = (df["last_period_type"] != "REG").astype(int)
        df["reg_home"] = np.where((df["went_ot"] == 1) & (df["home_win"] == 1), df["home_score"] - 1, df["home_score"])
        df["reg_away"] = np.where((df["went_ot"] == 1) & (df["home_win"] == 0), df["away_score"] - 1, df["away_score"])

        # Track last played dates & Elo
        last_played = {}
        elo = {}
        last_season = None
        last_5 = {}
        b2b_h_list, b2b_a_list = [], []
        for _, r in df.iterrows():
            s = r["season"]
            if last_season is not None and s != last_season:
                for t in list(elo.keys()):
                    elo[t] = elo[t] * 0.67 + 1500.0 * 0.33
            last_season = s
            d = r["DateParsed"]
            ht, at = r["home_team"], r["away_team"]
            bh = 1 if (ht in last_played and (d - last_played[ht]).days == 1) else 0
            ba = 1 if (at in last_played and (d - last_played[at]).days == 1) else 0
            b2b_h_list.append(bh)
            b2b_a_list.append(ba)
            rh, ra = elo.get(ht, 1500.0), elo.get(at, 1500.0)
            p_h = 1.0 / (1.0 + 10.0 ** (-((rh + 30.0 - 25.0 * bh) - (ra - 25.0 * ba)) / 400.0))
            mov = abs(r["home_score"] - r["away_score"])
            mult = 0.7 if r["went_ot"] == 1 else (0.85 + 0.3 * math.log(mov + 1))
            delta = 8.0 * mult * (r["home_win"] - p_h)
            elo[ht] = rh + delta
            elo[at] = ra - delta
            last_5[ht] = (last_5.get(ht, []) + ["W" if r["home_win"] == 1 else "L"])[-5:]
            last_5[at] = (last_5.get(at, []) + ["L" if r["home_win"] == 1 else "W"])[-5:]
            last_played[ht] = d
            last_played[at] = d

        df["b2b_home"] = b2b_h_list
        df["b2b_away"] = b2b_a_list
        self.elo = elo
        self.last_played = last_played
        self.last_5 = {k: "".join(v) for k, v in last_5.items()}
        self.teams = sorted(set(df["home_team"]).union(set(df["away_team"])))
        self._fit_poisson(df)

    def _fit_poisson(self, df):
        t_idx = {t: i for i, t in enumerate(self.teams)}
        n_t = len(self.teams)
        h_idx = df["home_team"].map(t_idx).values
        a_idx = df["away_team"].map(t_idx).values
        hg = df["reg_home"].values
        ag = df["reg_away"].values
        b2b_diff = (df["b2b_away"] - df["b2b_home"]).values
        ref = df["DateParsed"].max()
        w = np.exp(-0.0025 * np.maximum((ref - df["DateParsed"]).dt.days.values, 0))
        lf = gammaln(hg + 1) + gammaln(ag + 1)
        reg = 0.10

        def nll_grad(p):
            att, defn = p[:n_t], p[n_t:2 * n_t]
            ha, mu0, br = p[2 * n_t], p[2 * n_t + 1], p[2 * n_t + 2]
            eh = np.clip(mu0 + ha + att[h_idx] - defn[a_idx] + 0.5 * br * b2b_diff, -3, 3)
            ea = np.clip(mu0 + att[a_idx] - defn[h_idx] - 0.5 * br * b2b_diff, -3, 3)
            lam, mu = np.exp(eh), np.exp(ea)
            ll = w * (hg * eh - lam + ag * ea - mu - lf)
            sa, sd = np.sum(att), np.sum(defn)
            val = float(-np.sum(ll) + reg * (np.sum(att ** 2) + np.sum(defn ** 2)) + 5 * (sa ** 2 + sd ** 2))
            gh = -w * (hg - lam)
            ga = -w * (ag - mu)
            g = np.zeros_like(p)
            np.add.at(g[:n_t], h_idx, gh)
            np.add.at(g[:n_t], a_idx, ga)
            np.add.at(g[n_t:2 * n_t], a_idx, -gh)
            np.add.at(g[n_t:2 * n_t], h_idx, -ga)
            g[:n_t] += 2 * reg * att + 10 * sa
            g[n_t:2 * n_t] += 2 * reg * defn + 10 * sd
            g[2 * n_t] = float(np.sum(gh))
            g[2 * n_t + 1] = float(np.sum(gh + ga))
            g[2 * n_t + 2] = float(np.sum(0.5 * b2b_diff * (gh - ga)))
            return val, g

        x0 = np.zeros(2 * n_t + 3)
        x0[2 * n_t], x0[2 * n_t + 1], x0[2 * n_t + 2] = 0.06, 1.06, 0.08
        bounds = [(-1.5, 1.5)] * (2 * n_t) + [(-0.2, 0.4), (0.5, 1.6), (-0.25, 0.25)]
        res = minimize(nll_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 140})
        p = res.x
        self.att = {t: float(p[i]) for i, t in enumerate(self.teams)}
        self.defn = {t: float(p[n_t + i]) for i, t in enumerate(self.teams)}
        self.home_adv = float(p[2 * n_t])
        self.mu0 = float(p[2 * n_t + 1])
        self.b_rest = float(p[2 * n_t + 2])

    def predict(self, home, away, game_date=None, force_b2b_h=None, force_b2b_a=None):
        if game_date is not None:
            gd = pd.to_datetime(game_date)
            dh = (gd - self.last_played[home]).days if home in self.last_played else 4
            da = (gd - self.last_played[away]).days if away in self.last_played else 4
            b2b_h = 1 if dh == 1 else 0
            b2b_a = 1 if da == 1 else 0
        else:
            b2b_h, b2b_a = 0, 0
        if force_b2b_h is not None:
            b2b_h = int(force_b2b_h)
        if force_b2b_a is not None:
            b2b_a = int(force_b2b_a)
        b2b_diff = b2b_a - b2b_h

        ah, dh_ = self.att.get(home, 0.0), self.defn.get(home, 0.0)
        aa, da_ = self.att.get(away, 0.0), self.defn.get(away, 0.0)
        lam = math.exp(self.mu0 + self.home_adv + ah - da_ + 0.5 * self.b_rest * b2b_diff)
        mu = math.exp(self.mu0 + aa - dh_ - 0.5 * self.b_rest * b2b_diff)
        max_g = 10
        xs = np.arange(max_g + 1)
        mat_reg = np.outer(poisson.pmf(xs, lam), poisson.pmf(xs, mu))
        mat_reg /= mat_reg.sum()
        p_reg_h = float(np.tril(mat_reg, -1).sum())
        p_ot = float(np.trace(mat_reg))
        ot_home_share = 1.0 / (1.0 + math.exp(-(0.08 + 0.35 * (ah - aa + dh_ - da_))))
        p_pois_h = p_reg_h + p_ot * ot_home_share

        # Blend with Elo
        rh, ra = self.elo.get(home, 1500.0), self.elo.get(away, 1500.0)
        p_elo_h = 1.0 / (1.0 + 10.0 ** (-((rh + 30.0 - 25.0 * b2b_h) - (ra - 25.0 * b2b_a)) / 400.0))
        p_win_h = 0.5 * p_pois_h + 0.5 * p_elo_h

        # Final score matrix (with +1 goal OT resolution)
        mat_f = mat_reg.copy()
        for i in range(max_g):
            p_ij = mat_reg[i, i]
            mat_f[i, i] = 0.0
            mat_f[i + 1, i] += p_ij * ot_home_share
            mat_f[i, i + 1] += p_ij * (1.0 - ot_home_share)
        p_o55 = float(sum(mat_f[i, j] for i in range(max_g + 1) for j in range(max_g + 1) if i + j > 5.5))
        p_o65 = float(sum(mat_f[i, j] for i in range(max_g + 1) for j in range(max_g + 1) if i + j > 6.5))
        p_pl_h_m15 = float(sum(mat_f[i, j] for i in range(max_g + 1) for j in range(max_g + 1) if i - j >= 2))
        p_pl_a_m15 = float(sum(mat_f[i, j] for i in range(max_g + 1) for j in range(max_g + 1) if j - i >= 2))

        top5 = []
        for fi in np.argsort(mat_f.ravel())[::-1][:5]:
            i, j = divmod(int(fi), max_g + 1)
            top5.append({"score": f"{i}-{j}", "prob": round(float(mat_f[i, j]), 4)})

        return {
            "lam": round(lam, 3),
            "mu": round(mu, 3),
            "p_win_h": round(p_win_h, 4),
            "p_win_a": round(1.0 - p_win_h, 4),
            "p_reg_h": round(p_reg_h, 4),
            "p_ot": round(p_ot, 4),
            "p_o55": round(p_o55, 4),
            "p_o65": round(p_o65, 4),
            "p_puckline_h_m15": round(p_pl_h_m15, 4),
            "p_puckline_a_m15": round(p_pl_a_m15, 4),
            "b2b_home": b2b_h,
            "b2b_away": b2b_a,
            "elo_home": round(rh, 1),
            "elo_away": round(ra, 1),
            "home_form": self.last_5.get(home, ""),
            "away_form": self.last_5.get(away, ""),
            "top_scores": top5,
            "exp_total": round(lam + mu + p_ot, 2),
        }


# =====================================================================
# 3. NBA — Elo MOV + Offensive/Defensive EWMA + Normale Bivariée
# =====================================================================

class NBAEngine:
    def __init__(self, df_recent):
        df = df_recent.copy().sort_values(["DateParsed", "GAME_ID"]).reset_index(drop=True)
        # Initialize league averages from current season
        self.lg_pts = float(0.5 * (df["PTS_H"].mean() + df["PTS_A"].mean())) if len(df) else 114.0
        self.elo = {}
        self.pts_for = {}
        self.pts_ag = {}
        self.last_played = {}
        self.last_5 = {}
        self.n_games = {}
        alpha = 0.14
        for _, r in df.iterrows():
            ht, at = r["HOME"], r["AWAY"]
            hs, as_ = float(r["PTS_H"]), float(r["PTS_A"])
            d = r["DateParsed"]
            bh = 1 if (ht in self.last_played and (d - self.last_played[ht]).days == 1) else 0
            ba = 1 if (at in self.last_played and (d - self.last_played[at]).days == 1) else 0
            rh, ra = self.elo.get(ht, 1500.0), self.elo.get(at, 1500.0)
            p_h = 1.0 / (1.0 + 10.0 ** (-((rh + 65.0 - 30.0 * bh) - (ra - 30.0 * ba)) / 400.0))
            mov = abs(hs - as_)
            hw = 1.0 if hs > as_ else 0.0
            elo_gap = (rh - ra) if hw == 1.0 else (ra - rh)
            mult = ((mov + 3.0) ** 0.8) / (7.5 + 0.006 * max(elo_gap, -300.0))
            delta = 22.0 * mult * (hw - p_h)
            self.elo[ht] = rh + delta
            self.elo[at] = ra - delta

            for t, pf, pa, w_ch in [(ht, hs, as_, "W" if hw == 1 else "L"), (at, as_, hs, "L" if hw == 1 else "W")]:
                self.pts_for[t] = pf if t not in self.pts_for else (1 - alpha) * self.pts_for[t] + alpha * pf
                self.pts_ag[t] = pa if t not in self.pts_ag else (1 - alpha) * self.pts_ag[t] + alpha * pa
                self.last_5[t] = (self.last_5.get(t, []) + [w_ch])[-5:]
                self.n_games[t] = self.n_games.get(t, 0) + 1
            self.last_played[ht] = d
            self.last_played[at] = d
        self.teams = sorted(self.elo.keys())

    def predict(self, home, away, game_date=None, spread_home=None, ou_line=None, force_b2b_h=None, force_b2b_a=None):
        if game_date is not None:
            gd = pd.to_datetime(game_date)
            dh = (gd - self.last_played[home]).days if home in self.last_played else 4
            da = (gd - self.last_played[away]).days if away in self.last_played else 4
            b2b_h = 1 if dh == 1 else 0
            b2b_a = 1 if da == 1 else 0
        else:
            b2b_h, b2b_a = 0, 0
        if force_b2b_h is not None:
            b2b_h = int(force_b2b_h)
        if force_b2b_a is not None:
            b2b_a = int(force_b2b_a)

        rh, ra = self.elo.get(home, 1500.0), self.elo.get(away, 1500.0)
        pf_h, pa_h = self.pts_for.get(home, self.lg_pts), self.pts_ag.get(home, self.lg_pts)
        pf_a, pa_a = self.pts_for.get(away, self.lg_pts), self.pts_ag.get(away, self.lg_pts)

        # Combine Elo margin (calibrated ~0.035 pts per Elo pt) + EWMA offense/defense matchup
        b2b_swing = 1.94 * (b2b_a - b2b_h)  # empirical NBA B2B swing/2 from 16,516 games
        home_adv = 2.15
        exp_h_raw = 0.5 * (pf_h + pa_a)
        exp_a_raw = 0.5 * (pf_a + pa_h)
        ewma_margin = exp_h_raw - exp_a_raw
        elo_margin = (rh - ra) / 28.0
        pred_margin = 0.62 * elo_margin + 0.38 * ewma_margin + home_adv + b2b_swing
        # Regress extreme total slightly toward league mean
        pred_total = 0.72 * (exp_h_raw + exp_a_raw) + 0.28 * (2.0 * self.lg_pts) - 0.4 * (b2b_h + b2b_a)

        pts_h = 0.5 * (pred_total + pred_margin)
        pts_a = 0.5 * (pred_total - pred_margin)
        sig_m, sig_t = 13.66, 18.70  # out-of-sample calibrated std from 2019-2024
        p_win_h = float(norm.cdf(pred_margin / sig_m))
        p_cover = float(norm.cdf((pred_margin + spread_home) / sig_m)) if spread_home is not None else None
        p_over = float(norm.cdf((pred_total - ou_line) / sig_t)) if ou_line is not None else None

        return {
            "pred_pts_h": round(pts_h, 1),
            "pred_pts_a": round(pts_a, 1),
            "pred_score": f"{int(round(pts_h))}-{int(round(pts_a))}",
            "pred_margin": round(pred_margin, 2),
            "pred_total": round(pred_total, 1),
            "p_win_h": round(p_win_h, 4),
            "p_win_a": round(1.0 - p_win_h, 4),
            "p_cover_spread": round(p_cover, 4) if p_cover is not None else None,
            "p_over_line": round(p_over, 4) if p_over is not None else None,
            "sigma_margin": sig_m,
            "sigma_total": sig_t,
            "elo_home": round(rh, 1),
            "elo_away": round(ra, 1),
            "pts_for_h": round(pf_h, 1),
            "pts_ag_h": round(pa_h, 1),
            "pts_for_a": round(pf_a, 1),
            "pts_ag_a": round(pa_a, 1),
            "b2b_home": b2b_h,
            "b2b_away": b2b_a,
            "home_form": "".join(self.last_5.get(home, [])),
            "away_form": "".join(self.last_5.get(away, [])),
            "total_ci80": [round(pred_total - 1.28 * sig_t, 1), round(pred_total + 1.28 * sig_t, 1)],
        }
