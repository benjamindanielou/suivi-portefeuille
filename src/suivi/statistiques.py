"""Mesures de risque d'un portefeuille : fonctions pures, sans lecture de fichier ni accès réseau.

Chaque fonction correspond à une étape de calcul expliquée dans le README.
Conventions : 252 jours de bourse par an, rendements quotidiens simples,
loi normale de moyenne nulle pour la VaR « paramétrique ».
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

JOURS_PAR_AN = 252
_NORMALE = NormalDist()


# --------------------------------------------------------------------------- une ligne
def volatilite_annuelle(rendements: pd.Series) -> float:
    """Écart-type (n-1) des rendements quotidiens × √252."""
    return float(rendements.std(ddof=1) * np.sqrt(JOURS_PAR_AN))


def sharpe(rendements: pd.Series, taux_sans_risque: float = 0.025) -> float:
    """(rendement annualisé − taux sans risque) / volatilité annuelle."""
    rendement_annuel = float(rendements.mean() * JOURS_PAR_AN)
    return (rendement_annuel - taux_sans_risque) / volatilite_annuelle(rendements)


# --------------------------------------------------------------------------- portefeuille
def poids(valeurs: pd.Series) -> pd.Series:
    """Poids de chaque ligne (somme = 1)."""
    return valeurs / valeurs.sum()


def correlation_moyenne_ponderee(correlations: pd.DataFrame, w: pd.Series) -> float:
    """ρ unique : moyenne des corrélations deux à deux, pondérée par w_i × w_j."""
    c = correlations.loc[w.index, w.index].values
    iu = np.triu_indices(len(c), 1)
    ww = np.outer(w.values, w.values)[iu]
    return float((c[iu] * ww).sum() / ww.sum())


def volatilite_portefeuille_rho_unique(w: pd.Series, vols: pd.Series, rho: float) -> float:
    """σ_p = √[(1−ρ)·Σ(w·σ)² + ρ·(Σ w·σ)²] : toutes les paires partagent la même corrélation ρ."""
    wv = (w * vols.loc[w.index]).values
    return float(np.sqrt((1 - rho) * (wv ** 2).sum() + rho * wv.sum() ** 2))


def volatilite_portefeuille_matrice(w: pd.Series, rendements: pd.DataFrame) -> float:
    """σ_p = √(wᵀ Σ w) avec la matrice de covariance complète (annualisée)."""
    cov = rendements[w.index].cov().values * JOURS_PAR_AN
    return float(np.sqrt(w.values @ cov @ w.values))


def ratio_diversification(w: pd.Series, vols: pd.Series, sigma_portefeuille: float) -> float:
    """Moyenne pondérée des volatilités / volatilité du portefeuille. 1 = aucun gain, plus c'est haut, mieux c'est."""
    return float((w * vols.loc[w.index]).sum() / sigma_portefeuille)


def paris_effectifs(rendements: pd.DataFrame) -> float:
    """Nombre effectif de paris indépendants (exponentielle de l'entropie des valeurs propres de la corrélation).

    N lignes parfaitement indépendantes → N ; N lignes identiques → 1.
    """
    valeurs_propres = np.linalg.eigvalsh(rendements.corr().values)
    p = np.clip(valeurs_propres, 1e-12, None)
    p = p / p.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


# --------------------------------------------------------------------------- VaR et Expected Shortfall
def z(confiance: float) -> float:
    """Quantile de la loi normale centrée réduite (1,6449 pour 95 %, 2,3263 pour 99 %)."""
    return _NORMALE.inv_cdf(confiance)


def var_parametrique(valeur: float, sigma_annuel: float, confiance: float = 0.95, jours: int = 1) -> float:
    """VaR normale en €, positive : z × V × σ_annuel/√252 × √jours."""
    sigma_jour = sigma_annuel / np.sqrt(JOURS_PAR_AN)
    return float(z(confiance) * valeur * sigma_jour * np.sqrt(jours))


def expected_shortfall_parametrique(valeur: float, sigma_annuel: float, confiance: float = 0.95) -> float:
    """Perte moyenne les jours où la VaR est dépassée : σ_€ × φ(z) / (1 − confiance)."""
    sigma_jour_euro = valeur * sigma_annuel / np.sqrt(JOURS_PAR_AN)
    return float(sigma_jour_euro * _NORMALE.pdf(z(confiance)) / (1 - confiance))


def var_historique(pnl: pd.Series, confiance: float = 0.95) -> float:
    """VaR lue directement dans les vrais gains/pertes (quantile), positive."""
    return float(-np.quantile(pnl, 1 - confiance))


def expected_shortfall_historique(pnl: pd.Series, confiance: float = 0.95) -> float:
    """Moyenne des pires (1 − confiance) des jours réels, positive."""
    seuil = np.quantile(pnl, 1 - confiance)
    return float(-pnl[pnl <= seuil].mean())


def pnl_quotidien(rendements: pd.DataFrame, w: pd.Series, valeur: float) -> pd.Series:
    """Gain/perte en € de chaque jour passé avec les poids actuels."""
    return (rendements[w.index] * w).sum(axis=1) * valeur


def backtest(pnl: pd.Series, var_euro: float, confiance: float = 0.95) -> dict:
    """Compte les jours où la perte dépasse la VaR, et compare au nombre attendu."""
    return {"depassements": int((pnl < -var_euro).sum()),
            "attendus": float((1 - confiance) * len(pnl)),
            "jours": int(len(pnl))}
