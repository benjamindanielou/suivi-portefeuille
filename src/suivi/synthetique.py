"""Rendements quotidiens FICTIFS pour la démonstration (aucune donnée de marché réelle).

Modèle à un facteur : rendement_i = β_i × marché + bruit propre à la ligne.
Les chocs suivent une loi de Student (queues épaisses), comme les vrais marchés.
Le tirage est fixé par `graine` : même graine, mêmes chiffres.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .statistiques import JOURS_PAR_AN


def rendements_fictifs(vols: pd.Series, betas: pd.Series, jours: int = 252, graine: int = 42,
                       vol_marche: float = 0.15, degres_liberte: int = 5) -> pd.DataFrame:
    """Rendements quotidiens simulés dont la volatilité annuelle approche `vols` pour chaque ligne."""
    rng = np.random.default_rng(graine)
    facteur_echelle = np.sqrt((degres_liberte - 2) / degres_liberte)      # variance du Student ramenée à 1
    marche = rng.standard_t(degres_liberte, jours) * facteur_echelle * vol_marche / np.sqrt(JOURS_PAR_AN)
    colonnes = {}
    for nom in vols.index:
        part_marche = betas[nom] * vol_marche
        vol_propre = np.sqrt(max(vols[nom] ** 2 - part_marche ** 2, (0.2 * vols[nom]) ** 2))
        bruit = rng.standard_t(degres_liberte, jours) * facteur_echelle * vol_propre / np.sqrt(JOURS_PAR_AN)
        colonnes[nom] = betas[nom] * marche + bruit
    dates = pd.bdate_range(end="2026-01-30", periods=jours)
    return pd.DataFrame(colonnes, index=dates)
