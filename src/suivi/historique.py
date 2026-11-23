"""Lecture de VRAIS prix historiques et calcul des rendements quotidiens.

Format attendu (CSV) : une colonne `date`, puis une colonne par ligne du portefeuille,
une ligne par jour de bourse. Les noms de colonnes doivent être ceux de la colonne `ligne`
du fichier du portefeuille.

    date,ETF Actions Monde,Action Tech A
    2025-01-02,98.10,152.40
    2025-01-03,98.55,149.90

Un export Excel « à la française » (séparateur `;`, virgule décimale, dates 02/01/2025) est aussi accepté.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

MINIMUM_JOURS = 30


def lire_prix(chemin: Path) -> pd.DataFrame:
    """Lit le fichier de prix et renvoie un tableau date × ligne, trié par date."""
    with open(chemin, encoding="utf-8-sig") as f:
        entete = f.readline()
    francais = entete.count(";") > entete.count(",")
    prix = pd.read_csv(chemin, sep=";" if francais else ",", decimal="," if francais else ".",
                       encoding="utf-8-sig")
    colonne_date = next((c for c in prix.columns if c.strip().lower() == "date"), None)
    if colonne_date is None:
        raise ValueError(f"{chemin} : il manque une colonne 'date'.")
    prix[colonne_date] = pd.to_datetime(prix[colonne_date], dayfirst=francais)
    prix = prix.set_index(colonne_date).sort_index()
    prix.index.name = "date"
    prix.columns = [c.strip() for c in prix.columns]
    return prix.apply(pd.to_numeric, errors="raise")


def rendements_depuis_prix(prix: pd.DataFrame) -> pd.DataFrame:
    """Rendements quotidiens simples : prix du jour / prix de la veille − 1.

    Un jour férié sur une seule place (prix manquant) reprend le dernier prix connu,
    ce qui donne un rendement de 0 ce jour-là au lieu de supprimer la journée pour tout le monde.
    """
    if (prix <= 0).any().any():
        raise ValueError("Les prix doivent être strictement positifs.")
    complets = prix.ffill().dropna()          # avant la première cotation d'une ligne : jour ignoré
    rendements = complets.pct_change().iloc[1:]
    if len(rendements) < MINIMUM_JOURS:
        raise ValueError(f"Seulement {len(rendements)} jours de rendements communs à toutes les lignes ; "
                         f"il en faut au moins {MINIMUM_JOURS} (idéalement 252, soit un an).")
    return rendements


def verifier_correspondance(lignes: pd.Index, prix: pd.DataFrame) -> None:
    """Chaque ligne du portefeuille doit avoir sa colonne de prix (même orthographe)."""
    manquantes = [l for l in lignes if l not in prix.columns]
    if manquantes:
        raise ValueError("Pas de prix pour : " + ", ".join(manquantes)
                         + ". Colonnes trouvées : " + ", ".join(prix.columns))
