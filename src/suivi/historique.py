"""Lecture de VRAIS prix historiques et calcul des rendements quotidiens.

Format attendu (CSV) : une colonne `date`, puis une colonne par ligne du portefeuille,
une ligne par jour de bourse. Les noms de colonnes doivent être ceux de la colonne `ligne`
du fichier du portefeuille.

    date,ETF Actions Monde,Action Tech A
    2025-01-02,98.10,152.40
    2025-01-03,98.55,149.90

Un export Excel « à la française » (séparateur `;`, virgule décimale, dates 02/01/2025) est aussi accepté,
ainsi qu'un fichier Excel `.xlsx` directement (feuille « prix » si elle existe, sinon la première feuille).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

MINIMUM_JOURS = 30
EXTENSIONS_EXCEL = {".xlsx", ".xlsm"}


def est_excel(chemin: Path) -> bool:
    return Path(chemin).suffix.lower() in EXTENSIONS_EXCEL


def _lire_tableau(chemin: Path, feuille: str) -> tuple[pd.DataFrame, bool]:
    """Lit un CSV ou un classeur Excel. Renvoie (tableau, jour_en_premier)."""
    if est_excel(chemin):
        with pd.ExcelFile(chemin) as classeur:
            noms = {n.strip().lower(): n for n in classeur.sheet_names}
            nom = noms.get(feuille.lower(), classeur.sheet_names[0])
            return classeur.parse(nom), True          # texte ambigu lu comme jour/mois/année
    with open(chemin, encoding="utf-8-sig") as f:
        entete = f.readline()
    francais = entete.count(";") > entete.count(",")
    tableau = pd.read_csv(chemin, sep=";" if francais else ",", decimal="," if francais else ".",
                          encoding="utf-8-sig")
    return tableau, francais


def _dates(colonne: pd.Series, jour_en_premier: bool) -> pd.Series:
    """Dates ISO (2025-02-12) d'abord ; sinon 02/01/2025 lu jour/mois/année si `jour_en_premier`."""
    try:
        return pd.to_datetime(colonne, format="ISO8601")
    except (ValueError, TypeError):
        return pd.to_datetime(colonne, dayfirst=jour_en_premier)


def lire_lignes(chemin: Path) -> pd.DataFrame:
    """Lit la liste des lignes du portefeuille (colonnes `ligne`, `valeur_eur`, ...), indexée par `ligne`."""
    df, _ = _lire_tableau(chemin, "lignes")
    df.columns = [str(c).strip() for c in df.columns]
    manquantes = [c for c in ("ligne", "valeur_eur") if c not in df.columns]
    if manquantes:
        raise ValueError(f"{chemin} : colonne(s) manquante(s) : {', '.join(manquantes)}. "
                         f"Colonnes trouvées : {', '.join(df.columns)}")
    df = df.dropna(subset=["ligne"])
    df["ligne"] = df["ligne"].astype(str).str.strip()
    return df.set_index("ligne")


def lire_prix(chemin: Path) -> pd.DataFrame:
    """Lit le fichier de prix (CSV ou Excel) et renvoie un tableau date × ligne, trié par date."""
    prix, jour_en_premier = _lire_tableau(chemin, "prix")
    colonne_date = next((c for c in prix.columns if str(c).strip().lower() == "date"), None)
    if colonne_date is None:
        raise ValueError(f"{chemin} : il manque une colonne 'date'.")
    prix = prix.dropna(subset=[colonne_date])
    prix[colonne_date] = _dates(prix[colonne_date], jour_en_premier)
    prix = prix.set_index(colonne_date).sort_index()
    prix.index.name = "date"
    prix.columns = [str(c).strip() for c in prix.columns]
    prix = prix.loc[:, ~prix.columns.str.startswith("Unnamed")]       # colonnes vides d'Excel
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
