"""Rapport de risque en ligne de commande.

    python -m suivi.rapport                         # portefeuille fictif de démonstration, rendements simulés
    python -m suivi.rapport --csv mon_fichier.csv   # tes lignes, rendements simulés (colonnes : ligne, valeur_eur, volatilite_cible, beta_marche)
    python -m suivi.rapport --csv mon_fichier.csv --prix mes_prix.csv
                                                    # tes lignes avec leurs VRAIS prix historiques (colonnes : ligne, valeur_eur)
    python -m suivi.rapport --excel perso/portefeuille.xlsx
                                                    # un seul classeur Excel : feuille « lignes » + feuille « prix »
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import statistiques as st
from .historique import lire_lignes, lire_prix, rendements_depuis_prix, verifier_correspondance
from .synthetique import rendements_fictifs

DEMO = Path(__file__).resolve().parents[2] / "data" / "portefeuille_demo.csv"


def analyser(csv: Path, graine: int = 42, prix: Path | None = None) -> dict:
    df = lire_lignes(csv)
    if prix is None:
        r = rendements_fictifs(df["volatilite_cible"], df["beta_marche"], graine=graine)
    else:
        tableau = lire_prix(prix)
        verifier_correspondance(df.index, tableau)
        r = rendements_depuis_prix(tableau[list(df.index)])
    valeurs = df["valeur_eur"]
    w = st.poids(valeurs)
    V = float(valeurs.sum())

    vols = r.apply(st.volatilite_annuelle)
    rho = st.correlation_moyenne_ponderee(r.corr(), w)
    sigma = st.volatilite_portefeuille_rho_unique(w, vols, rho)
    sigma_matrice = st.volatilite_portefeuille_matrice(w, r)
    pnl = st.pnl_quotidien(r, w, V)
    var95 = st.var_parametrique(V, sigma, 0.95)
    var99 = st.var_parametrique(V, sigma, 0.99)
    return {
        "valeur": V, "vols": vols, "poids": w, "rho": rho, "sigma": sigma, "sigma_matrice": sigma_matrice,
        "ratio_div": st.ratio_diversification(w, vols, sigma_matrice),
        "paris": st.paris_effectifs(r),
        "sharpe": st.sharpe((r * w).sum(axis=1)),
        "var95": var95, "var99": var99,
        "var10j95": st.var_parametrique(V, sigma, 0.95, jours=10),
        "es95": st.expected_shortfall_parametrique(V, sigma, 0.95),
        "var95_hist": st.var_historique(pnl, 0.95), "es95_hist": st.expected_shortfall_historique(pnl, 0.95),
        "pire_jour": float(pnl.min()),
        "backtest95": st.backtest(pnl, var95, 0.95), "backtest99": st.backtest(pnl, var99, 0.99),
        "jours": len(r),
        "debut": r.index.min(), "fin": r.index.max(), "simule": prix is None,
    }


def afficher(a: dict) -> None:
    print(f"Portefeuille : {a['valeur']:,.0f} € sur {len(a['vols'])} lignes ({a['jours']} jours de rendements)".replace(",", " "))
    source = "SIMULÉS" if a["simule"] else "historiques"
    print(f"Rendements {source} du {a['debut']:%d/%m/%Y} au {a['fin']:%d/%m/%Y}")
    print("\nVolatilité annuelle par ligne :")
    for nom, v in a["vols"].items():
        print(f"  {nom:<22} poids {a['poids'][nom]:6.1%}   volatilité {v:6.1%}")
    print(f"\nCorrélation moyenne pondérée ρ : {a['rho']:.2f}")
    print(f"Volatilité du portefeuille : {a['sigma']:.1%} (formule ρ unique) | {a['sigma_matrice']:.1%} (matrice complète)")
    print(f"Ratio de diversification : {a['ratio_div']:.2f} | paris effectifs : {a['paris']:.1f} sur {len(a['vols'])} lignes")
    print(f"Sharpe du portefeuille : {a['sharpe']:.2f}")
    print("\nVaR / Expected Shortfall (normale, moyenne nulle) :")
    print(f"  VaR 1 jour 95 % : {a['var95']:,.0f} €    VaR 1 jour 99 % : {a['var99']:,.0f} €".replace(",", " "))
    print(f"  VaR 10 jours 95 % : {a['var10j95']:,.0f} €    ES 1 jour 95 % : {a['es95']:,.0f} €".replace(",", " "))
    print("\nContrôle par l'historique :")
    print(f"  VaR 1 j 95 % historique : {a['var95_hist']:,.0f} €    pire jour : {a['pire_jour']:,.0f} €".replace(",", " "))
    for nom, b in (("95 %", a["backtest95"]), ("99 %", a["backtest99"])):
        print(f"  jours au-delà de la VaR {nom} : {b['depassements']} observés / {b['attendus']:.0f} attendus sur {b['jours']} jours")
    if a["simule"]:
        print("\nAttention : rendements SIMULÉS (démonstration). Ce n'est ni un conseil en investissement ni une prévision.")
    else:
        print("\nMesures calculées sur le passé, avec la composition actuelle. Le passé ne garantit pas l'avenir ;"
              " ce n'est ni un conseil en investissement ni une prévision.")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=DEMO, help="fichier des lignes du portefeuille")
    p.add_argument("--prix", type=Path, help="fichier des prix historiques (une colonne par ligne), CSV ou .xlsx")
    p.add_argument("--excel", type=Path, help="classeur .xlsx unique avec une feuille « lignes » et une feuille « prix »")
    p.add_argument("--graine", type=int, default=42, help="graine du tirage aléatoire (rendements simulés)")
    args = p.parse_args()
    csv, prix = (args.excel, args.excel) if args.excel else (args.csv, args.prix)
    try:
        afficher(analyser(csv, args.graine, prix))
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
