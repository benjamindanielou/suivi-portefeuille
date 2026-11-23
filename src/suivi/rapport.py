"""Rapport de risque en ligne de commande.

    python -m suivi.rapport                         # portefeuille fictif de démonstration, rendements simulés
    python -m suivi.rapport --csv mon_fichier.csv   # tes propres lignes (colonnes : ligne, valeur_eur, volatilite_cible, beta_marche)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import statistiques as st
from .synthetique import rendements_fictifs

DEMO = Path(__file__).resolve().parents[2] / "data" / "portefeuille_demo.csv"


def analyser(csv: Path, graine: int = 42) -> dict:
    df = pd.read_csv(csv).set_index("ligne")
    r = rendements_fictifs(df["volatilite_cible"], df["beta_marche"], graine=graine)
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
    }


def afficher(a: dict) -> None:
    print(f"Portefeuille : {a['valeur']:,.0f} € sur {len(a['vols'])} lignes ({a['jours']} jours de rendements)".replace(",", " "))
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
    print("\nAttention : rendements SIMULÉS (démonstration). Ce n'est ni un conseil en investissement ni une prévision.")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=DEMO, help="fichier des lignes du portefeuille")
    p.add_argument("--graine", type=int, default=42, help="graine du tirage aléatoire")
    args = p.parse_args()
    afficher(analyser(args.csv, args.graine))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
