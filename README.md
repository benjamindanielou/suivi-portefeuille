# suivi-portefeuille

Petite bibliothèque Python (et rapport en ligne de commande) pour **mesurer le risque d'un portefeuille** :
volatilité, ratio de Sharpe, diversification, VaR et Expected Shortfall, avec un contrôle par l'historique.

Projet d'apprentissage : chaque formule est écrite en clair dans [`src/suivi/statistiques.py`](src/suivi/statistiques.py)
et vérifiée par des tests ([`tests/`](tests/)).

> **Les données de ce dépôt sont fictives** : le portefeuille de démonstration est inventé et les rendements sont
> *simulés*. Rien ici n'est un conseil en investissement ni une prévision.

## Installation

```powershell
git clone https://github.com/<ton-compte>/suivi-portefeuille.git
cd suivi-portefeuille
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

```powershell
$env:PYTHONPATH = "src"
python -m suivi.rapport                          # portefeuille de démonstration
python -m suivi.rapport --csv mon_fichier.csv    # tes propres lignes
python -m pytest                                 # les tests
```

Format du CSV : `ligne, valeur_eur, volatilite_cible, beta_marche` (voir [`data/portefeuille_demo.csv`](data/portefeuille_demo.csv)).

## Résultat sur le portefeuille fictif (100 000 €, 9 lignes, graine 42)

```
Corrélation moyenne pondérée ρ : 0.44
Volatilité du portefeuille : 14.8% (formule ρ unique) | 14.8% (matrice complète)
Ratio de diversification : 1.37 | paris effectifs : 6.0 sur 9 lignes

VaR 1 jour 95 % : 1 531 €    VaR 1 jour 99 % : 2 165 €
VaR 10 jours 95 % : 4 841 €    ES 1 jour 95 % : 1 920 €

VaR 1 j 95 % historique : 1 575 €    pire jour : -3 086 €
jours au-delà de la VaR 95 % : 14 observés / 13 attendus sur 252 jours
jours au-delà de la VaR 99 % : 6 observés / 3 attendus sur 252 jours
```

Lecture : la formule (loi normale) donne une VaR proche de l'historique à 95 %, mais **sous-estime les jours extrêmes**
(6 jours au-delà de la VaR 99 % au lieu de 3). Les rendements simulés ont des queues épaisses (loi de Student),
comme les vrais marchés : c'est la limite connue de la VaR normale.

## Les formules, étape par étape

| Étape | Formule | Fonction |
|---|---|---|
| Volatilité d'une ligne | écart-type (n−1) des rendements quotidiens × √252 | `volatilite_annuelle` |
| Sharpe | (rendement annualisé − taux sans risque) / volatilité | `sharpe` |
| Poids | valeur de la ligne / valeur totale | `poids` |
| Corrélation moyenne ρ | moyenne des corrélations deux à deux pondérée par wᵢ·wⱼ | `correlation_moyenne_ponderee` |
| Volatilité du portefeuille | σₚ = √[(1−ρ)·Σ(w·σ)² + ρ·(Σ w·σ)²] | `volatilite_portefeuille_rho_unique` |
| Idem, version exacte | σₚ = √(wᵀ Σ w) (matrice de covariance) | `volatilite_portefeuille_matrice` |
| Ratio de diversification | Σ w·σ / σₚ (1 = aucun gain) | `ratio_diversification` |
| Paris effectifs | exp(entropie des valeurs propres de la corrélation) | `paris_effectifs` |
| VaR 1 jour | z × V × σₚ / √252 (z = 1,645 à 95 %, 2,326 à 99 %) | `var_parametrique` |
| VaR 10 jours | VaR 1 jour × √10 | `var_parametrique(jours=10)` |
| Expected Shortfall | σ₁ⱼ(€) × φ(z) / (1 − confiance) | `expected_shortfall_parametrique` |
| VaR historique | quantile des vrais gains/pertes quotidiens | `var_historique` |
| Backtest | nombre de jours où la perte dépasse la VaR, comparé au nombre attendu | `backtest` |

### Comment lire le résultat

- **VaR 1 jour à 95 %** : « un jour sur vingt, la perte devrait dépasser ce montant ». Ce n'est pas la perte maximale.
- **Expected Shortfall** : la perte *moyenne* les jours où la VaR est dépassée. Toujours plus grande que la VaR.
- **Backtest** : si la loi normale était exacte, on observerait ≈ 5 % de jours au-delà de la VaR 95 % et ≈ 1 % au-delà de la VaR 99 %.

## Hypothèses et limites

- Loi normale de moyenne nulle, 252 jours de bourse par an, mise à l'échelle en √temps.
- Une seule corrélation ρ pour toutes les paires (la version « matrice complète » sert de contrôle).
- Les poids actuels sont appliqués au passé : on mesure le risque de la composition *actuelle*, pas la performance passée.
- Un an sans krach ne prouve pas que le portefeuille résisterait à un krach : en crise, les corrélations montent.
- Les rendements de la démo sont simulés ; le Sharpe affiché n'a donc aucune signification économique.

## Structure

```
src/suivi/statistiques.py   formules (fonctions pures)
src/suivi/synthetique.py    rendements fictifs reproductibles
src/suivi/rapport.py        rapport en ligne de commande
data/portefeuille_demo.csv  portefeuille inventé
tests/                      tests pytest
```

## Licence

MIT, voir [`LICENSE`](LICENSE).
