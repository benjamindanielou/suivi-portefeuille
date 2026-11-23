import numpy as np
import pandas as pd
import pytest

from suivi import statistiques as st
from suivi.synthetique import rendements_fictifs


def test_z_valeurs_classiques():
    assert st.z(0.95) == pytest.approx(1.6449, abs=1e-4)
    assert st.z(0.99) == pytest.approx(2.3263, abs=1e-4)


def test_volatilite_annuelle_serie_connue():
    r = pd.Series([0.01, -0.01] * 126)
    assert st.volatilite_annuelle(r) == pytest.approx(r.std(ddof=1) * np.sqrt(252))


def test_var_parametrique_formule():
    # σ annuel = 1 % × √252 → σ journalier = 1 % ; V = 100 000 € → VaR 95 % = 1,6449 × 1 000 €
    sigma_annuel = 0.01 * np.sqrt(252)
    assert st.var_parametrique(100_000, sigma_annuel, 0.95) == pytest.approx(1.6449 * 1_000, rel=1e-3)


def test_var_10_jours_est_racine_de_10_fois_plus_grande():
    un = st.var_parametrique(50_000, 0.2, 0.95, jours=1)
    dix = st.var_parametrique(50_000, 0.2, 0.95, jours=10)
    assert dix == pytest.approx(un * np.sqrt(10))


def test_expected_shortfall_superieur_a_la_var():
    for conf in (0.9, 0.95, 0.99):
        assert st.expected_shortfall_parametrique(10_000, 0.2, conf) > st.var_parametrique(10_000, 0.2, conf)


def test_formule_rho_unique_cas_limites():
    w = pd.Series({"a": 0.5, "b": 0.5})
    vols = pd.Series({"a": 0.10, "b": 0.30})
    # ρ = 1 : pas de diversification, σ = moyenne pondérée des volatilités
    assert st.volatilite_portefeuille_rho_unique(w, vols, 1.0) == pytest.approx(0.20)
    # ρ = 0 : σ = √Σ(wσ)²
    assert st.volatilite_portefeuille_rho_unique(w, vols, 0.0) == pytest.approx(np.sqrt(0.05**2 + 0.15**2))


def test_ratio_de_diversification_vaut_1_si_correlation_parfaite():
    w = pd.Series({"a": 0.5, "b": 0.5})
    vols = pd.Series({"a": 0.10, "b": 0.30})
    sigma = st.volatilite_portefeuille_rho_unique(w, vols, 1.0)
    assert st.ratio_diversification(w, vols, sigma) == pytest.approx(1.0)


def test_paris_effectifs_lignes_identiques_et_independantes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    identiques = pd.DataFrame({"a": x, "b": x, "c": x}) + rng.normal(scale=1e-9, size=(2000, 3))
    assert st.paris_effectifs(identiques) == pytest.approx(1.0, abs=0.05)
    independantes = pd.DataFrame(rng.normal(size=(20000, 4)), columns=list("abcd"))
    assert st.paris_effectifs(independantes) == pytest.approx(4.0, abs=0.1)


def test_poids_somme_a_un():
    assert st.poids(pd.Series([1.0, 3.0])).sum() == pytest.approx(1.0)


def test_var_et_es_historiques():
    pnl = pd.Series(np.arange(-100, 100, dtype=float))     # 200 jours uniformes
    assert st.var_historique(pnl, 0.95) == pytest.approx(90, abs=1.5)
    assert st.expected_shortfall_historique(pnl, 0.95) > st.var_historique(pnl, 0.95)


def test_backtest_compte_les_depassements():
    pnl = pd.Series([-50.0, -5.0, 3.0, -20.0, 10.0])
    b = st.backtest(pnl, var_euro=10, confiance=0.8)
    assert b["depassements"] == 2 and b["jours"] == 5 and b["attendus"] == pytest.approx(1.0)


def test_rendements_fictifs_reproductibles_et_volatilite_proche():
    vols = pd.Series({"a": 0.10, "b": 0.30}); betas = pd.Series({"a": 1.0, "b": 1.0})
    r1 = rendements_fictifs(vols, betas, jours=5000, graine=1)
    r2 = rendements_fictifs(vols, betas, jours=5000, graine=1)
    pd.testing.assert_frame_equal(r1, r2)
    mesures = r1.apply(st.volatilite_annuelle)
    assert mesures["b"] == pytest.approx(0.30, rel=0.1)
