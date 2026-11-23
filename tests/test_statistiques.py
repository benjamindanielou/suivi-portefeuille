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


# --------------------------------------------------------------------------- prix historiques
from pathlib import Path  # noqa: E402

from suivi.historique import lire_lignes, lire_prix, rendements_depuis_prix, verifier_correspondance  # noqa: E402
from suivi.rapport import analyser  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"


def _prix(n=40):
    dates = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame({"a": 100 * 1.01 ** np.arange(n), "b": np.full(n, 50.0)}, index=dates)


def test_rendements_depuis_prix_valeurs_exactes():
    r = rendements_depuis_prix(_prix())
    assert len(r) == 39
    assert np.allclose(r["a"], 0.01) and np.allclose(r["b"], 0.0)


def test_jour_ferie_reprend_le_dernier_prix():
    p = _prix(); p.iloc[5, 1] = np.nan
    r = rendements_depuis_prix(p)
    assert len(r) == 39 and r["b"].iloc[4] == 0.0


def test_prix_invalides_ou_trop_courts():
    p = _prix(); p.iloc[3, 0] = -1
    with pytest.raises(ValueError):
        rendements_depuis_prix(p)
    with pytest.raises(ValueError, match="au moins"):
        rendements_depuis_prix(_prix(10))


def test_lire_prix_format_excel_francais(tmp_path):
    f = tmp_path / "prix.csv"
    f.write_text("Date;a;b\n03/01/2025;101,5;50\n02/01/2025;100;49,5\n", encoding="utf-8-sig")
    p = lire_prix(f)
    assert list(p.index) == list(pd.to_datetime(["2025-01-02", "2025-01-03"]))
    assert p.loc["2025-01-03", "a"] == 101.5 and p.loc["2025-01-02", "b"] == 49.5


def test_ligne_sans_prix_est_signalee():
    with pytest.raises(ValueError, match="Pas de prix pour : c"):
        verifier_correspondance(pd.Index(["a", "c"]), _prix())


def _classeur(chemin, nom_feuille_prix="Prix", avec_colonne_vide=False):
    prix = pd.read_csv(DATA / "prix_demo.csv")
    lignes = pd.read_csv(DATA / "portefeuille_demo.csv")[["ligne", "valeur_eur"]]
    if avec_colonne_vide:
        prix[""] = np.nan                       # Excel laisse parfois une colonne vide à droite
    with pd.ExcelWriter(chemin) as w:
        lignes.to_excel(w, sheet_name="Lignes", index=False)
        prix.to_excel(w, sheet_name=nom_feuille_prix, index=False)


def test_classeur_excel_donne_le_meme_resultat_que_les_csv(tmp_path):
    x = tmp_path / "portefeuille.xlsx"
    _classeur(x, avec_colonne_vide=True)
    depuis_excel = analyser(x, prix=x)
    depuis_csv = analyser(DATA / "portefeuille_demo.csv", prix=DATA / "prix_demo.csv")
    assert depuis_excel["jours"] == depuis_csv["jours"] == 252
    assert depuis_excel["sigma"] == pytest.approx(depuis_csv["sigma"])
    assert depuis_excel["var95"] == pytest.approx(depuis_csv["var95"])


def test_excel_utilise_la_premiere_feuille_si_pas_de_feuille_prix(tmp_path):
    x = tmp_path / "p.xlsx"
    prix = pd.read_csv(DATA / "prix_demo.csv")
    with pd.ExcelWriter(x) as w:
        prix.to_excel(w, sheet_name="Cours", index=False)
    assert lire_prix(x).shape == (253, 9)


def test_lignes_sans_colonne_valeur_eur(tmp_path):
    f = tmp_path / "l.csv"
    f.write_text("ligne,montant\na,100\n", encoding="utf-8")
    with pytest.raises(ValueError, match="valeur_eur"):
        lire_lignes(f)


def test_rapport_avec_prix_de_demo():
    a = analyser(DATA / "portefeuille_demo.csv", prix=DATA / "prix_demo.csv")
    assert not a["simule"] and a["jours"] == 252
    assert a["es95"] > a["var95"] > 0
