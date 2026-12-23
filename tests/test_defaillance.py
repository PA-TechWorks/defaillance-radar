import dataclasses
import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from defaillance import cible, cli, collecte, evaluation, fictif, jeu, postes, ratios
from defaillance.config import charger, dossiers

CONFIG = dataclasses.replace(charger(), bootstrap=20)

# Bilan calculé à la main
POSTES = {
    "total_actif": 1000.0, "actif_circulant": 600.0, "stocks": 100.0, "clients": 300.0,
    "autres_creances": 50.0, "tresorerie": 150.0, "capital": 100.0, "capitaux_propres": 400.0,
    "reserves_report": 200.0, "dettes": 500.0, "dettes_court_terme": 400.0, "fournisseurs": 150.0,
    "autres_dettes_exploitation": 100.0, "ca": 2000.0, "resultat_exploitation": 120.0,
    "dotations": 40.0, "autres_charges": 5.0, "reprises_autres_produits": 15.0,
    "charges_financieres": 10.0, "resultat_net": 100.0, "charges_personnel": 440.0,
    "impots_taxes": 20.0, "subventions": 10.0,
}  # fmt: skip


def test_ratios_et_altman_calcules_a_la_main():
    r = ratios.calculer(pd.DataFrame([POSTES])).iloc[0]
    assert r["ebe"] == 150  # 120 + 40 + 5 - 15
    assert r["bfr_jours"] == pytest.approx(200 / 2000 * 360)
    assert r["liquidite_generale"] == 1.5
    # 6,56 x 0,2 + 3,26 x 0,3 + 6,72 x 0,12 + 1,05 x 0,8
    assert r["altman"] == pytest.approx(3.9364)
    assert ratios.zone_altman(r["altman"]) == "saine"
    # VA = 150 + 440 + 20 - 10 = 600
    # 0,24 x 0,3 + 0,22 x 0,6 + 0,16 x 0,5 - 0,87 x 0,005 - 0,10 x 440/600
    assert r["conan_holder"] == pytest.approx(0.206317, abs=1e-6)


def test_psi():
    x = np.random.default_rng(0).normal(size=20000)
    assert evaluation.psi(x, x) == 0
    assert evaluation.psi(x, x + 1) > 0.25


def test_entreprise_sans_dette_garde_un_score():
    p = POSTES | {"dettes": 0.0, "dettes_court_terme": 0.0}
    r = ratios.calculer(pd.DataFrame([p])).iloc[0]
    assert np.isfinite(r["altman"])


def _extraire(tmp_path, lignes):
    """lignes : (siren, type_bilan, {code: montant})"""
    d = dossiers(True, tmp_path).creer()
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE t (siren VARCHAR, date_cloture_exercice DATE, type_bilan VARCHAR,"
        " liasse MAP(VARCHAR, INTEGER))"
    )
    for siren, genre, codes in lignes:
        con.execute(
            "INSERT INTO t VALUES (?, '2020-12-31', ?, MAP(?::VARCHAR[], ?::INTEGER[]))",
            [siren, genre, list(codes), list(codes.values())],
        )
    con.execute(f"COPY t TO '{d.bilans}' (FORMAT parquet)")
    return postes.extraire(CONFIG, d)


REEL = {"EE": 1000000, "CJ": 650000, "CK": 50000, "BT": 100000, "BX": 300000, "BZ": 50000,
        "CF": 150000, "DA": 100000, "DL": 400000, "DD": 10000, "DH": 190000, "EC": 500000,
        "EG": 400000, "DX": 150000, "DY": 100000, "FL": 2000000, "GG": 120000, "GA": 40000,
        "GE": 5000, "FP": 10000, "FQ": 5000, "GR": 10000, "HN": 100000,
        "FY": 300000, "FZ": 140000, "FX": 20000, "FO": 10000}  # fmt: skip
SIMPLIFIE = {"110": 1200000, "112": 200000, "096": 650000, "098": 50000, "060": 100000,
             "068": 300000, "072": 50000, "084": 150000, "120": 100000, "142": 400000,
             "126": 10000, "134": 190000, "176": 500000, "195": 100000, "166": 150000,
             "172": 100000, "210": 500000, "218": 1500000, "270": 120000, "254": 40000,
             "262": 5000, "230": 15000, "294": 10000, "310": 100000,
             "250": 300000, "252": 140000, "244": 20000, "226": 10000}  # fmt: skip


def test_les_deux_regimes_donnent_les_memes_postes(tmp_path):
    df, _ = _extraire(tmp_path, [("1", "C", REEL), ("2", "S", SIMPLIFIE)])
    assert len(df) == 2
    for nom, attendu in POSTES.items():
        assert df[nom].tolist() == [attendu * 1000] * 2, nom


def test_codes_simplifies_sans_zero_de_tete(tmp_path):
    sans_zero = {code.lstrip("0"): v for code, v in SIMPLIFIE.items()}
    df, _ = _extraire(tmp_path, [("1", "S", sans_zero)])
    for nom, attendu in POSTES.items():
        assert df[nom].tolist() == [attendu * 1000], nom


def test_rejets_et_doublons(tmp_path):
    df, etapes = _extraire(
        tmp_path,
        [
            ("1", "C", REEL),
            ("1", "S", SIMPLIFIE),  # même entreprise, même clôture : le réel l'emporte
            ("2", "C", REEL | {"EE": postes.ABSENT}),  # total absent
            ("3", "C", REEL | {"DL": 900000}),  # passif supérieur à l'actif
            ("4", "C", REEL | {"FL": 5000}),  # trop petite
            ("5", "K", REEL),  # comptes consolidés
        ],
    )
    assert df["siren"].tolist() == ["1"]
    assert df["type_bilan"].tolist() == ["C"]
    assert list(etapes.values()) == [5, 4, 3, 2, 1]


@pytest.mark.parametrize(
    ("nature", "attendu"),
    [
        ("Jugement d'ouverture de liquidation judiciaire", "defaillance"),
        ("Jugement d'ouverture d'une procédure de redressement judiciaire", "defaillance"),
        ("Jugement de conversion en liquidation judiciaire", "defaillance"),
        (
            "Jugement de conversion en liquidation judiciaire de la procédure de sauvegarde",
            "defaillance",
        ),
        (
            "Jugement prononçant la résolution du plan de sauvegarde et la liquidation judiciaire",
            "defaillance",
        ),
        ("Jugement d'ouverture d'une procédure de sauvegarde", "sauvegarde"),
        ("Jugement de clôture pour insuffisance d'actif", None),
        ("Jugement arrêtant le plan de redressement", None),
        (None, None),
    ],
)
def test_nature_des_jugements(nature, attendu):
    assert cible.classer(nature) == attendu


def test_cible_sans_fuite():
    """Clôture 31/12/2020 : prédiction au 31/08/2021, horizon jusqu'au 31/08/2022."""
    dates = {
        "avant": "2021-06-01",  # déjà connue : exclue
        "dedans": "2022-03-01",
        "apres": "2022-12-01",
        "aucune": None,
    }
    bilans = pd.DataFrame({"siren": list(dates), "date_cloture": pd.Timestamp("2020-12-31")})
    procedures = pd.DataFrame(
        [(s, pd.Timestamp(d), "defaillance") for s, d in dates.items() if d],
        columns=["siren", "date", "classe"],
    )
    df, _ = cible.etiqueter(bilans, procedures, pd.Timestamp("2026-01-01"), CONFIG)
    assert df.set_index("siren")["defaillance"].to_dict() == {"dedans": 1, "apres": 0, "aucune": 0}
    assert df["issue_connue"].all()
    tot, _ = cible.etiqueter(bilans, procedures, pd.Timestamp("2022-06-01"), CONFIG)
    assert not tot["issue_connue"].any()


def test_evolution_seulement_entre_exercices_consecutifs():
    r = ratios.calculer(pd.DataFrame([POSTES, POSTES | {"ca": 2200.0}, POSTES]))
    r["siren"] = "1"
    r["date_cloture"] = pd.to_datetime(["2018-12-31", "2019-12-31", "2022-12-31"])
    croissance = ratios.evolutions(r)["croissance_ca"]
    assert croissance[1] == pytest.approx(0.1)
    assert croissance[[0, 2]].isna().all()


@pytest.mark.parametrize("registre", [["123 456 789", "123456789"], "123 456 789 RCS Paris"])
def test_bodacc_ne_garde_pas_les_noms(registre):
    ligne = {
        "registre": registre,
        "dateparution": "2024-01-10",
        "typeavis": "annonce",
        "jugement": json.dumps(
            {"nature": "X", "date": "2024-01-02", "complementJugement": "Maître Untel"}
        ),
    }
    propre = collecte._sans_donnees_personnelles(ligne)
    assert propre["siren"] == "123456789"
    assert propre["date_jugement"] == "2024-01-02"
    assert "Untel" not in str(propre)


def test_selection_exacte_malgre_les_ex_aequo():
    assert evaluation.selection(np.zeros(1000), 0.05).sum() == 50


def test_sirens_fictifs_invalides():
    def luhn(s):
        doubles = [int(c) * 2 if i % 2 else int(c) for i, c in enumerate(s)]
        return sum(x - 9 if x > 9 else x for x in doubles) % 10 == 0

    assert luhn("732829320")  # exemple valide connu
    assert not any(luhn(s) for s in fictif.sirens_fictifs(500, np.random.default_rng(0)))


def test_chaine_complete(tmp_path):
    d = dossiers(True, tmp_path)
    r = cli.demo(CONFIG, d, n=4000)
    df, _ = jeu.construire(CONFIG, d)
    b = {n: x for n, x in df.groupby("bloc")}
    # Chaque issue d'un bloc est connue avant la première prédiction du suivant
    assert b["apprentissage"]["fin_horizon"].max() <= b["validation"]["date_prediction"].min()
    assert b["validation"]["fin_horizon"].max() <= b["test"]["date_prediction"].min()
    assert (r["mesures"]["Gini"] > 0.2).all()
    assert "Données fictives" in (d.sorties / "rapport.md").read_text(encoding="utf-8")


def test_collecte_bodacc_reprend_apres_coupure(tmp_path, monkeypatch):
    d = dossiers(True, tmp_path).creer()
    mois = pd.Timestamp.today().to_period("M")
    config = dataclasses.replace(CONFIG, debut_bodacc=(mois - 2).start_time)
    demandes = []

    def faux(url, cible, params):
        demandes.append(params["where"])
        avis = {"registre": ["123456789"], "dateparution": "2024-01-10", "jugement": None}
        cible.write_text(json.dumps(avis) + "\n", encoding="utf-8")

    monkeypatch.setattr(collecte, "_telecharger", faux)
    collecte._bodacc(config, d)
    assert len(demandes) == 3
    collecte._bodacc(config, d)
    assert len(demandes) == 4  # seul le mois en cours est relu
    procedures, fin = cible.lire_procedures(d)
    assert procedures.empty and fin == pd.Timestamp("2024-01-10")


def test_nouvel_essai_apres_une_erreur_reseau(tmp_path, monkeypatch):
    appels = []

    def capricieux(url, cible, params):
        appels.append(url)
        if len(appels) == 1:
            raise OSError("coupure")

    monkeypatch.setattr(collecte, "_telecharger_une_fois", capricieux)
    monkeypatch.setattr(collecte.time, "sleep", lambda s: None)
    collecte._telecharger("http://exemple", tmp_path / "x")
    assert len(appels) == 2
