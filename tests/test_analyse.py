import io

import numpy as np
import openpyxl
import pandas as pd
import pytest

from defaillance import analyse, fec

ENTETE = "\t".join(fec.COLONNES)


def _fec(*mouvements):
    """mouvements : (compte, tiers, montant), positif au débit, dans une seule écriture."""
    lignes = [ENTETE]
    for compte, tiers, m in mouvements:
        d, c = (f"{max(x, 0):.2f}".replace(".", ",") for x in (m, -m))
        lignes.append(
            f"OD\tOD\t1\t20251231\t{compte}\tx\t{tiers}\t\tP\t20251231\tx\t{d}\t{c}\t\t\t20251231\t\t"
        )
    return "\n".join(lignes).encode()


COMPLET = [
    ("213000", "", 500), ("281300", "", -200), ("370000", "", 100), ("397000", "", -10),
    ("411000", "A", 300), ("411000", "B", -40), ("409100", "", 5), ("512000", "", 80),
    ("519000", "", -30), ("486000", "", 15), ("101000", "", -100), ("106000", "", -150),
    ("151000", "", -20), ("164000", "", -200), ("401000", "F", -90), ("404000", "", -10),
    ("431000", "", -60), ("445660", "", 12), ("487000", "", -7),
    ("707000", "", -1000), ("607000", "", 500), ("603700", "", 20), ("613000", "", 80),
    ("641000", "", 200), ("635000", "", 15), ("681100", "", 40), ("661000", "", 10),
    ("740000", "", -5), ("695000", "", 45),
]  # fmt: skip


def test_fec_converti_en_bilan_et_sig():
    df = fec.lire(_fec(*COMPLET))
    r = fec.analyser(df, part_emprunts_court_terme=0.25)
    p, sig = r["postes"], r["sig"]
    assert r["ecart"] == pytest.approx(0) and not r["avis"]
    # Le client B, créditeur, est au passif et ne vient pas réduire les créances
    assert p["clients"] == 300
    assert p["autres_creances"] == 17
    assert p["actif_circulant"] == 100 + 300 + 17 + 80 + 15 - 10
    assert p["total_actif"] == p["actif_circulant"] + 300
    assert p["resultat_net"] == 95
    assert p["capitaux_propres"] == 345
    assert p["dettes"] == 200 + 30 + 90 + 60 + 10 + 40 + 7
    assert p["dettes_court_terme"] == p["dettes"] - 150
    assert sig["Marge commerciale"] == 480
    assert sig["Valeur ajoutée"] == 400
    assert sig["Excédent brut d'exploitation"] == 190
    assert sig["Résultat d'exploitation"] == 150
    assert sig["Résultat courant avant impôt"] == 140
    assert sig["Capacité d'autofinancement"] == 135
    assert fec.controler(df).set_index("Contrôle")["État"]["Équilibre général"] == "OK"


def test_fec_montant_sens_et_autre_separateur():
    texte = ENTETE.replace("Debit\tCredit", "Montant\tSens") + "\n"
    base = "OD\tOD\t1\t20251231\t{}\tx\t\t\tP\t20251231\tx\t{}\t{}\t\t\t20251231\t\t\n"
    texte += base.format("512000", "1 234,50", "D") + base.format("707000", "1 234,50", "C")
    df = fec.lire(texte.replace("\t", "|").encode("cp1252"))
    assert df["Debit"].tolist() == [1234.5, 0]
    assert df["Credit"].tolist() == [0, 1234.5]


def test_fec_controles_detectent_les_problemes():
    df = fec.lire(_fec(("411000", "A", 100), ("707000", "", -90)))
    etats = fec.controler(df).set_index("Contrôle")["État"]
    assert etats["Équilibre général"] == "Anomalie"
    assert etats["Équilibre par écriture"] == "Anomalie"
    with pytest.raises(fec.FecIllisible):
        fec.lire(b"bonjour;monde\n1;2\n")


def test_fec_exemple_coherent():
    df = fec.lire(fec.exemple())
    r = fec.analyser(df)
    assert abs(r["ecart"]) < 0.01 and not r["avis"]
    assert not analyse.erreurs(r["postes"])
    assert "Anomalie" not in set(fec.controler(df)["État"])


BASE = fec.analyser(fec.lire(fec.exemple()))["postes"]


def _hors_capitaux_et_dettes(p):
    return p["total_actif"] - p["capitaux_propres"] - p["dettes"]


@pytest.mark.parametrize(
    "choc",
    [
        {"baisse_ca": 0.3},
        {"jours_clients": 45},
        {"apport": 50000},
        {"etalement": 30000},
        {"baisse_ca": 0.5, "jours_clients": 60, "part_variable": 0.1},
    ],
)
def test_scenario_garde_le_bilan_equilibre(choc):
    n = analyse.scenario(BASE, **choc)
    assert _hors_capitaux_et_dettes(n) == pytest.approx(_hors_capitaux_et_dettes(BASE), abs=0.01)
    assert n["tresorerie"] >= 0
    assert n["actif_circulant"] - BASE["actif_circulant"] == pytest.approx(
        n["total_actif"] - BASE["total_actif"], abs=0.01
    )


def test_scenario_neutre():
    assert analyse.scenario(BASE) == pytest.approx(BASE)


def test_evolutions_avec_exercice_precedent():
    avant = BASE | {"ca": BASE["ca"] / 1.1}
    cas = analyse.preparer(BASE, "Commerce", 5, precedent=avant).iloc[0]
    assert cas["croissance_ca"] == pytest.approx(0.1)
    assert cas["var_autonomie"] == 0
    seul = analyse.preparer(BASE, "Commerce", None).iloc[0]
    assert np.isnan(seul["croissance_ca"]) and np.isnan(seul["age"])


class _Faux:
    def probabilites(self, df):
        return pd.DataFrame({"LightGBM": np.linspace(0.1, 0.2, len(df))}, index=df.index)

    def contributions(self, df):
        return pd.DataFrame({"marge_ebe": 1.0, "autonomie": 0.0}, index=df.index)


def test_portefeuille_signale_les_lignes_incoherentes():
    contenu = analyse.modele_portefeuille(
        {"A": BASE | {"ca_precedent": 0}, "B": BASE | {"ca_precedent": 0, "total_actif": -1}}
    )
    notes = analyse.noter_portefeuille(_Faux(), analyse.lire_portefeuille(contenu))
    notes = notes.set_index("Entreprise")
    assert notes.loc["A", "Risque"] == 0.1 and notes.loc["A", "Remarque"] == ""
    assert np.isnan(notes.loc["B", "Risque"]) and notes.loc["B", "Remarque"]
    with pytest.raises(ValueError, match="Colonnes absentes"):
        analyse.lire_portefeuille(b"nom;ca\nA;1\n")


def test_classeur_ne_cree_pas_de_formule():
    contenu = analyse.classeur({"X": pd.DataFrame({"nom": ["=1+1"], "v": [1.5]})})
    cellule = openpyxl.load_workbook(io.BytesIO(contenu))["X"]["A2"]
    assert cellule.value == "=1+1" and cellule.data_type == "s"
