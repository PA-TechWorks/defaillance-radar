"""Ratios financiers, Z'' d'Altman et score de Conan-Holder."""

import numpy as np
import pandas as pd

SEUIL_DANGER = 1.1
SEUIL_SAIN = 2.6
CH_DANGER = 0.04
CH_SAIN = 0.09

LIBELLES = {
    "x1_fonds_roulement": "Fonds de roulement / actif",
    "x2_benefices_accumules": "Bénéfices accumulés / actif",
    "x3_rentabilite_actif": "Résultat d'exploitation / actif",
    "x4_fonds_propres_dettes": "Capitaux propres / dettes",
    "liquidite_generale": "Liquidité générale",
    "tresorerie_ca": "Trésorerie / CA",
    "bfr_jours": "BFR en jours de CA",
    "delai_clients": "Délai clients (jours)",
    "delai_fournisseurs": "Dettes fournisseurs (jours de CA)",
    "autonomie": "Capitaux propres / actif",
    "ebe_dettes": "EBE / dettes",
    "marge_ebe": "Marge d'EBE",
    "marge_nette": "Marge nette",
    "poids_interets": "Charges financières / CA",
    "rotation_actif": "CA / actif",
    "capital_entame": "Capitaux propres sous la moitié du capital",
    "croissance_ca": "Croissance du CA",
    "var_marge_ebe": "Évolution de la marge d'EBE",
    "var_autonomie": "Évolution de l'autonomie",
    "var_tresorerie_ca": "Évolution de la trésorerie",
    "log_ca": "Taille (CA)",
    "log_actif": "Taille (actif)",
    "age": "Âge de l'entreprise",
    "ecart_marge_ebe": "Marge d'EBE / secteur",
    "ecart_autonomie": "Autonomie / secteur",
    "ecart_liquidite_generale": "Liquidité / secteur",
    "personnel_va": "Charges de personnel / valeur ajoutée",
    "secteur": "Secteur d'activité",
}


def _diviser(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.where(b != 0)


def calculer(p: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les ratios d'un exercice aux postes comptables."""
    r = p.copy()
    r["ebe"] = (
        p["resultat_exploitation"]
        + p["dotations"]
        + p["autres_charges"]
        - p["reprises_autres_produits"]
    )
    bfr = (
        p["stocks"]
        + p["clients"]
        + p["autres_creances"]
        - p["fournisseurs"]
        - p["autres_dettes_exploitation"]
    )
    actif, ca, dettes = p["total_actif"], p["ca"], p["dettes"]

    r["x1_fonds_roulement"] = (p["actif_circulant"] - p["dettes_court_terme"]) / actif
    # Retained earnings = réserves + RAN + résultat non encore affecté
    r["x2_benefices_accumules"] = (p["reserves_report"] + p["resultat_net"]) / actif
    r["x3_rentabilite_actif"] = p["resultat_exploitation"] / actif
    r["x4_fonds_propres_dettes"] = _diviser(p["capitaux_propres"], dettes)

    r["liquidite_generale"] = _diviser(p["actif_circulant"], p["dettes_court_terme"])
    r["tresorerie_ca"] = _diviser(p["tresorerie"], ca)
    r["bfr_jours"] = _diviser(bfr, ca) * 360
    r["delai_clients"] = _diviser(p["clients"], ca) * 360
    r["delai_fournisseurs"] = _diviser(p["fournisseurs"], ca) * 360
    r["autonomie"] = p["capitaux_propres"] / actif
    r["ebe_dettes"] = _diviser(r["ebe"], dettes)
    r["marge_ebe"] = _diviser(r["ebe"], ca)
    r["marge_nette"] = _diviser(p["resultat_net"], ca)
    r["poids_interets"] = _diviser(p["charges_financieres"], ca)
    r["rotation_actif"] = ca / actif
    r["capital_entame"] = (p["capitaux_propres"] < p["capital"] / 2).astype(float)
    r["log_ca"] = np.log10(ca.clip(lower=1))
    r["log_actif"] = np.log10(actif.clip(lower=1))
    va = r["ebe"] + p["charges_personnel"] + p["impots_taxes"] - p["subventions"]
    r["personnel_va"] = _diviser(p["charges_personnel"], va.where(va > 0))
    r["altman"] = altman(r)
    r["conan_holder"] = conan_holder(p, r)
    return r


def conan_holder(p: pd.DataFrame, r: pd.DataFrame) -> pd.Series:
    """Conan et Holder (1979), étalonné sur des PME industrielles françaises."""
    actif = p["total_actif"]
    r1 = r["ebe_dettes"].fillna(2).clip(-2, 2)  # sans dette : plafond
    r2 = (actif - p["dettes_court_terme"]) / actif  # capitaux permanents
    r3 = (p["actif_circulant"] - p["stocks"]) / actif
    r4 = r["poids_interets"].fillna(0)
    # VA négative ou nulle : le ratio n'a plus de sens, on le met au plafond
    r5 = r["personnel_va"].fillna(2).clip(0, 2)
    return 0.24 * r1 + 0.22 * r2 + 0.16 * r3 - 0.87 * r4 - 0.10 * r5


def altman(r: pd.DataFrame) -> pd.Series:
    """Z'', version pour sociétés non cotées. X4 est plafonné à 10 (entreprises sans dette)."""
    x4 = r["x4_fonds_propres_dettes"].fillna(10).clip(-10, 10)
    return (
        6.56 * r["x1_fonds_roulement"]
        + 3.26 * r["x2_benefices_accumules"]
        + 6.72 * r["x3_rentabilite_actif"]
        + 1.05 * x4
    )


def zone_altman(z: float) -> str:
    if z < SEUIL_DANGER:
        return "danger"
    return "saine" if z > SEUIL_SAIN else "grise"


def zone_conan_holder(z: float) -> str:
    if z < CH_DANGER:
        return "danger"
    return "saine" if z > CH_SAIN else "grise"


def evolutions(r: pd.DataFrame) -> pd.DataFrame:
    """Compare chaque exercice au précédent, si les clôtures sont espacées d'environ un an."""
    r = r.sort_values(["siren", "date_cloture"]).reset_index(drop=True)
    avant = r.groupby("siren")[
        ["date_cloture", "ca", "marge_ebe", "autonomie", "tresorerie_ca"]
    ].shift(1)
    ecart = (r["date_cloture"] - avant["date_cloture"]).dt.days
    comparable = ecart.between(300, 430)
    r["croissance_ca"] = _diviser(r["ca"], avant["ca"]).sub(1).where(comparable)
    for nom in ("marge_ebe", "autonomie", "tresorerie_ca"):
        r[f"var_{nom}"] = (r[nom] - avant[nom]).where(comparable)
    return r
