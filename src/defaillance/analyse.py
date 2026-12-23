"""Notation d'une entreprise ou d'une liste, et simulation de scénarios."""

import io

import numpy as np
import pandas as pd

from . import ratios
from .jeu import SECTEURS

POSTES = [
    "total_actif", "actif_circulant", "stocks", "clients", "autres_creances", "tresorerie",
    "capital", "reserves_report", "capitaux_propres", "dettes", "dettes_court_terme",
    "fournisseurs", "autres_dettes_exploitation", "ca", "resultat_exploitation", "dotations",
    "reprises_autres_produits", "charges_personnel", "impots_taxes", "subventions",
    "autres_charges", "charges_financieres", "resultat_net",
]  # fmt: skip
EVOLUTIONS = ("marge_ebe", "autonomie", "tresorerie_ca")


def erreurs(p: dict) -> list[str]:
    """Incohérences qui rendraient le score absurde. Liste vide si tout va bien."""
    sortie = []
    if any(not np.isfinite(p[nom]) for nom in POSTES):
        return ["Un montant est manquant ou illisible."]
    if p["total_actif"] <= 0 or p["ca"] <= 0:
        sortie.append("Le total de l'actif et le chiffre d'affaires doivent être positifs.")
    if p["actif_circulant"] > p["total_actif"] * 1.02:
        sortie.append("L'actif circulant dépasse le total de l'actif.")
    if p["capitaux_propres"] + p["dettes"] > p["total_actif"] * 1.02:
        sortie.append("Les capitaux propres et les dettes dépassent le total du bilan.")
    if p["dettes_court_terme"] > p["dettes"] * 1.02:
        sortie.append("Les dettes à moins d'un an dépassent le total des dettes.")
    return sortie


def preparer(
    p: dict,
    secteur: str,
    age: float | None,
    ca_precedent: float | None = None,
    precedent: dict | None = None,
) -> pd.DataFrame:
    """Une ligne prête à être notée. Sans exercice N-1, les évolutions restent inconnues."""
    cas = ratios.calculer(pd.DataFrame([{nom: float(p[nom]) for nom in POSTES}]))
    for nom in ("croissance_ca", *(f"var_{e}" for e in EVOLUTIONS)):
        cas[nom] = np.nan
    if precedent:
        avant = ratios.calculer(pd.DataFrame([{nom: float(precedent[nom]) for nom in POSTES}]))
        ca_precedent = precedent["ca"]
        for nom in EVOLUTIONS:
            cas[f"var_{nom}"] = cas[nom] - avant[nom]
    if ca_precedent and ca_precedent > 0:
        cas["croissance_ca"] = p["ca"] / ca_precedent - 1
    cas["age"] = np.nan if age is None or pd.isna(age) else float(age)
    cas["secteur"] = pd.Categorical([secteur], categories=SECTEURS)
    return cas


def scenario(
    p: dict,
    baisse_ca: float = 0,
    part_variable: float = 0.6,
    jours_clients: float = 0,
    apport: float = 0,
    etalement: float = 0,
) -> dict:
    """Postes après un choc. Le bilan reste équilibré : la trésorerie absorbe tout.

    baisse_ca et part_variable en proportion, apport et etalement en euros. L'impôt est ignoré.
    """
    n = dict(p)
    n["ca"] = p["ca"] * (1 - baisse_ca)
    perte = p["ca"] * baisse_ca * (1 - part_variable)
    n["resultat_exploitation"] -= perte
    n["resultat_net"] -= perte
    n["capitaux_propres"] += apport - perte
    n["capital"] += apport

    n["clients"] = p["clients"] * (1 - baisse_ca) + jours_clients * n["ca"] / 360
    n["stocks"] = p["stocks"] * (1 - baisse_ca)
    n["fournisseurs"] = p["fournisseurs"] * (1 - baisse_ca)
    d_creances = n["clients"] - p["clients"] + n["stocks"] - p["stocks"]
    d_fournisseurs = n["fournisseurs"] - p["fournisseurs"]

    caisse = p["tresorerie"] - perte + apport - d_creances + d_fournisseurs
    n["tresorerie"] = max(caisse, 0)
    decouvert = max(-caisse, 0)  # ce que la caisse ne couvre pas devient du découvert
    d_actif = d_creances + n["tresorerie"] - p["tresorerie"]
    n["actif_circulant"] += d_actif
    n["total_actif"] += d_actif
    n["dettes"] += d_fournisseurs + decouvert
    n["dettes_court_terme"] += d_fournisseurs + decouvert
    n["dettes_court_terme"] -= min(etalement, max(n["dettes_court_terme"], 0))
    return n


def modele_portefeuille(exemples: dict[str, dict]) -> bytes:
    lignes = [{"nom": n, "secteur": "Commerce", "age": 8} | p for n, p in exemples.items()]
    df = pd.DataFrame(lignes)[["nom", "secteur", "age", "ca_precedent", *POSTES]]
    return df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")


def lire_portefeuille(contenu: bytes, maximum: int = 5000) -> pd.DataFrame:
    try:
        texte = contenu.decode("utf-8-sig")
    except UnicodeDecodeError:
        texte = contenu.decode("cp1252", errors="replace")
    entete = texte.split("\n", 1)[0]
    df = pd.read_csv(io.StringIO(texte), sep=max(";,\t", key=entete.count), dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    manquantes = [c for c in ["nom", *POSTES] if c not in df]
    if manquantes:
        raise ValueError(f"Colonnes absentes : {', '.join(manquantes)}")
    if len(df) > maximum:
        raise ValueError(f"{len(df)} lignes : le maximum est de {maximum}.")
    for nom in ("age", "ca_precedent", "secteur"):
        if nom not in df:
            df[nom] = None
    for nom in [*POSTES, "age", "ca_precedent"]:
        propre = df[nom].astype("string").str.replace("[\\s\u00a0\u202f€]", "", regex=True)
        df[nom] = pd.to_numeric(propre.str.replace(",", "."), errors="coerce").astype(float)
    df["secteur"] = df["secteur"].where(df["secteur"].isin(SECTEURS), "Inconnu")
    return df


def noter_portefeuille(modeles, df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne incohérente est signalée au lieu d'être notée."""
    lignes = df.to_dict("records")
    soucis = [" ".join(erreurs(x)) for x in lignes]
    sortie = pd.DataFrame({"Entreprise": df["nom"], "Secteur": df["secteur"], "Remarque": soucis})
    bons = [i for i, s in enumerate(soucis) if not s]
    if bons:
        cas = pd.concat(
            [
                preparer(
                    lignes[i], lignes[i]["secteur"], lignes[i]["age"], lignes[i]["ca_precedent"]
                )
                for i in bons
            ],
            ignore_index=True,
        )
        cas["secteur"] = pd.Categorical(cas["secteur"], categories=SECTEURS)
        cas.index = sortie.index[bons]
        sortie["Risque"] = modeles.probabilites(cas)["LightGBM"]
        sortie["Altman Z''"] = cas["altman"]
        sortie["Zone Altman"] = cas["altman"].map(ratios.zone_altman)
        sortie["Conan-Holder"] = cas["conan_holder"]
        sortie["Zone Conan-Holder"] = cas["conan_holder"].map(ratios.zone_conan_holder)
        effets = modeles.contributions(cas)
        sortie["Premier facteur de risque"] = effets.idxmax(axis=1).map(ratios.LIBELLES)
        sortie = sortie.sort_values("Risque", ascending=False, na_position="last")
    return sortie.reset_index(drop=True)


def classeur(feuilles: dict[str, pd.DataFrame]) -> bytes:
    """Classeur Excel mis en forme, une feuille par tableau."""
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    tampon = io.BytesIO()
    with pd.ExcelWriter(tampon, engine="openpyxl") as sortie:
        for titre, df in feuilles.items():
            df.to_excel(sortie, sheet_name=titre, index=False)
            feuille = sortie.sheets[titre]
            feuille.freeze_panes = "A2"
            for cellule in feuille[1]:
                cellule.font = Font(bold=True, color="FFFFFF")
                cellule.fill = PatternFill("solid", fgColor="1757AC")
            for i, colonne in enumerate(df.columns, start=1):
                largeur = max([len(str(colonne)), *(len(str(v)) for v in df[colonne].head(200))])
                feuille.column_dimensions[get_column_letter(i)].width = min(largeur + 3, 60)
                for (cellule,) in feuille.iter_rows(min_row=2, min_col=i, max_col=i):
                    if isinstance(cellule.value, float):
                        grand = abs(cellule.value) >= 1000
                        cellule.number_format = "#,##0" if grand else "0.0000"
                    elif isinstance(cellule.value, str) and cellule.value[:1] in "=+-@":
                        cellule.data_type = "s"  # un nom saisi n'est jamais une formule
    return tampon.getvalue()
