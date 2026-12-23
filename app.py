"""Application de démonstration : streamlit run app.py"""

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from defaillance import cli, ratios
from defaillance.config import charger, dossiers
from defaillance.jeu import SECTEURS
from defaillance.modeles import A_COMPARER
from defaillance.rapport import COULEURS, nombre, pourcent

CONFIG = charger()
# Par défaut, aucune entreprise réelle n'est identifiable. À n'activer que sur son ordinateur.
AFFICHER_SIREN = os.environ.get("AFFICHER_SIREN") == "1"
ZONES = {"danger": "Zone de danger", "grise": "Zone grise", "saine": "Zone saine"}
TEINTES = {"danger": "red", "grise": "orange", "saine": "green"}

st.set_page_config(page_title=CONFIG.nom_projet, layout="wide")


@st.cache_resource(show_spinner="Préparation du modèle…")
def ouvrir():
    """Sorties locales, sinon modèle publié dans le dépôt, sinon démo fictive."""
    local, fictif = dossiers(fictif=False).sorties, dossiers(fictif=True)
    publie = Path(os.environ.get("DOSSIER_MODELE", Path(__file__).parent / "modele"))
    for dossier in (local, publie, fictif.sorties):
        if (dossier / "modeles.joblib").exists():
            break
    else:
        cli.demo(CONFIG, fictif)
        dossier = fictif.sorties
    entreprises = dossier / "derniers_bilans.parquet"
    return (
        joblib.load(dossier / "modeles.joblib"),
        joblib.load(dossier / "resultats.joblib"),
        pd.read_parquet(entreprises) if entreprises.exists() else None,
    )


modeles, resultats, bilans = ouvrir()


def valeur(nom: str, x) -> str:
    if nom == "secteur":
        return str(x)
    if pd.isna(x):
        return "inconnu"
    if nom in ("bfr_jours", "delai_clients", "delai_fournisseurs"):
        return f"{nombre(x)} jours"
    if nom == "age":
        return f"{nombre(x)} ans"
    if nom == "capital_entame":
        return "oui" if x else "non"
    if nom in ("log_ca", "log_actif"):
        return f"{nombre(10**x / 1000)} k€"
    if nom in ("liquidite_generale", "x4_fonds_propres_dettes", "ebe_dettes", "rotation_actif",
               "ecart_liquidite_generale"):  # fmt: skip
        return nombre(x, 2)
    return pourcent(x)


def fiche(ligne: pd.DataFrame) -> None:
    """Affiche le score, les explications et la comparaison au secteur pour une entreprise."""
    un = ligne.iloc[0]
    proba = modeles.probabilites(ligne)["LightGBM"].iloc[0]
    rang = np.searchsorted(resultats["distribution"], proba) / len(resultats["distribution"])
    test = resultats["blocs"]["test"]
    moyenne = test["défaillances"] / test["bilans"]

    a, b, c, e = st.columns(4)
    a.metric(f"Risque estimé à {CONFIG.horizon_mois} mois", pourcent(proba))
    b.metric("Plus risquée que (part des entreprises)", f"{nombre(100 * rang)} %")
    for colonne, nom, z, zone in (
        (c, "Altman Z''", un["altman"], ratios.zone_altman(un["altman"])),
        (e, "Conan-Holder", un["conan_holder"], ratios.zone_conan_holder(un["conan_holder"])),
    ):
        colonne.metric(nom, nombre(z, 2))
        colonne.badge(ZONES[zone], color=TEINTES[zone])

    st.caption(f"Risque moyen observé sur la période de test : {pourcent(moyenne)}.")

    contributions = modeles.contributions(ligne).iloc[0]
    x = modeles.preparation.appliquer(ligne).iloc[0]
    tete = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:8][::-1]
    etiquettes = [f"{ratios.LIBELLES[n]} : {valeur(n, x[n])}" for n in tete.index]
    figure = go.Figure(
        go.Bar(
            x=tete.values,
            y=etiquettes,
            orientation="h",
            marker_color=["#ec4647" if v > 0 else "#257de0" for v in tete.values],
            hovertemplate="%{y}<br>effet : %{x:+.2f}<extra></extra>",
        )
    )
    figure.update_layout(
        height=340,
        margin=dict(l=0, r=10, t=10, b=0),
        xaxis_title="← réduit le risque · augmente le risque →",
        bargap=0.35,
    )
    figure.update_yaxes(automargin=True)
    st.subheader("Ce qui pèse dans le score")
    st.plotly_chart(figure, width="stretch")

    st.subheader("Par rapport au secteur")
    medianes = modeles.preparation.medianes
    secteur = str(un["secteur"])
    if secteur in medianes.index:
        st.table(
            pd.DataFrame(
                {
                    "Ratio": [ratios.LIBELLES[n] for n in A_COMPARER],
                    "Entreprise": [valeur(n, x[n]) for n in A_COMPARER],
                    f"Médiane {secteur}": [valeur(n, medianes.loc[secteur, n]) for n in A_COMPARER],
                }
            ).set_index("Ratio")
        )
    else:
        st.write("Pas de médiane disponible pour ce secteur.")
    st.caption(
        "Estimation statistique à partir de comptes passés. Ce n'est ni un avis de solvabilité "
        "ni une prédiction individuelle certaine."
    )


st.title("Risque de défaillance des entreprises")
if resultats["fictif"]:
    st.warning(
        "Démonstration sur des **entreprises fictives**. Les performances affichées ne valent "
        "pas pour de vraies entreprises.",
    )

else:
    test = resultats["blocs"]["test"]
    st.write(
        "Modèle entraîné sur les comptes publiés à l'INPI et les procédures du BODACC, testé sur "
        f"{nombre(test['bilans'])} bilans. Le code est sur "
        "[GitHub](https://github.com/PA-TechWorks/defaillance-radar)."
    )

noms = ["Simuler un bilan", "Comparaison des scores"] + (["Explorer"] if bilans is not None else [])
simuler, comparer, *explorer = st.tabs(noms)

EXEMPLES = {
    "PME saine": {},
    "PME fragile": {
        "actif_circulant": 420_000, "tresorerie": 12_000, "reserves_report": 40_000,
        "capitaux_propres": 35_000, "dettes": 765_000, "dettes_court_terme": 610_000,
        "fournisseurs": 310_000, "autres_dettes_exploitation": 240_000,
        "resultat_exploitation": -38_000, "charges_personnel": 470_000,
        "charges_financieres": 16_000, "resultat_net": -55_000, "ca_precedent": 1_450_000,
    },
}  # fmt: skip


def afficher_explorateur() -> None:
    if AFFICHER_SIREN and not resultats["fictif"]:
        saisi = st.text_input("SIREN").replace(" ", "")
        trouve = bilans[bilans["siren"] == saisi]
        if saisi and trouve.empty:
            st.info(
                "Aucun bilan exploitable pour ce SIREN : comptes confidentiels ou hors périmètre."
            )
    else:
        gauche, droite = st.columns([2, 1])
        filtre = gauche.selectbox(
            "Secteur", ["Tous"] + sorted(bilans["secteur"].astype(str).unique())
        )
        choix = bilans if filtre == "Tous" else bilans[bilans["secteur"].astype(str) == filtre]
        choix = choix.sort_values("LightGBM", ascending=False).head(50)
        rang_choisi = droite.selectbox(
            "Entreprise, de la plus à la moins risquée",
            range(len(choix)),
            format_func=lambda i: f"Entreprise {i + 1}",
        )
        trouve = choix.iloc[[rang_choisi]]
    if len(trouve):
        fiche(trouve)


if explorer:
    with explorer[0]:
        afficher_explorateur()

with simuler:
    st.write("Saisis les postes d'un bilan au réel normal, en euros, ou pars d'un exemple fictif.")
    champs = {
        "Bilan": [
            ("total_actif", "Total actif net", 800_000),
            ("actif_circulant", "Actif circulant net", 480_000),
            ("stocks", "Stocks", 120_000),
            ("clients", "Créances clients", 210_000),
            ("autres_creances", "Autres créances", 60_000),
            ("tresorerie", "Trésorerie", 90_000),
            ("capital", "Capital social", 50_000),
            ("reserves_report", "Réserves + report à nouveau", 150_000),
            ("capitaux_propres", "Total capitaux propres", 230_000),
        ],
        "Dettes": [
            ("dettes", "Total des dettes", 570_000),
            ("dettes_court_terme", "dont à moins d'un an", 400_000),
            ("fournisseurs", "Fournisseurs", 190_000),
            ("autres_dettes_exploitation", "Dettes fiscales, sociales et autres", 130_000),
        ],
        "Compte de résultat": [
            ("ca", "Chiffre d'affaires", 1_300_000),
            ("ca_precedent", "Chiffre d'affaires N-1 (0 si inconnu)", 1_250_000),
            ("resultat_exploitation", "Résultat d'exploitation", 45_000),
            ("dotations", "Dotations aux amortissements et provisions", 35_000),
            ("reprises_autres_produits", "Reprises et autres produits", 0),
            ("charges_personnel", "Salaires et charges sociales", 380_000),
            ("impots_taxes", "Impôts et taxes", 20_000),
            ("subventions", "Subventions d'exploitation", 0),
            ("autres_charges", "Autres charges", 0),
            ("charges_financieres", "Intérêts et charges financières", 9_000),
            ("resultat_net", "Résultat net", 30_000),
        ],
    }
    defauts = {nom: defaut for liste in champs.values() for nom, _, defaut in liste}

    def remplir() -> None:
        for nom, v in (defauts | EXEMPLES[st.session_state["exemple"]]).items():
            st.session_state[nom] = v

    if "ca" not in st.session_state:
        st.session_state["exemple"] = "PME saine"
        remplir()
    st.selectbox("Exemple", list(EXEMPLES), key="exemple", on_change=remplir)
    with st.form("bilan"):
        saisie = {}
        for colonne, (titre, liste) in zip(st.columns(3), champs.items(), strict=True):
            colonne.markdown(f"**{titre}**")
            for nom, libelle, _ in liste:
                saisie[nom] = float(colonne.number_input(libelle, step=1000, key=nom))
        g, dr = st.columns(2)
        activite = g.selectbox(
            "Secteur d'activité", [x for x in SECTEURS if x != "Finance"], index=5
        )
        age = dr.number_input("Âge de l'entreprise (années)", 0, 200, 8)
        valide = st.form_submit_button("Calculer le score", type="primary")
    erreurs = []
    if saisie["total_actif"] <= 0 or saisie["ca"] <= 0:
        erreurs.append("Le total de l'actif et le chiffre d'affaires doivent être positifs.")
    if saisie["actif_circulant"] > saisie["total_actif"]:
        erreurs.append("L'actif circulant dépasse le total de l'actif.")
    if saisie["capitaux_propres"] + saisie["dettes"] > saisie["total_actif"] * 1.02:
        erreurs.append("Les capitaux propres et les dettes dépassent le total du bilan.")
    if saisie["dettes_court_terme"] > saisie["dettes"]:
        erreurs.append("Les dettes à moins d'un an dépassent le total des dettes.")
    if valide and erreurs:
        for e in erreurs:
            st.error(e)
    elif valide:
        if saisie["ca"] < CONFIG.ca_min:
            st.info("CA inférieur à 100 000 € : le modèle n'a pas été entraîné sur cette taille.")
        cas = ratios.calculer(pd.DataFrame([saisie]))
        for nom in ("croissance_ca", "var_marge_ebe", "var_autonomie", "var_tresorerie_ca"):
            cas[nom] = np.nan  # il faudrait le bilan N-1 complet
        if saisie["ca_precedent"] > 0:
            cas["croissance_ca"] = saisie["ca"] / saisie["ca_precedent"] - 1
        cas["age"] = float(age)
        cas["secteur"] = pd.Categorical([activite], categories=SECTEURS)
        fiche(cas)

with comparer:
    m = resultats["mesures"]
    part = pourcent(CONFIG.part_surveillee, 0)
    st.write(
        f"Si on ne surveille que les {part} d'entreprises jugées les plus risquées, "
        "combien de défaillances retrouve-t-on ?"
    )
    for colonne, nom in zip(st.columns(len(m)), m.index, strict=True):
        colonne.metric(nom, pourcent(m.loc[nom, "Rappel"]))
    figure = go.Figure()
    for nom, courbe in resultats["capture"].items():
        figure.add_scatter(
            x=courbe["part"], y=courbe["rappel"], name=nom,
            line=dict(color=COULEURS[nom], width=2), hovertemplate="%{y:.0%}",
        )  # fmt: skip
    figure.add_scatter(
        x=[0, 1], y=[0, 1], name="Au hasard", hoverinfo="skip",
        line=dict(color="#9c9c9c", width=1, dash="dash"),
    )  # fmt: skip
    figure.update_layout(
        height=420,
        hovermode="x unified",
        margin=dict(l=0, r=10, t=10, b=0),
        legend=dict(orientation="h", y=1.12),
        xaxis=dict(title="Part des entreprises surveillées", tickformat=".0%"),
        yaxis=dict(title="Défaillances retrouvées", tickformat=".0%", rangemode="tozero"),
    )
    st.plotly_chart(figure, width="stretch")
    st.dataframe(
        m.assign(
            Rappel=m["Rappel"].map(pourcent),
            Précision=m["Précision"].map(pourcent),
        ).round(4),
        width="stretch",
    )
    test = resultats["blocs"]["test"]
    st.caption(
        f"Test sur {nombre(test['bilans'])} bilans et {nombre(test['défaillances'])} défaillances, "
        f"postérieurs à toutes les données d'apprentissage. Modèle retenu sur la validation : "
        f"{resultats['retenu']}."
    )
