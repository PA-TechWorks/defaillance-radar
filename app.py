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

from defaillance import analyse, cli, fec, ratios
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

noms = ["Analyser une entreprise", "Portefeuille", "Panorama", "Comparaison des scores"]
analyser, portefeuille, panorama, comparer, *explorer = st.tabs(
    noms + (["Explorer"] if bilans is not None else [])
)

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

CHAMPS = {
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

ACTIVITES = [x for x in SECTEURS if x != "Finance"]
DEFAUTS = {nom: defaut for liste in CHAMPS.values() for nom, _, defaut in liste}
LIBELLES_POSTES = {nom: libelle for liste in CHAMPS.values() for nom, libelle, _ in liste}


def euros(x: float) -> str:
    return f"{nombre(x)} €"


def saisir() -> dict | None:
    """Formulaire de saisie. Renvoie une analyse quand il est validé."""

    def remplir() -> None:
        for nom, v in (DEFAUTS | EXEMPLES[st.session_state["exemple"]]).items():
            st.session_state[nom] = v

    # Streamlit oublie un champ qui n'est plus affiché, par exemple après un passage par le FEC
    if "ca" not in st.session_state:
        st.session_state["exemple"] = "PME saine"
        remplir()
    st.selectbox("Exemple fictif", list(EXEMPLES), key="exemple", on_change=remplir)
    with st.form("bilan"):
        saisie = {}
        for colonne, (titre, liste) in zip(st.columns(3), CHAMPS.items(), strict=True):
            colonne.markdown(f"**{titre}**")
            for nom, libelle, _ in liste:
                saisie[nom] = float(colonne.number_input(libelle, step=1000, key=nom))
        g, dr = st.columns(2)
        activite = g.selectbox("Secteur d'activité", ACTIVITES, index=5)
        age = dr.number_input("Âge de l'entreprise (années)", 0, 200, 8)
        if not st.form_submit_button("Calculer le score", type="primary"):
            return None
    avant = saisie.pop("ca_precedent")
    return {"postes": saisie, "secteur": activite, "age": age, "ca_precedent": avant}


def importer() -> dict | None:
    st.write(
        "Le FEC est contrôlé, puis converti en bilan et en SIG. Il est traité en mémoire et "
        "l'application ne l'enregistre pas."
    )
    st.info(
        "Sur la version en ligne, le fichier passe par le serveur de l'hébergeur : n'envoie "
        "jamais le FEC d'un client sans accord. Pour de vraies données, lance l'application sur "
        "ton ordinateur."
    )
    st.download_button("Télécharger un FEC fictif", fec.exemple(), "FEC_exemple.txt", "text/plain")
    a, b = st.columns(2)
    courant = a.file_uploader("FEC de l'exercice", type=["txt", "csv"], key="fec")
    ancien = b.file_uploader("FEC N-1 (facultatif)", type=["txt", "csv"], key="fec_avant")
    a, b, c = st.columns(3)
    activite = a.selectbox("Secteur d'activité", ACTIVITES, index=5, key="fec_secteur")
    age = b.number_input("Âge de l'entreprise (années)", 0, 200, 8, key="fec_age")
    part = c.slider(
        "Emprunts dus sous un an", 0, 100, 20, 5, format="%d %%",
        help="Le FEC ne donne pas l'échéancier des emprunts.",
    )  # fmt: skip
    if not st.button("Analyser le FEC", type="primary", disabled=courant is None):
        return None
    try:
        lignes = fec.lire(courant.getvalue())
        lu = fec.analyser(lignes, part / 100)
        avant = fec.analyser(fec.lire(ancien.getvalue()), part / 100) if ancien else None
    except fec.FecIllisible as e:
        st.error(str(e))
        return None
    return {
        "postes": lu["postes"],
        "secteur": activite,
        "age": age,
        "precedent": avant["postes"] if avant else None,
        "sig": lu["sig"],
        "sig_avant": avant["sig"] if avant else None,
        "controles": fec.controler(lignes),
        "avis": lu["avis"] + ([f"N-1 : {x}" for x in avant["avis"]] if avant else []),
    }


def tableau_sig(a: dict) -> pd.DataFrame:
    sig = pd.DataFrame({"Solde": a["sig"].keys(), "Montant": a["sig"].values()})
    ca = a["sig"]["Chiffre d'affaires"]
    sig["Part du CA"] = sig["Montant"] / ca if ca else np.nan
    if a.get("sig_avant"):
        sig["N-1"] = list(a["sig_avant"].values())
    return sig


def afficher_scenarios(a: dict, cas: pd.DataFrame) -> None:
    st.subheader("Scénarios")
    g, m, d = st.columns(3)
    baisse = g.slider("Baisse du CA", 0, 50, 0, 5, format="%d %%")
    variable = g.slider("Part de charges variables", 0, 100, 60, 5, format="%d %%")
    jours = m.slider("Retard de paiement des clients", 0, 60, 0, 5, format="%d jours")
    apport = d.number_input("Apport en capital (€)", 0, step=5000)
    etalement = d.number_input("Dettes court terme étalées (€)", 0, step=5000)
    apres = analyse.scenario(
        a["postes"], baisse / 100, variable / 100, jours, float(apport), float(etalement)
    )
    soucis = analyse.erreurs(apres)
    if soucis:
        st.warning("Scénario impossible à noter. " + " ".join(soucis))
        return
    # L'exercice de comparaison ne change pas : une baisse du CA dégrade aussi la croissance
    simule = analyse.preparer(
        apres, a["secteur"], a["age"], a.get("ca_precedent"), a.get("precedent")
    )
    lignes = []
    for nom, p, c in (("Aujourd'hui", a["postes"], cas), ("Scénario", apres, simule)):
        lignes.append(
            {
                "": nom,
                "Risque": pourcent(modeles.probabilites(c)["LightGBM"].iloc[0]),
                "Altman Z''": nombre(c["altman"].iloc[0], 2),
                "Conan-Holder": nombre(c["conan_holder"].iloc[0], 2),
                "Trésorerie": euros(p["tresorerie"]),
                "Capitaux propres": euros(p["capitaux_propres"]),
                "Résultat net": euros(p["resultat_net"]),
            }
        )
    st.table(pd.DataFrame(lignes).set_index(""))
    st.caption(
        "Impôt ignoré ; si la trésorerie ne suffit pas, la différence passe en découvert. Le modèle "
        "repère des ressemblances avec des défaillances passées : un risque qui baisse ici ne "
        "prouve pas que la mesure sauverait l'entreprise."
    )


def exporter(a: dict, cas: pd.DataFrame) -> bytes:
    un = cas.iloc[0]
    synthese = pd.DataFrame(
        [
            ("Risque estimé à 12 mois", modeles.probabilites(cas)["LightGBM"].iloc[0]),
            ("Altman Z''", un["altman"]),
            ("Zone Altman", ratios.zone_altman(un["altman"])),
            ("Conan-Holder", un["conan_holder"]),
            ("Zone Conan-Holder", ratios.zone_conan_holder(un["conan_holder"])),
            ("Secteur", a["secteur"]),
        ],
        columns=["Élément", "Valeur"],
    )
    x = modeles.preparation.appliquer(cas).iloc[0]
    effets = modeles.contributions(cas).iloc[0].sort_values(ascending=False)
    feuilles = {
        "Synthèse": synthese,
        "Facteurs": pd.DataFrame(
            {
                "Variable": [ratios.LIBELLES[n] for n in effets.index],
                "Valeur": [valeur(n, x[n]) for n in effets.index],
                "Effet sur le risque": effets.values,
            }
        ),
        "Postes": pd.DataFrame(
            {
                "Poste": [LIBELLES_POSTES[n] for n in analyse.POSTES],
                "Montant": [float(a["postes"][n]) for n in analyse.POSTES],
            }
        ),
    }
    if a.get("sig"):
        feuilles["SIG"] = tableau_sig(a)
        feuilles["Contrôles FEC"] = a["controles"]
    return analyse.classeur(feuilles)


def afficher_analyse(a: dict) -> None:
    if a.get("controles") is not None:
        st.subheader("Contrôles du FEC")
        st.dataframe(a["controles"], hide_index=True, width="stretch")
        for x in a["avis"]:
            st.warning(x)
        st.subheader("Soldes intermédiaires de gestion")
        sig = tableau_sig(a)
        for nom in ("Montant", "N-1"):
            if nom in sig:
                sig[nom] = sig[nom].map(euros)
        sig["Part du CA"] = sig["Part du CA"].map(pourcent)
        st.table(sig.set_index("Solde"))
    soucis = analyse.erreurs(a["postes"])
    if soucis:
        for x in soucis:
            st.error(x)
        return
    if a["postes"]["ca"] < CONFIG.ca_min:
        st.info("CA inférieur à 100 000 € : le modèle n'a pas été entraîné sur cette taille.")
    cas = analyse.preparer(
        a["postes"], a["secteur"], a["age"], a.get("ca_precedent"), a.get("precedent")
    )
    fiche(cas)
    afficher_scenarios(a, cas)
    st.download_button(
        "Télécharger l'analyse (Excel)",
        exporter(a, cas),
        "analyse.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


with analyser:
    source = st.radio("Source", ["Saisie", "Import d'un FEC"], horizontal=True, key="source")
    nouvelle = saisir() if source == "Saisie" else importer()
    if nouvelle:
        st.session_state["analyse"] = nouvelle | {"source": source}
    if st.session_state.get("analyse", {}).get("source") == source:
        afficher_analyse(st.session_state["analyse"])

with portefeuille:
    st.write(
        "Note une liste d'entreprises, par exemple des clients ou des fournisseurs. Une ligne par "
        "entreprise, 5 000 au maximum."
    )
    st.download_button(
        "Télécharger le modèle de fichier",
        analyse.modele_portefeuille({n: DEFAUTS | e for n, e in EXEMPLES.items()}),
        "portefeuille.csv",
        "text/csv",
    )
    depose = st.file_uploader("Fichier CSV", type=["csv"], key="liste")
    if depose:
        try:
            notes = analyse.noter_portefeuille(
                modeles, analyse.lire_portefeuille(depose.getvalue())
            )
        except (ValueError, pd.errors.ParserError) as e:
            st.error(f"Fichier illisible. {e}")
        else:
            ecartees = int(notes["Remarque"].ne("").sum())
            a, b, c = st.columns(3)
            a.metric("Entreprises notées", nombre(len(notes) - ecartees))
            b.metric("Lignes écartées", nombre(ecartees))
            if "Risque" in notes:
                c.metric("Défaillances attendues sur un an", nombre(notes["Risque"].sum(), 1))
            st.dataframe(
                notes,
                hide_index=True,
                width="stretch",
                column_config={
                    "Risque": st.column_config.NumberColumn(format="percent"),
                    "Altman Z''": st.column_config.NumberColumn(format="%.2f"),
                    "Conan-Holder": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            st.download_button(
                "Télécharger les notes (Excel)",
                analyse.classeur({"Portefeuille": notes}),
                "portefeuille_note.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )


def barres(x, y, horizontal: bool = False) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=x,
            y=y,
            orientation="h" if horizontal else "v",
            marker_color="#257de0",
            text=[pourcent(v, 2) for v in (x if horizontal else y)],
            textposition="outside",
            cliponaxis=False,
            hoverinfo="skip",
        )
    )
    axe = {"visible": False}
    figure.update_layout(
        height=420 if horizontal else 320,
        margin={"l": 0, "r": 50, "t": 20, "b": 0},
        bargap=0.35,
        xaxis=axe if horizontal else {"type": "category"},
        yaxis={"automargin": True} if horizontal else axe,
    )
    return figure


with panorama:
    annees = resultats["taux_par_annee"]
    st.subheader("Taux de défaillance par année de prédiction")
    st.plotly_chart(barres([str(a) for a in annees.index], annees["mean"]), width="stretch")
    st.caption(
        "Part des entreprises qui entrent en redressement ou en liquidation dans les 12 mois. "
        "Les aides Covid expliquent sans doute le creux de 2020 et 2021."
    )
    if "secteurs" in resultats:
        s = resultats["secteurs"].sort_values("taux")
        st.subheader("Par secteur")
        st.plotly_chart(barres(s["taux"], s.index.astype(str), horizontal=True), width="stretch")
        st.subheader("Ratios médians")
        medians = s.drop(columns=["taux"]).sort_index()
        for nom in medians.columns.drop("bilans"):
            medians[nom] = [valeur(nom, v) for v in medians[nom]]
        medians["bilans"] = medians["bilans"].map(nombre)
        medians.index = medians.index.astype(str)
        st.table(medians.rename(columns=ratios.LIBELLES | {"bilans": "Bilans"}))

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
