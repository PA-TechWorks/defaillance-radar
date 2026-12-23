"""Rapport de résultats en Markdown, avec deux graphiques."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .config import Config, Dossiers
from .evaluation import ALTMAN, CONAN
from .ratios import LIBELLES

COULEURS = {
    "LightGBM": "#257de0",
    "Régression logistique": "#f47230",
    "Altman recalé": "#00b894",
    ALTMAN: "#f2a600",
    CONAN: "#ee7fac",
}


def nombre(x: float, decimales: int = 0) -> str:
    x = round(x, decimales) + 0.0  # évite « -0 »
    return f"{x:,.{decimales}f}".replace(",", " ").replace(".", ",")


def pourcent(x: float, decimales: int = 1) -> str:
    return "–" if pd.isna(x) else f"{nombre(100 * x, decimales)} %"


def _ratio(nom: str, x: float) -> str:
    if nom in ("bfr_jours", "delai_fournisseurs"):
        return nombre(x)
    return nombre(x, 2) if nom == "liquidite_generale" else pourcent(x)


def _table(entetes: list[str], lignes: list[list[str]]) -> str:
    sep = ["---"] + ["---:"] * (len(entetes) - 1)
    return "\n".join("| " + " | ".join(x) + " |" for x in [entetes, sep, *lignes])


def _style(ax, titre: str) -> None:
    ax.set_title(titre, loc="left", fontsize=12, color="#191919", pad=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.tick_params(colors="#666666", length=0)
    ax.set_axisbelow(True)


def _graphiques(r: dict, config: Config, d: Dossiers) -> None:
    mention = " (données fictives)" if r["fictif"] else ""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    for nom, courbe in r["capture"].items():
        ax.plot(courbe["part"], courbe["rappel"], color=COULEURS[nom], linewidth=2, label=nom)
    ax.plot([0, 1], [0, 1], color="#9c9c9c", linewidth=1, linestyle=(0, (4, 4)), label="Au hasard")
    ax.axvline(config.part_surveillee, color="#9c9c9c", linewidth=1)
    ax.text(
        config.part_surveillee + 0.01,
        0.02,
        f"{config.part_surveillee:.0%} surveillés".replace("%", " %"),
        color="#666666",
        fontsize=9,
    )
    _style(ax, f"Part des défaillances retrouvées{mention}")
    ax.set(xlim=(0, 1), ylim=(0, 1.01))
    ax.set_xlabel(
        "Part des entreprises surveillées, de la plus à la moins risquée", color="#666666"
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(d.sorties / "capture.png")
    plt.close(fig)

    c = r["calibration"]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    haut = max(c["prevu"].max(), c["observe"].max()) * 1.1
    ax.plot([0, haut], [0, haut], color="#9c9c9c", linewidth=1, linestyle=(0, (4, 4)))
    ax.plot(c["prevu"], c["observe"], color=COULEURS[r["retenu"]], marker="o", linewidth=2)
    _style(ax, f"Risque prévu et risque observé, {r['retenu']}{mention}")
    ax.set(xlim=(0, haut), ylim=(0, haut))
    ax.set_xlabel("Risque moyen prévu, par dixième d'entreprises", color="#666666")
    ax.set_ylabel("Défaillances observées", color="#666666")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.tight_layout()
    fig.savefig(d.sorties / "calibration.png")
    plt.close(fig)


def _conclusion(r: dict) -> str:
    nom, ecart = r["retenu"], r["ecarts"].loc[r["retenu"]]
    if ecart["bas"] > 0:
        return f"**{nom} fait mieux qu'Altman**, et l'écart dépasse la marge d'erreur."
    if ecart["haut"] < 0:
        return f"**{nom} fait moins bien qu'Altman** sur la période de test."
    return f"**{nom} et Altman ne sont pas départagés** : l'écart reste dans la marge d'erreur."


def ecrire(r: dict, config: Config, d: Dossiers) -> None:
    _graphiques(r, config, d)
    m, part = r["mesures"], pourcent(config.part_surveillee, 0)
    bandeau = (
        "> **Données fictives.** Ces chiffres montrent que la chaîne fonctionne. Ils ne disent "
        "rien des vraies entreprises et ne doivent pas être cités.\n\n"
        if r["fictif"]
        else ""
    )
    mesures = _table(
        ["Modèle", "PR-AUC", "Gini", "KS", f"Rappel à {part}", f"Précision à {part}", "Brier"],
        [
            [
                n,
                nombre(x["PR-AUC"], 3),
                nombre(x["Gini"], 3),
                nombre(x["KS"], 3),
                pourcent(x["Rappel"]),
                pourcent(x["Précision"]),
                "–" if pd.isna(x["Brier"]) else nombre(x["Brier"], 4),
            ]
            for n, x in m.iterrows()
        ],
    )
    ecarts = _table(
        ["Modèle", "Écart de PR-AUC avec Altman (intervalle à 95 %)"],
        [[n, f"{x['bas']:+.3f} à {x['haut']:+.3f}".replace(".", ",")]
         for n, x in r["ecarts"].iterrows()],
    )  # fmt: skip
    blocs = _table(
        ["Bloc", "Bilans", "Défaillances", "Prédictions du", "au"],
        [
            [
                n,
                nombre(x["bilans"]),
                nombre(x["défaillances"]),
                f"{x['de']:%d/%m/%Y}",
                f"{x['à']:%d/%m/%Y}",
            ]
            for n, x in r["blocs"].items()
        ],
    )
    psi = _table(["Score", "PSI"], [[n, nombre(x, 3)] for n, x in r["psi"].items()])
    couts = _table(
        ["Stratégie", "Coût moyen par entreprise"],
        [[n, nombre(x, 3)] for n, x in sorted(r["couts"].items(), key=lambda t: t[1])],
    )
    annees = _table(
        ["Année de prédiction", "Bilans", "Taux de défaillance"],
        [[str(a), nombre(x["size"]), pourcent(x["mean"], 2)]
         for a, x in r["taux_par_annee"].iterrows()],
    )  # fmt: skip
    secteurs = _table(
        ["Secteur", "Défaillances", "Vues par Altman", f"Vues par {r['retenu']}"],
        [
            [str(s), nombre(x["defaillances"]), pourcent(x["altman"], 0), pourcent(x["modele"], 0)]
            for s, x in r["par_secteur"].sort_values("defaillances", ascending=False).iterrows()
        ],
    )
    tailles = _table(
        ["Chiffre d'affaires", "Défaillances", "Vues par Altman", f"Vues par {r['retenu']}"],
        [
            [str(s), nombre(x["defaillances"]), pourcent(x["altman"], 0), pourcent(x["modele"], 0)]
            for s, x in r["par_taille"].iterrows()
        ],
    )
    profil = _table(
        ["Ratio (médiane)", "Défaillantes", "Autres"],
        [
            [LIBELLES[n], _ratio(n, x["defaillantes"]), _ratio(n, x["autres"])]
            for n, x in r["profil"].iterrows()
        ],
    )
    poids = _table(
        ["Variable", "Part de l'effet total"],
        [
            [LIBELLES[n], pourcent(x / r["importances"].sum(), 0)]
            for n, x in r["importances"].head(10).items()
        ],
    )
    etapes = _table(["Étape", "Nombre"], [[n, nombre(v)] for n, v in r["etapes"].items()])
    texte = f"""# Résultats

{bandeau}{_conclusion(r)}

Question posée : l'entreprise entre-t-elle en redressement ou en liquidation judiciaire dans les
{config.horizon_mois} mois qui suivent la date où ses comptes sont supposés publics
(clôture + {config.delai_publication_mois} mois) ?

## Comparaison sur le bloc de test

{mesures}

« Rappel à {part} » : part des défaillances retrouvées en ne surveillant que les {part}
d'entreprises jugées les plus risquées.

{ecarts}

![Défaillances retrouvées](capture.png)

## À quoi ressemblent les défaillantes

{profil}

Comptes connus au moment de la prédiction, donc antérieurs à la procédure.

## Ce que regarde LightGBM

{poids}

## Coût métier

Hypothèse : une défaillance ratée coûte autant que {nombre(config.cout_defaillance_ratee)} fausses
alertes. Les seuils d'alerte sont choisis sur la validation.

{couts}

## Fiabilité des probabilités

![Calibration](calibration.png)

## Stabilité entre apprentissage et test

{psi}

Repères usuels : stable sous 0,10, à surveiller jusqu'à 0,25, dérive au-delà.

## Par secteur

{secteurs}

## Par taille

{tailles}

Les lignes avec peu de défaillances donnent des pourcentages très instables.

## Données

{blocs}

{annees}

{etapes}
"""
    (d.sorties / "rapport.md").write_text(texte, encoding="utf-8")
