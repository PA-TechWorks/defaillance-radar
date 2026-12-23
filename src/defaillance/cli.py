"""Commandes : defaillance demo | collecter | verifier | entrainer | publier."""

import argparse
import shutil
from importlib.metadata import version
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from . import collecte, evaluation, fictif, jeu, postes, rapport
from .config import RACINE, Config, Dossiers, charger, dossiers
from .modeles import Modeles

MEDIANES_SECTEUR = ["marge_ebe", "marge_nette", "autonomie", "liquidite_generale", "bfr_jours"]
RATIOS_PROFIL = [
    "marge_ebe",
    "marge_nette",
    "autonomie",
    "tresorerie_ca",
    "poids_interets",
    "personnel_va",
    "croissance_ca",
    "liquidite_generale",
    "bfr_jours",
    "delai_fournisseurs",
]


def verifier(config: Config, d: Dossiers) -> None:
    """Contrôle que les fichiers téléchargés ont bien le format attendu."""
    con = duckdb.connect()
    schema = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(d.bilans)]).df()
    print(schema[["column_name", "column_type"]].to_string(index=False))
    attendues = {"siren", "date_cloture_exercice", "type_bilan", "liasse"}
    manquantes = attendues - set(schema["column_name"])
    if manquantes:
        raise SystemExit(f"Colonnes absentes du fichier des bilans : {sorted(manquantes)}")
    print("\nPart des bilans où chaque poste est renseigné et non nul :")
    for type_bilan, position in (("C", 0), ("S", 1)):
        mesures = ", ".join(
            f"AVG((({f[position]}) IS NOT NULL AND ({f[position]}) <> 0)::INT) AS {nom}"
            for nom, f in postes.POSTES.items()
        )
        # LIMIT et non SAMPLE : le fichier pèse plusieurs Go, un aperçu suffit
        ligne = con.execute(
            f"SELECT {mesures} FROM (SELECT liasse FROM read_parquet(?) "
            f"WHERE type_bilan = '{type_bilan}' AND date_cloture_exercice >= ? LIMIT 200000)",
            [str(d.bilans), config.cloture_min.date()],
        ).df()
        codes = con.execute(
            "SELECT code, COUNT(*) FROM (SELECT UNNEST(map_keys(liasse)) AS code FROM ("
            f"SELECT liasse FROM read_parquet(?) WHERE type_bilan = '{type_bilan}' LIMIT 20000)) "
            "GROUP BY code ORDER BY code",
            [str(d.bilans)],
        ).fetchall()
        print(f"\nCodes présents, type {type_bilan} : " + " ".join(c for c, _ in codes))
        print(f"\nType {type_bilan}\n{(ligne.T[0] * 100).round(1).to_string()}")
    con.close()


def entrainer(config: Config, d: Dossiers) -> dict:
    d.creer()
    df, etapes = jeu.construire(config, d)
    for nom, valeur in etapes.items():
        print(f"  {nom} : {rapport.nombre(valeur)}")

    blocs = {b: df[df["bloc"] == b] for b in ("apprentissage", "validation", "test")}
    for nom, bloc in blocs.items():
        positifs = int(bloc["defaillance"].sum())
        print(f"  {nom} : {len(bloc)} bilans, {positifs} défaillances")
        if positifs < 20 or positifs == len(bloc):
            raise SystemExit(
                f"Le bloc « {nom} » ne contient que {positifs} défaillances. Ajustez "
                "debut_validation et debut_test dans config.yaml selon les années disponibles."
            )

    modeles = Modeles(graine=config.graine).entrainer(blocs["apprentissage"], blocs["validation"])

    def scorer(bloc: pd.DataFrame) -> pd.DataFrame:
        return pd.concat(
            [
                (-bloc["altman"]).rename(evaluation.ALTMAN),
                (-bloc["conan_holder"]).rename(evaluation.CONAN),
                modeles.probabilites(bloc),
            ],
            axis=1,
        )

    valid, test = blocs["validation"], blocs["test"]
    y_valid, y = valid["defaillance"].to_numpy(), test["defaillance"].to_numpy()
    s_appr, s_valid, scores = scorer(blocs["apprentissage"]), scorer(valid), scorer(test)
    mesures = evaluation.tableau(y, scores, config)
    seuils = {n: evaluation.meilleur_seuil(y_valid, s_valid[n].to_numpy(), config) for n in s_valid}
    couts = {n: evaluation.cout(y, scores[n].to_numpy() >= s, config) for n, s in seuils.items()}
    couts["Aucune surveillance"] = evaluation.cout(y, np.zeros(len(y), bool), config)

    # Choix du modèle sur la validation, jamais sur le test
    probas = [n for n in s_valid if n not in evaluation.CLASSIQUES]
    retenu = max(
        probas,
        key=lambda n: evaluation.mesurer(y_valid, s_valid[n].to_numpy(), config.part_surveillee)[
            "PR-AUC"
        ],
    )
    importances = modeles.contributions(test).abs().mean().sort_values(ascending=False)
    vus = {n: evaluation.selection(scores[n].to_numpy(), config.part_surveillee) for n in scores}
    par_secteur = (
        test.assign(vu_altman=vus[evaluation.ALTMAN], vu_modele=vus[retenu])
        .query("defaillance == 1")
        .groupby("secteur", observed=True)
        .agg(
            defaillances=("siren", "size"),
            altman=("vu_altman", "mean"),
            modele=("vu_modele", "mean"),
        )
    )

    issue = np.where(test["defaillance"] == 1, "defaillantes", "autres")
    profil = test[RATIOS_PROFIL].groupby(issue).median().T
    ca = pd.cut(
        test["ca"],
        [0, 5e5, 2e6, 1e7, np.inf],
        labels=["moins de 500 k€", "500 k€ à 2 M€", "2 à 10 M€", "plus de 10 M€"],
    )
    par_taille = (
        test.assign(taille=ca, vu_altman=vus[evaluation.ALTMAN], vu_modele=vus[retenu])
        .query("defaillance == 1")
        .groupby("taille", observed=True)
        .agg(
            defaillances=("siren", "size"),
            altman=("vu_altman", "mean"),
            modele=("vu_modele", "mean"),
        )
    )

    connus = df[df["bloc"].isin(["validation", "test"])]
    groupes = connus.groupby("secteur", observed=True)
    secteurs = groupes[MEDIANES_SECTEUR].median()
    secteurs.insert(0, "taux", groupes["defaillance"].mean())
    secteurs.insert(0, "bilans", groupes.size())

    resultats = {
        "fictif": d.fictif,
        "etapes": etapes,
        "blocs": {
            n: {
                "bilans": len(b),
                "défaillances": int(b["defaillance"].sum()),
                "de": b["date_prediction"].min(),
                "à": b["date_prediction"].max(),
            }
            for n, b in blocs.items()
        },
        "mesures": mesures,
        "ecarts": evaluation.ecart_a_altman(y, scores, test["siren"], config),
        "psi": {n: evaluation.psi(s_appr[n].to_numpy(), scores[n].to_numpy()) for n in scores},
        "seuils": seuils,
        "couts": couts,
        "retenu": retenu,
        "importances": importances,
        "par_secteur": par_secteur,
        "par_taille": par_taille,
        "secteurs": secteurs[secteurs["bilans"] >= 1000],
        "profil": profil,
        "capture": {n: evaluation.capture(y, scores[n].to_numpy()) for n in scores},
        "calibration": evaluation.calibration(y, scores[retenu].to_numpy()),
        "taux_par_annee": df[df["issue_connue"]]
        .groupby(df["date_prediction"].dt.year)["defaillance"]
        .agg(["size", "mean"]),
    }

    # Dernier bilan de chaque entreprise, pour l'application
    derniers = df.sort_values("date_cloture").groupby("siren").tail(1).reset_index(drop=True)
    derniers = pd.concat([derniers, modeles.probabilites(derniers)], axis=1)
    resultats["distribution"] = np.quantile(derniers["LightGBM"], np.linspace(0, 1, 1001))
    joblib.dump(modeles, d.sorties / "modeles.joblib")
    joblib.dump(resultats, d.sorties / "resultats.joblib")
    derniers.to_parquet(d.sorties / "derniers_bilans.parquet")
    rapport.ecrire(resultats, config, d)
    print(f"\n{mesures.round(3).to_string()}\n\nRapport : {d.sorties / 'rapport.md'}")
    return resultats


def demo(config: Config, d: Dossiers, n: int = 12000) -> dict:
    fictif.generer(d, n=n, graine=config.graine)
    return entrainer(config, d)


def publier(config: Config, d: Dossiers, racine: Path = RACINE) -> None:
    """Copie dans le dépôt ce qui est diffusable : modèle et résultats agrégés, aucun bilan."""
    modele, docs = racine / "modele", racine / "docs"
    modele.mkdir(parents=True, exist_ok=True)
    (docs / "img").mkdir(parents=True, exist_ok=True)
    for nom in ("modeles.joblib", "resultats.joblib"):
        shutil.copy(d.sorties / nom, modele / nom)
    for nom in ("capture.png", "calibration.png"):
        shutil.copy(d.sorties / nom, docs / "img" / nom)
    texte = (d.sorties / "rapport.md").read_text(encoding="utf-8")
    for nom in ("capture.png", "calibration.png"):
        texte = texte.replace(f"]({nom})", f"](img/{nom})")
    (docs / "resultats.md").write_text(texte, encoding="utf-8")
    # Un modèle sérialisé se relit avec les versions qui l'ont produit
    figees = ("joblib", "lightgbm", "numpy", "pandas", "scikit-learn")
    lignes = ["-e ."] + [f"{p}=={version(p)}" for p in figees]
    (racine / "requirements.txt").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    print(f"Publié dans {modele}")


def main() -> None:
    parseur = argparse.ArgumentParser(prog="defaillance", description=__doc__)
    parseur.add_argument(
        "commande", choices=["demo", "collecter", "verifier", "entrainer", "publier"]
    )
    commande = parseur.parse_args().commande
    config = charger()
    d = dossiers(fictif=commande == "demo")
    actions = {
        "demo": demo,
        "collecter": collecte.collecter,
        "verifier": verifier,
        "entrainer": entrainer,
        "publier": publier,
    }
    actions[commande](config, d)


if __name__ == "__main__":
    main()
