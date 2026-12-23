"""Assemblage du jeu de données et découpage dans le temps."""

import duckdb
import pandas as pd

from . import cible, postes, ratios
from .config import Config, Dossiers

SECTIONS = [
    (1, 3, "Agriculture"),
    (5, 9, "Industries extractives"),
    (10, 33, "Industrie manufacturière"),
    (35, 39, "Énergie, eau, déchets"),
    (41, 43, "Construction"),
    (45, 47, "Commerce"),
    (49, 53, "Transports"),
    (55, 56, "Hébergement-restauration"),
    (58, 63, "Information-communication"),
    (64, 66, "Finance"),
    (68, 68, "Immobilier"),
    (69, 82, "Services aux entreprises"),
    (84, 88, "Enseignement-santé"),
    (90, 99, "Autres services"),
]
SECTEURS = [nom for _, _, nom in SECTIONS] + ["Inconnu"]


def secteur(naf: str | None) -> str:
    chiffres = str(naf or "").replace(".", "")[:2]
    if chiffres.isdigit():
        for debut, fin, nom in SECTIONS:
            if debut <= int(chiffres) <= fin:
                return nom
    return "Inconnu"


def _lire_sirene(d: Dossiers, sirens: pd.Series) -> pd.DataFrame:
    """Seules la date de création et l'activité sont lues.

    L'effectif et l'état administratif sont ceux d'aujourd'hui : les utiliser ferait
    fuiter l'issue (une société liquidée y est « cessée »).
    """
    con = duckdb.connect()
    con.register("voulus", pd.DataFrame({"siren": sirens.unique()}))
    df = con.execute(
        """
        SELECT s.siren,
               ANY_VALUE(TRY_CAST(s.dateCreationUniteLegale AS DATE)) AS date_creation,
               ANY_VALUE(REPLACE(s.activitePrincipaleUniteLegale, '.', '')) AS naf
        FROM read_parquet(?) s JOIN voulus USING (siren) GROUP BY s.siren
        """,
        [str(d.sirene)],
    ).df()
    con.close()
    df["date_creation"] = pd.to_datetime(df["date_creation"], errors="coerce")
    return df


def construire(config: Config, d: Dossiers) -> tuple[pd.DataFrame, dict]:
    bilans, etapes = postes.extraire(config, d)
    df = ratios.evolutions(ratios.calculer(bilans))

    sirene = _lire_sirene(d, df["siren"])
    df = df.merge(sirene, on="siren", how="left", validate="many_to_one")
    exclus = df["naf"].fillna("").str.startswith(config.naf_exclus)
    df = df[~exclus].copy()
    etapes["écartés par secteur (finance, holdings)"] = int(exclus.sum())
    age = (df["date_cloture"] - df["date_creation"]).dt.days / 365.25
    df["age"] = age.where(age >= 0)
    df["secteur"] = pd.Categorical(df["naf"].map(secteur), categories=SECTEURS)

    etapes["dont régime simplifié"] = int((df["type_bilan"] == "S").sum())

    procedures, fin = cible.lire_procedures(d)
    df, suite = cible.etiqueter(df, procedures, fin, config)
    etapes |= suite
    df["bloc"] = decouper(df, config)
    etapes["observations retenues"] = len(df)
    return df, etapes


def decouper(df: pd.DataFrame, config: Config) -> pd.Series:
    """Apprentissage, validation, test : toujours dans l'ordre du temps.

    Une observation dont l'horizon déborde sur le bloc suivant est mise de côté
    (« tampon ») : son issue n'aurait pas été connue au moment d'entraîner.
    """
    bloc = pd.Series("tampon", index=df.index)
    prediction, fin = df["date_prediction"], df["fin_horizon"]
    bloc[fin <= config.debut_validation] = "apprentissage"
    bloc[(prediction >= config.debut_validation) & (fin <= config.debut_test)] = "validation"
    bloc[prediction >= config.debut_test] = "test"
    bloc[~df["issue_connue"]] = "a_scorer"
    return bloc
