"""Téléchargement des trois sources ouvertes (Licence Ouverte 2.0)."""

import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

from .config import Config, Dossiers

URL_BILANS = "https://www.data.gouv.fr/api/1/datasets/r/c4ac8f98-2c97-4417-9070-0cbb9de03875"
URL_SIRENE_CATALOGUE = (
    "https://www.data.gouv.fr/api/1/datasets/"
    "base-sirene-des-entreprises-et-de-leurs-etablissements-siren-siret/"
)
URL_BODACC = (
    "https://bodacc-datadila.opendatasoft.com/api/explore/v2.1/"
    "catalog/datasets/annonces-commerciales/exports/jsonl"
)


def _telecharger(url: str, cible: Path, params: dict | None = None, essais: int = 4) -> None:
    for essai in range(1, essais + 1):
        try:
            return _telecharger_une_fois(url, cible, params)
        except (requests.RequestException, OSError) as erreur:
            reponse = getattr(erreur, "response", None)
            definitif = reponse is not None and reponse.status_code in (400, 401, 403, 404)
            if definitif or essai == essais:
                raise
            print(f"  {cible.name} : {erreur}. Nouvel essai.")
            time.sleep(10 * essai)


def _telecharger_une_fois(url: str, cible: Path, params: dict | None) -> None:
    """Écrit d'abord dans un fichier .partiel : une coupure ne laisse pas de fichier tronqué."""
    if cible.exists():
        print(f"  déjà présent : {cible.name}")
        return
    partiel = cible.with_name(cible.name + ".partiel")
    with requests.get(url, params=params, stream=True, timeout=120) as reponse:
        reponse.raise_for_status()
        attendu = int(reponse.headers.get("Content-Length", 0))
        encode = "Content-Encoding" in reponse.headers
        recu = 0
        with partiel.open("wb") as fichier:
            for bloc in reponse.iter_content(1 << 20):
                fichier.write(bloc)
                recu += len(bloc)
    if attendu and not encode and recu != attendu:
        partiel.unlink()
        raise OSError(f"Téléchargement incomplet de {cible.name} : {recu} octets sur {attendu}")
    partiel.rename(cible)
    print(f"  {cible.name} : {recu / 1e6:.1f} Mo")


def _url_sirene() -> str:
    reponse = requests.get(URL_SIRENE_CATALOGUE, timeout=60)
    reponse.raise_for_status()
    for ressource in reponse.json()["resources"]:
        texte = f"{ressource.get('title', '')} {ressource.get('url', '')}".lower()
        if (
            "stockunitelegale" in texte.replace("_", "").replace(" ", "")
            and "historique" not in texte
            and "parquet" in f"{texte} {ressource.get('format', '')}".lower()
        ):
            return ressource["url"]
    raise LookupError(
        "Fichier StockUniteLegale (parquet) introuvable dans le catalogue data.gouv.fr"
    )


def _sans_donnees_personnelles(ligne: dict) -> dict:
    """Ne garde que le SIREN, la date et la nature du jugement.

    Le texte complet du jugement cite des personnes (dirigeants, mandataires) :
    on n'en a pas besoin, on ne le stocke donc pas.
    """
    jugement = ligne.get("jugement") or {}
    if isinstance(jugement, str):
        try:
            jugement = json.loads(jugement)
        except json.JSONDecodeError:
            jugement = {}
    if not isinstance(jugement, dict):
        jugement = {}
    registre = ligne.get("registre") or ""
    if isinstance(registre, list):
        registre = " , ".join(map(str, registre))
    siren = re.search(r"\d{9}", re.sub(r"(?<=\d)[ \u00a0](?=\d)", "", registre))
    return {
        "siren": siren.group() if siren else None,
        "date_parution": ligne.get("dateparution"),
        "date_jugement": jugement.get("date"),
        "nature": jugement.get("nature"),
        "type_avis": ligne.get("typeavis"),
    }


def _bodacc(config: Config, d: Dossiers) -> None:
    """Un fichier par mois : la collecte peut être interrompue puis reprise."""
    fin = pd.Timestamp.today().to_period("M")
    for mois in pd.period_range(config.debut_bodacc, fin, freq="M"):
        cible = d.bodacc / f"{mois}.parquet"
        if cible.exists() and mois != fin:
            continue
        brut = d.bodacc / f"{mois}.jsonl"
        brut.unlink(missing_ok=True)
        filtre = (
            f"familleavis='collective' AND dateparution >= date'{mois.start_time:%Y-%m-%d}' "
            f"AND dateparution < date'{(mois + 1).start_time:%Y-%m-%d}'"
        )
        champs = "dateparution,typeavis,registre,jugement"
        _telecharger(URL_BODACC, brut, {"where": filtre, "select": champs})
        with brut.open(encoding="utf-8") as f:
            lignes = [_sans_donnees_personnelles(json.loads(x)) for x in f if x.strip()]
        brut.unlink()
        colonnes = ["siren", "date_parution", "date_jugement", "nature", "type_avis"]
        pd.DataFrame(lignes, columns=colonnes).astype("string").to_parquet(cible)


def collecter(config: Config, d: Dossiers) -> None:
    d.creer()
    print("Bilans INPI (environ 2,6 Go)")
    _telecharger(URL_BILANS, d.bilans)
    print("Répertoire SIRENE")
    if not d.sirene.exists():
        _telecharger(_url_sirene(), d.sirene)
    print("Procédures collectives BODACC")
    _bodacc(config, d)
