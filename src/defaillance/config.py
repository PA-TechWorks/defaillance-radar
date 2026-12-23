"""Lecture de config.yaml et emplacement des fichiers."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

RACINE = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    nom_projet: str
    horizon_mois: int
    delai_publication_mois: int
    cloture_min: pd.Timestamp
    cloture_max: pd.Timestamp
    ca_min: float
    naf_exclus: tuple
    debut_validation: pd.Timestamp
    debut_test: pd.Timestamp
    debut_bodacc: pd.Timestamp
    marge_publication_bodacc_jours: int
    part_surveillee: float
    cout_defaillance_ratee: float
    bootstrap: int
    graine: int


def charger(chemin: Path = RACINE / "config.yaml") -> Config:
    brut = yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))
    for cle in ("cloture_min", "cloture_max", "debut_validation", "debut_test", "debut_bodacc"):
        brut[cle] = pd.Timestamp(brut[cle])
    brut["naf_exclus"] = tuple(brut["naf_exclus"])
    return Config(**brut)


@dataclass(frozen=True)
class Dossiers:
    """Les données réelles et fictives vivent dans des dossiers séparés."""

    donnees: Path
    sorties: Path
    fictif: bool

    @property
    def bilans(self) -> Path:
        return self.donnees / "bilans.parquet"

    @property
    def bodacc(self) -> Path:
        return self.donnees / "bodacc"

    @property
    def sirene(self) -> Path:
        return self.donnees / "sirene.parquet"

    def creer(self) -> "Dossiers":
        self.bodacc.mkdir(parents=True, exist_ok=True)
        self.sorties.mkdir(parents=True, exist_ok=True)
        return self


def dossiers(fictif: bool, racine: Path = RACINE) -> Dossiers:
    nom = "fictif" if fictif else "reel"
    return Dossiers(racine / "donnees" / nom, racine / "sorties" / nom, fictif)
