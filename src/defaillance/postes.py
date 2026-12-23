"""De la liasse fiscale aux postes comptables utiles.

Type C : réel normal (2050 à 2053). Type S : simplifié (2033).
Une case vide vaut zéro, sauf pour les totaux : sans total, le bilan est rejeté.
"""

import duckdb
import pandas as pd

from .config import Config, Dossiers

ABSENT = 2147483647  # valeur utilisée dans le fichier source pour « poste absent »


def _v(code: str) -> str:
    valeur = f"NULLIF(liasse['{code}'], {ABSENT})::DOUBLE"
    # Les codes du 2033 ont perdu leur zéro de tête dans le fichier source (096 devient 96)
    if code.startswith("0"):
        court = f"NULLIF(liasse['{code.lstrip('0')}'], {ABSENT})::DOUBLE"
        return f"COALESCE({valeur}, {court})"
    return valeur


def _z(code: str) -> str:
    return f"COALESCE({_v(code)}, 0)"


def _somme(*codes: str) -> str:
    return "(" + " + ".join(_z(c) for c in codes) + ")"


# poste : (réel normal, simplifié)
POSTES = {
    # Bilan : l'actif est pris en net, c'est-à-dire brut moins amortissements et dépréciations
    "total_actif": (
        f"COALESCE({_v('EE')}, {_v('CO')} - {_z('1A')})",
        f"COALESCE({_v('180')}, {_v('110')} - {_z('112')})",
    ),
    "actif_circulant": (f"{_v('CJ')} - {_z('CK')}", f"{_v('096')} - {_z('098')}"),
    "stocks": (_somme("BL", "BN", "BP", "BR", "BT"), _somme("050", "060")),
    "clients": (_z("BX"), _z("068")),
    "autres_creances": (_z("BZ"), _z("072")),
    "tresorerie": (_somme("CD", "CF"), _somme("080", "084", "088")),
    "capital": (_z("DA"), _z("120")),
    "capitaux_propres": (_v("DL"), _v("142")),
    "reserves_report": (
        _somme("DD", "DE", "DF", "DG", "DH"),
        _somme("126", "130", "132", "134"),
    ),
    "dettes": (_v("EC"), _v("176")),
    # Sans le renvoi « dont à moins / plus d'un an », on assimile les emprunts au long terme
    "dettes_court_terme": (
        f"COALESCE({_v('EG')}, {_v('EC')} - {_somme('DS', 'DT', 'DU', 'DV')} + {_z('EH')})",
        f"{_v('176')} - COALESCE({_v('195')}, {_z('156')})",
    ),
    "fournisseurs": (_z("DX"), _z("166")),
    "autres_dettes_exploitation": (_somme("DY", "EA"), _z("172")),
    # Compte de résultat
    "ca": (f"COALESCE({_v('FL')}, {_v('FJ')} + {_z('FK')})", _somme("210", "214", "218")),
    "resultat_exploitation": (_v("GG"), _v("270")),
    "dotations": (_somme("GA", "GB", "GC", "GD"), _somme("254", "256")),
    "autres_charges": (_z("GE"), _z("262")),
    "charges_personnel": (_somme("FY", "FZ"), _somme("250", "252")),
    "impots_taxes": (_z("FX"), _z("244")),
    "subventions": (_z("FO"), _z("226")),
    # En simplifié, la case 230 regroupe les reprises et les autres produits
    "reprises_autres_produits": (_somme("FP", "FQ"), _z("230")),
    "charges_financieres": (_z("GR"), _z("294")),
    "resultat_net": (
        f"COALESCE({_v('HN')}, {_v('DI')})",
        f"COALESCE({_v('310')}, {_v('136')})",
    ),
}

OBLIGATOIRES = (
    "total_actif",
    "actif_circulant",
    "capitaux_propres",
    "dettes",
    "resultat_exploitation",
    "resultat_net",
)


def extraire(config: Config, d: Dossiers) -> tuple[pd.DataFrame, dict]:
    """Renvoie un bilan par entreprise et par clôture, avec le décompte des rejets."""
    colonnes = ",\n".join(
        f"CASE type_bilan WHEN 'C' THEN {c} ELSE {s} END AS {nom}" for nom, (c, s) in POSTES.items()
    )
    presents = " AND ".join(f"{nom} IS NOT NULL" for nom in OBLIGATOIRES)
    coherents = """
        total_actif > 0
        AND actif_circulant BETWEEN 0 AND total_actif * 1.02
        AND dettes >= 0
        AND dettes_court_terme BETWEEN 0 AND dettes * 1.02
        AND capitaux_propres + dettes <= total_actif * 1.02
    """
    con = duckdb.connect()
    con.execute(
        f"""
        CREATE TEMP TABLE postes AS
        SELECT siren, date_cloture_exercice::DATE AS date_cloture, type_bilan, {colonnes}
        FROM read_parquet(?)
        WHERE type_bilan IN ('C', 'S') AND date_cloture_exercice BETWEEN ? AND ?
        """,
        [str(d.bilans), config.cloture_min.date(), config.cloture_max.date()],
    )
    compte = con.execute(
        f"""
        SELECT COUNT(*),
               COUNT(*) FILTER ({presents}),
               COUNT(*) FILTER ({presents} AND {coherents}),
               COUNT(*) FILTER ({presents} AND {coherents} AND ca >= ?)
        FROM postes
        """,
        [config.ca_min],
    ).fetchone()
    df = con.execute(
        f"""
        SELECT * FROM postes
        WHERE {presents} AND {coherents} AND ca >= ?
        QUALIFY ROW_NUMBER() OVER (PARTITION BY siren, date_cloture ORDER BY type_bilan) = 1
        ORDER BY siren, date_cloture
        """,
        [config.ca_min],
    ).df()
    con.close()
    df["date_cloture"] = pd.to_datetime(df["date_cloture"])
    etapes = {
        "bilans lus": compte[0],
        "avec les totaux nécessaires": compte[1],
        "comptablement cohérents": compte[2],
        "au-dessus du CA minimum": compte[3],
        "après dédoublonnage": len(df),
    }
    return df, etapes
