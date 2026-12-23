"""Données fictives, au même format que les vraies sources.

Pour les tests et la démo uniquement : les performances obtenues dessus dépendent
des règles écrites ici.
"""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import Dossiers

NAFS = ["1071C", "4120A", "4399C", "4711B", "4941A", "5610A", "6201Z", "7022Z", "8121Z", "9602A"]
RISQUE_NAF = np.array([0.1, 0.4, 0.5, 0.0, 0.3, 0.6, -0.3, -0.4, 0.1, 0.2])
ANNEES = range(2015, 2026)
FIN_BODACC = pd.Timestamp("2026-11-30")


def sirens_fictifs(n: int, rng: np.random.Generator) -> np.ndarray:
    """Des numéros à la clé de contrôle volontairement fausse : aucun ne peut exister."""
    base = rng.choice(np.arange(10_000_000, 99_999_999), size=n, replace=False)
    chiffres = np.array([[int(c) for c in str(b)] for b in base])
    double = chiffres[:, 1::2] * 2
    somme = chiffres[:, 0::2].sum(1) + (double - 9 * (double > 9)).sum(1)
    cle_fausse = ((10 - somme % 10) % 10 + 1) % 10
    return np.array([f"{b}{c}" for b, c in zip(base, cle_fausse, strict=True)])


def generer(d: Dossiers, n: int = 12000, graine: int = 42) -> None:
    rng = np.random.default_rng(graine)
    d.creer()
    siren = sirens_fictifs(n, rng)
    naf = rng.integers(0, len(NAFS), n)
    creation = pd.Timestamp("1985-01-01") + pd.to_timedelta(
        (rng.beta(3, 1.3, n) * 29 * 365).astype(int), unit="D"
    )
    simplifie = rng.random(n) < 0.35
    ca = 10 ** rng.normal(5.9, 0.5, n)
    rotation = np.exp(rng.normal(0.4, 0.35, n))
    capital = np.round(ca / rotation * rng.uniform(0.02, 0.12, n))
    propres = ca / rotation * rng.normal(0.35, 0.15, n)
    sante = rng.normal(0, 1, n)
    vivante = np.ones(n, bool)
    bilans, avis = [], []

    for annee in ANNEES:
        sante = 0.8 * sante + rng.normal(0, 0.6, n)
        ca = ca * np.exp(0.02 + 0.05 * sante + rng.normal(0, 0.08, n))
        actif = ca / rotation
        dotations = 0.03 * ca
        exploitation = ca * (0.035 + 0.045 * sante + rng.normal(0, 0.02, n)) - 0.2 * dotations
        interets = 0.03 * np.maximum(actif - propres, 0) * 0.5
        net = exploitation - interets
        net = np.where(net > 0, net * 0.75, net)
        propres = propres + net - np.where(net > 0, net * 0.4, 0)
        propres = np.minimum(propres, 0.9 * actif)
        dettes = actif - propres
        emprunts = dettes * rng.uniform(0.15, 0.45, n)
        court = dettes - emprunts * 0.8
        circulant = actif * np.clip(0.55 + 0.07 * sante + rng.normal(0, 0.1, n), 0.1, 0.95)
        tresorerie = circulant * np.clip(0.25 + 0.1 * sante + rng.normal(0, 0.08, n), 0.01, 0.8)
        reste = circulant - tresorerie
        hors_emprunts = dettes - emprunts
        cloture = pd.Timestamp(f"{annee}-12-31")

        v = {
            "actif": actif, "circulant": circulant, "tresorerie": tresorerie,
            "stocks": reste * 0.35, "clients": reste * 0.5, "creances": reste * 0.15,
            "capital": capital, "propres": propres, "reserves": propres - capital - net,
            "net": net, "dettes": dettes, "court": court, "emprunts": emprunts,
            "fournisseurs": hors_emprunts * 0.55, "autres_dettes": hors_emprunts * 0.45,
            "ca": ca, "exploitation": exploitation, "dotations": dotations, "interets": interets,
        }  # fmt: skip
        depose = vivante & (creation <= cloture) & (rng.random(n) > 0.08)
        bilans.append((cloture, {k: x[depose] for k, x in v.items()}, siren[depose],
                       simplifie[depose]))  # fmt: skip

        # Risque dans les 20 mois qui suivent la clôture ; aides Covid en 2020 et 2021
        score = -4.6 - 0.9 * sante - 2.2 * (propres / actif) - 3 * (tresorerie / ca)
        score += RISQUE_NAF[naf] + 0.7 * (propres < capital / 2) - 0.9 * (annee in (2019, 2020))
        chute = vivante & (rng.random(n) < 1 / (1 + np.exp(-score)))
        jours = pd.to_timedelta(rng.integers(30, 610, n), unit="D")
        for i in np.flatnonzero(chute):
            nature = rng.choice(
                [
                    "Jugement d'ouverture de liquidation judiciaire",
                    "Jugement d'ouverture d'une procédure de redressement judiciaire",
                    "Jugement d'ouverture d'une procédure de sauvegarde",
                ],
                p=[0.68, 0.28, 0.04],
            )
            avis.append((siren[i], cloture + jours[i], nature))
        vivante &= ~chute

    _ecrire_bilans(d, bilans)
    _ecrire_bodacc(d, avis, rng)
    pd.DataFrame(
        {
            "siren": siren,
            "dateCreationUniteLegale": creation.strftime("%Y-%m-%d"),
            "activitePrincipaleUniteLegale": [f"{NAFS[i][:2]}.{NAFS[i][2:]}" for i in naf],
        }
    ).to_parquet(d.sirene)


def _ecrire_bilans(d: Dossiers, bilans: list) -> None:
    schema = pa.schema(
        [
            ("siren", pa.string()),
            ("date_cloture_exercice", pa.date32()),
            ("type_bilan", pa.string()),
            ("confidentiality", pa.string()),
            ("liasse", pa.map_(pa.string(), pa.int32())),
        ]
    )
    with pq.ParquetWriter(d.bilans, schema) as sortie:
        for cloture, v, siren, simplifie in bilans:
            for simple in (False, True):
                m = simplifie == simple
                codes = _codes({k: x[m] for k, x in v.items()}, simple)
                n, k = int(m.sum()), len(codes)
                valeurs = np.column_stack(list(codes.values())).round().astype(np.int32)
                liasse = pa.MapArray.from_arrays(
                    pa.array(np.arange(0, (n + 1) * k, k), pa.int32()),
                    pa.array(list(codes) * n, pa.string()),
                    pa.array(valeurs.ravel(), pa.int32()),
                )
                colonnes = [
                    pa.array(siren[m], pa.string()),
                    pa.array([cloture.date()] * n, pa.date32()),
                    pa.array(["S" if simple else "C"] * n),
                    pa.array(["Public"] * n),
                    liasse,
                ]
                sortie.write_table(pa.Table.from_arrays(colonnes, schema=schema))


def _codes(v: dict, simple: bool) -> dict:
    amorti = 0.1 * v["actif"]
    if simple:
        return {
            "110": v["actif"] + amorti, "112": amorti, "096": v["circulant"],
            "060": v["stocks"], "068": v["clients"], "072": v["creances"],
            "084": v["tresorerie"], "120": v["capital"], "132": v["reserves"],
            "136": v["net"], "142": v["propres"], "156": v["emprunts"],
            "166": v["fournisseurs"], "172": v["autres_dettes"], "176": v["dettes"],
            "180": v["actif"], "195": v["dettes"] - v["court"], "218": v["ca"],
            "254": v["dotations"], "244": 0.015 * v["ca"], "250": 0.2 * v["ca"], "252": 0.08 * v["ca"], "270": v["exploitation"], "294": v["interets"],
            "310": v["net"],
        }  # fmt: skip
    return {
        "CO": v["actif"] + amorti, "1A": amorti, "CJ": v["circulant"],
        "BT": v["stocks"], "BX": v["clients"], "BZ": v["creances"], "CF": v["tresorerie"],
        "DA": v["capital"], "DG": v["reserves"], "DI": v["net"], "DL": v["propres"],
        "DU": v["emprunts"], "DX": v["fournisseurs"], "DY": v["autres_dettes"], "FX": 0.015 * v["ca"], "FY": 0.2 * v["ca"], "FZ": 0.08 * v["ca"],
        "EC": v["dettes"], "EE": v["actif"], "EG": v["court"], "FL": v["ca"],
        "GA": v["dotations"], "GG": v["exploitation"], "GR": v["interets"], "HN": v["net"],
    }  # fmt: skip


def _ecrire_bodacc(d: Dossiers, avis: list, rng: np.random.Generator) -> None:
    p = pd.DataFrame(avis, columns=["siren", "date", "nature"])
    # Bruit réaliste : des avis qui ne sont pas des ouvertures
    suites = p.sample(frac=0.5, random_state=1).assign(
        date=lambda x: x["date"] + pd.Timedelta(days=300),
        nature="Jugement de clôture pour insuffisance d'actif",
    )
    p = pd.concat([p, suites], ignore_index=True)
    parution = p["date"] + pd.to_timedelta(rng.integers(5, 30, len(p)), unit="D")
    p["date_parution"] = parution.dt.strftime("%Y-%m-%d")
    p["date_jugement"] = p["date"].dt.strftime("%Y-%m-%d")
    p["type_avis"] = "annonce"
    p = p[parution <= FIN_BODACC]
    p = p[["siren", "date_parution", "date_jugement", "nature", "type_avis"]]
    p.to_parquet(d.bodacc / "tout.parquet", index=False)
