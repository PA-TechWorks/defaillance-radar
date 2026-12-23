"""Mesures sur le bloc de test."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from .config import Config

ALTMAN = "Altman Z'' (d'origine)"
CONAN = "Conan-Holder"
CLASSIQUES = (ALTMAN, CONAN)


def selection(score: np.ndarray, part: float) -> np.ndarray:
    """Masque des entreprises les plus risquées, en nombre exactement égal à la part voulue."""
    combien = max(1, round(len(score) * part))
    masque = np.zeros(len(score), bool)
    masque[np.argsort(-np.asarray(score), kind="stable")[:combien]] = True
    return masque


def mesurer(y: np.ndarray, score: np.ndarray, part: float) -> dict:
    vus = selection(score, part)
    precision = y[vus].mean()
    fpr, tpr, _ = roc_curve(y, score)
    return {
        "PR-AUC": average_precision_score(y, score),
        "Gini": 2 * roc_auc_score(y, score) - 1,
        "KS": (tpr - fpr).max(),
        "Rappel": y[vus].sum() / y.sum(),
        "Précision": precision,
        "Gain sur le hasard": precision / y.mean(),
    }


def tableau(y: np.ndarray, scores: pd.DataFrame, config: Config) -> pd.DataFrame:
    lignes = {}
    for nom in scores:
        s = scores[nom].to_numpy()
        lignes[nom] = mesurer(y, s, config.part_surveillee)
        lignes[nom]["Brier"] = np.nan if nom in CLASSIQUES else brier_score_loss(y, s)
    return pd.DataFrame(lignes).T


def ecart_a_altman(
    y: np.ndarray, scores: pd.DataFrame, siren: pd.Series, config: Config
) -> pd.DataFrame:
    """Intervalle à 95 % de l'écart de PR-AUC (bootstrap par entreprise, pas par bilan)."""
    rng = np.random.default_rng(config.graine)
    codes, uniques = pd.factorize(siren)
    ecarts = {nom: [] for nom in scores if nom != ALTMAN}
    for _ in range(config.bootstrap):
        poids = np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))
        w = poids[codes]
        if (w * y).sum() == 0:
            continue
        reference = average_precision_score(y, scores[ALTMAN], sample_weight=w)
        for nom in ecarts:
            ecarts[nom].append(average_precision_score(y, scores[nom], sample_weight=w) - reference)
    return pd.DataFrame(
        {
            n: {"bas": np.quantile(e, 0.025), "haut": np.quantile(e, 0.975)}
            for n, e in ecarts.items()
        }
    ).T


def psi(reference: np.ndarray, actuel: np.ndarray, tranches: int = 10) -> float:
    """Population Stability Index. Usage courant : stable sous 0,10, dérive au-delà de 0,25."""
    bornes = np.unique(np.quantile(reference, np.linspace(0, 1, tranches + 1)[1:-1]))
    a = np.bincount(np.searchsorted(bornes, reference), minlength=len(bornes) + 1) / len(reference)
    b = np.bincount(np.searchsorted(bornes, actuel), minlength=len(bornes) + 1) / len(actuel)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(((b - a) * np.log(b / a)).sum())


def cout(y: np.ndarray, alerte: np.ndarray, config: Config) -> float:
    """Coût moyen par entreprise, une fausse alerte valant 1."""
    ratees = (y == 1) & ~alerte
    fausses = (y == 0) & alerte
    return float((config.cout_defaillance_ratee * ratees.sum() + fausses.sum()) / len(y))


def meilleur_seuil(y: np.ndarray, score: np.ndarray, config: Config) -> float:
    """Seuil d'alerte le moins coûteux. À chercher sur la validation, jamais sur le test."""
    candidats = np.unique(np.quantile(score, np.linspace(0, 1, 201)))
    return float(min(candidats, key=lambda s: cout(y, score >= s, config)))


def calibration(y: np.ndarray, p: np.ndarray, tranches: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "p": p})
    df["tranche"] = pd.qcut(df["p"].rank(method="first"), tranches, labels=False)
    return df.groupby("tranche").agg(prevu=("p", "mean"), observe=("y", "mean"), n=("y", "size"))


def capture(y: np.ndarray, score: np.ndarray, points: int = 101) -> pd.DataFrame:
    """Part des défaillances retrouvées selon la part d'entreprises surveillées."""
    trouvees = np.concatenate([[0], np.cumsum(y[np.argsort(-score, kind="stable")])]) / y.sum()
    parts = np.linspace(0, 1, points)
    rangs = (parts * len(y)).round().astype(int)
    return pd.DataFrame({"part": parts, "rappel": trouvees[rangs]})
