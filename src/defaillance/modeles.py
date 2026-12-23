"""Altman recalé, régression logistique et LightGBM."""

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ALTMAN_4 = [
    "x1_fonds_roulement",
    "x2_benefices_accumules",
    "x3_rentabilite_actif",
    "x4_fonds_propres_dettes",
]
NUMERIQUES = ALTMAN_4 + [
    "liquidite_generale",
    "tresorerie_ca",
    "bfr_jours",
    "delai_clients",
    "delai_fournisseurs",
    "autonomie",
    "ebe_dettes",
    "marge_ebe",
    "marge_nette",
    "poids_interets",
    "personnel_va",
    "rotation_actif",
    "capital_entame",
    "croissance_ca",
    "var_marge_ebe",
    "var_autonomie",
    "var_tresorerie_ca",
    "log_ca",
    "log_actif",
    "age",
]
A_COMPARER = ["marge_ebe", "autonomie", "liquidite_generale"]
ECARTS = [f"ecart_{c}" for c in A_COMPARER]
VARIABLES = NUMERIQUES + ECARTS + ["secteur"]


@dataclass
class Preparation:
    """Bornes et médianes sectorielles, apprises sur le seul bloc d'apprentissage."""

    bornes: pd.DataFrame = None
    medianes: pd.DataFrame = None
    generale: pd.Series = None

    def ajuster(self, df: pd.DataFrame) -> "Preparation":
        # Les ratios comptables ont des extrêmes absurdes (division par un CA minuscule)
        self.bornes = df[NUMERIQUES].quantile([0.005, 0.995])
        borne = self._borner(df)
        self.medianes = borne[A_COMPARER].groupby(df["secteur"].astype(str)).median()
        self.generale = borne[A_COMPARER].median()
        return self

    def _borner(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[NUMERIQUES].astype(float)
        return x.clip(self.bornes.iloc[0], self.bornes.iloc[1], axis=1)

    def appliquer(self, df: pd.DataFrame) -> pd.DataFrame:
        x = self._borner(df)
        for nom in A_COMPARER:
            reference = df["secteur"].astype(str).map(self.medianes[nom]).astype(float)
            x[f"ecart_{nom}"] = x[nom] - reference.fillna(self.generale[nom])
        x["secteur"] = df["secteur"]
        return x[VARIABLES]


def _logistique(variables: list[str]):
    nombres = [v for v in variables if v != "secteur"]
    etapes = [
        ("nombres", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nombres)
    ]
    if "secteur" in variables:
        etapes.append(("secteur", OneHotEncoder(handle_unknown="ignore"), ["secteur"]))
    return make_pipeline(ColumnTransformer(etapes), LogisticRegression(C=0.1, max_iter=2000))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class Modeles:
    """Regroupe tout ce qu'il faut pour scorer une entreprise."""

    graine: int
    preparation: Preparation = field(default_factory=Preparation)
    altman_recale: object = None
    logistique: object = None
    boosting: lgb.LGBMClassifier = None
    calibrations: dict = field(default_factory=dict)

    def entrainer(self, appr: pd.DataFrame, valid: pd.DataFrame) -> "Modeles":
        self.preparation.ajuster(appr)
        xa, ya = self.preparation.appliquer(appr), appr["defaillance"].to_numpy()
        xv, yv = self.preparation.appliquer(valid), valid["defaillance"].to_numpy()

        # Les 4 ratios d'Altman avec des poids réestimés : référence plus juste que le Z'' brut
        self.altman_recale = _logistique(ALTMAN_4).fit(xa[ALTMAN_4], ya)
        self.logistique = _logistique(VARIABLES).fit(xa, ya)
        self.boosting = lgb.LGBMClassifier(
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            random_state=self.graine,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
        self.boosting.fit(
            xa,
            ya,
            eval_X=(xv,),
            eval_y=(yv,),
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        # Recalage (Platt) sur la validation : le taux de défaillance a bougé depuis le Covid
        for nom, brut in self._bruts(xv).items():
            calibration = LogisticRegression(C=1e6).fit(_logit(brut).reshape(-1, 1), yv)
            if calibration.coef_[0, 0] > 0:
                self.calibrations[nom] = calibration
        return self

    def _bruts(self, x: pd.DataFrame) -> dict[str, np.ndarray]:
        return {
            "Altman recalé": self.altman_recale.predict_proba(x[ALTMAN_4])[:, 1],
            "Régression logistique": self.logistique.predict_proba(x)[:, 1],
            "LightGBM": self.boosting.predict_proba(x)[:, 1],
        }

    def probabilites(self, df: pd.DataFrame) -> pd.DataFrame:
        sortie = {}
        for nom, brut in self._bruts(self.preparation.appliquer(df)).items():
            c = self.calibrations.get(nom)
            sortie[nom] = c.predict_proba(_logit(brut).reshape(-1, 1))[:, 1] if c else brut
        return pd.DataFrame(sortie, index=df.index)

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Valeurs SHAP calculées par LightGBM."""
        x = self.preparation.appliquer(df)
        brut = self.boosting.predict_proba(x, pred_contrib=True)
        return pd.DataFrame(brut[:, :-1], columns=VARIABLES, index=df.index)
