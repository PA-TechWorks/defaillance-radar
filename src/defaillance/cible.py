"""Construction de la cible : l'entreprise entre-t-elle en RJ ou LJ dans les mois qui suivent ?"""

import unicodedata

import pandas as pd

from .config import Config, Dossiers


def _simplifier(texte: str) -> str:
    sans_accent = unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode()
    return sans_accent.lower().replace("_", " ")


def classer(nature: str | None) -> str | None:
    """Range un jugement : 'defaillance' (RJ ou LJ), 'sauvegarde', ou None s'il n'ouvre rien."""
    if not isinstance(nature, str):
        return None
    n = _simplifier(nature)
    if "cloture" in n:
        return None
    # « résolution du plan de sauvegarde et liquidation » est bien une défaillance :
    # on teste donc la liquidation avant la sauvegarde.
    if "conversion en" in n:
        suite = n.split("conversion en", 1)[1]
        return "defaillance" if "liquidation" in suite or "redressement" in suite else None
    if "resolution" in n and "liquidation" in n:
        return "defaillance"
    if "ouverture" in n or "prononcant" in n:
        if "liquidation" in n or "redressement" in n:
            return None if "arretant" in n or "plan" in n else "defaillance"
        if "sauvegarde" in n and "plan" not in n:
            return "sauvegarde"
    return None


def lire_procedures(d: Dossiers) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Renvoie les ouvertures de procédure et la dernière date couverte par le BODACC."""
    fichiers = sorted(d.bodacc.glob("*.parquet"))
    if not fichiers:
        raise FileNotFoundError(f"Aucun fichier BODACC dans {d.bodacc}")
    p = pd.concat([pd.read_parquet(f) for f in fichiers], ignore_index=True)
    parution = pd.to_datetime(p["date_parution"], errors="coerce")
    fin = parution.max()
    jugement = pd.to_datetime(p["date_jugement"], format="%Y-%m-%d", errors="coerce")
    # Date absente ou impossible (après la parution, ou très ancienne) : on prend la parution
    fiable = jugement.le(parution) & jugement.ge(parution - pd.DateOffset(years=2))
    p["date"] = jugement.where(fiable, parution)
    classes = {n: classer(n) for n in p["nature"].dropna().unique()}
    p["classe"] = p["nature"].map(classes)
    annule = p["type_avis"].fillna("").str.lower().str.contains("annulation")
    p = p[p["classe"].notna() & p["siren"].notna() & p["date"].notna() & ~annule]
    return p[["siren", "date", "classe"]].reset_index(drop=True), fin


def etiqueter(
    bilans: pd.DataFrame, procedures: pd.DataFrame, fin_bodacc: pd.Timestamp, config: Config
) -> tuple[pd.DataFrame, dict]:
    """Ajoute date_prediction et defaillance, et retire les cas où la question n'a pas de sens."""
    df = bilans.copy()
    df["date_prediction"] = df["date_cloture"] + pd.DateOffset(months=config.delai_publication_mois)
    df["fin_horizon"] = df["date_prediction"] + pd.DateOffset(months=config.horizon_mois)

    premiere = procedures.groupby("siren")["date"].min()
    ouverture = procedures[procedures["classe"] == "defaillance"].groupby("siren")["date"].min()
    df["premiere_procedure"] = df["siren"].map(premiere)
    df["premiere_defaillance"] = df["siren"].map(ouverture)

    # Déjà en procédure au moment de prédire : l'issue est connue, rien à prédire
    deja = df["premiere_procedure"].le(df["date_prediction"])
    # Horizon pas encore écoulé : on ne peut pas affirmer que l'entreprise a tenu
    limite = fin_bodacc - pd.Timedelta(days=config.marge_publication_bodacc_jours)
    trop_recent = df["fin_horizon"].gt(limite)

    df["defaillance"] = (
        df["premiere_defaillance"].gt(df["date_prediction"])
        & df["premiere_defaillance"].le(df["fin_horizon"])
    ).astype(int)
    df["issue_connue"] = ~trop_recent
    df = df[~deja].drop(columns=["premiere_procedure", "premiere_defaillance"])
    etapes = {
        "écartés car déjà en procédure": int(deja.sum()),
        "horizon pas encore écoulé (scorés, mais hors apprentissage)": int(
            (trop_recent & ~deja).sum()
        ),
    }
    return df.reset_index(drop=True), etapes
