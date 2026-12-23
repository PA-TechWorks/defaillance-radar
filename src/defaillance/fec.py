"""Lecture d'un FEC (article A47 A-1 du LPF) : contrôles, postes du bilan et SIG."""

import csv
import io

import numpy as np
import pandas as pd

COLONNES = [
    "JournalCode", "JournalLib", "EcritureNum", "EcritureDate", "CompteNum", "CompteLib",
    "CompAuxNum", "CompAuxLib", "PieceRef", "PieceDate", "EcritureLib", "Debit", "Credit",
    "EcritureLet", "DateLet", "ValidDate", "Montantdevise", "Idevise",
]  # fmt: skip
INDISPENSABLES = ["JournalCode", "EcritureNum", "EcritureDate", "CompteNum"]


class FecIllisible(ValueError):
    pass


def _montant(serie: pd.Series) -> pd.Series:
    propre = serie.fillna("").str.replace("[\\s\u00a0\u202f]", "", regex=True)
    propre = propre.str.replace(",", ".", regex=False).replace("", "0")
    return pd.to_numeric(propre, errors="coerce")


def lire(contenu: bytes) -> pd.DataFrame:
    try:
        texte = contenu.decode("utf-8-sig")
    except UnicodeDecodeError:
        texte = contenu.decode("cp1252", errors="replace")
    entete = texte.split("\n", 1)[0]
    separateur = max("\t|;", key=entete.count)
    if entete.count(separateur) < 10:
        raise FecIllisible("L'en-tête ne ressemble pas à celui d'un FEC (18 colonnes attendues).")
    try:
        df = pd.read_csv(
            io.StringIO(texte), sep=separateur, dtype=str, quoting=csv.QUOTE_NONE, index_col=False
        )
    except pd.errors.ParserError as e:
        raise FecIllisible("Certaines lignes n'ont pas le bon nombre de colonnes.") from e
    noms = {c.lower(): c for c in [*COLONNES, "Montant", "Sens"]}
    df = df.rename(columns=lambda c: noms.get(c.strip().strip('"').lower(), c.strip()))
    manquantes = [c for c in INDISPENSABLES if c not in df]
    if manquantes:
        raise FecIllisible(f"Colonnes absentes : {', '.join(manquantes)}")
    if {"Montant", "Sens"} <= set(df):
        montant = _montant(df["Montant"])
        debit = df["Sens"].str.strip().str.upper().isin(["D", "+1", "1"])
        df["Debit"], df["Credit"] = montant.where(debit, 0), montant.where(~debit, 0)
    elif {"Debit", "Credit"} <= set(df):
        df["Debit"], df["Credit"] = _montant(df["Debit"]), _montant(df["Credit"])
    else:
        raise FecIllisible("Colonnes Debit et Credit (ou Montant et Sens) absentes.")
    if df.empty:
        raise FecIllisible("Le fichier ne contient aucune écriture.")
    df["CompteNum"] = df["CompteNum"].fillna("").str.strip()
    df["date"] = pd.to_datetime(df["EcritureDate"], format="%Y%m%d", errors="coerce")
    return df


def controler(df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par contrôle. « Anomalie » bloque la confiance, « À revoir » attire l'œil."""
    absentes = [c for c in COLONNES if c not in df and c not in ("Debit", "Credit")]
    montants = df["Debit"].isna() | df["Credit"].isna()
    ecart = df["Debit"].sum() - df["Credit"].sum()
    soldes = df.groupby(["JournalCode", "EcritureNum"], dropna=False)[["Debit", "Credit"]].sum()
    desequilibre = int(((soldes["Debit"] - soldes["Credit"]).abs() > 0.005).sum())
    comptes = ~df["CompteNum"].str.match(r"^[1-9]\d{2}")
    dates = df["date"].isna()
    etendue = (df["date"].max() - df["date"].min()).days
    cles = ["EcritureDate", "CompteNum", "Debit", "Credit"]
    cles += [c for c in ("CompAuxNum", "PieceRef", "EcritureLib") if c in df]
    doublons = df.duplicated(cles, keep=False) & (df["Debit"] + df["Credit"]).gt(0)
    dimanches = df["date"].dt.dayofweek.eq(6)

    def ligne(nom, probleme, detail, gravite="Anomalie"):
        return {"Contrôle": nom, "État": gravite if probleme else "OK", "Détail": detail}

    return pd.DataFrame(
        [
            ligne(
                "Colonnes obligatoires", absentes, ", ".join(absentes) or "18 colonnes présentes"
            ),
            ligne("Montants lisibles", montants.any(), f"{montants.sum()} illisible(s)"),
            ligne(
                "Équilibre général",
                abs(ecart) > 0.005,
                f"écart de {abs(ecart):.2f} €".replace(".", ","),
            ),
            ligne("Équilibre par écriture", desequilibre, f"{desequilibre} déséquilibrée(s)"),
            ligne("Numéros de compte", comptes.any(), f"{comptes.sum()} hors plan comptable"),
            ligne("Dates valides", dates.any(), f"{dates.sum()} illisible(s)"),
            ligne("Durée de l'exercice", etendue > 366, f"{etendue + 1} jours", "À revoir"),
            ligne("Doublons possibles", doublons.any(), f"{doublons.sum()} ligne(s)", "À revoir"),
            ligne("Écritures un dimanche", dimanches.any(), f"{dimanches.sum()}", "À revoir"),
        ]
    )


class _Balance:
    """Soldes débiteurs (positifs) ou créditeurs (négatifs), par compte et par tiers."""

    def __init__(self, df: pd.DataFrame):
        tiers = df["CompAuxNum"].fillna("") if "CompAuxNum" in df else ""
        mouvement = df["Debit"].fillna(0) - df["Credit"].fillna(0)
        self.soldes = mouvement.groupby([df["CompteNum"], pd.Series(tiers, index=df.index)]).sum()
        self.comptes = self.soldes.index.get_level_values(0)

    def _choix(self, racines, sauf=()):
        masque = self.comptes.str.startswith(tuple(racines))
        if sauf:
            masque &= ~self.comptes.str.startswith(tuple(sauf))
        return self.soldes[masque]

    def debit(self, *racines, sauf=()) -> float:
        return float(self._choix(racines, sauf).sum())

    def credit(self, *racines, sauf=()) -> float:
        return -self.debit(*racines, sauf=sauf)

    # Au bilan, on ne compense pas un client débiteur avec un client créditeur
    def debiteurs(self, *racines, sauf=()) -> float:
        return float(self._choix(racines, sauf).clip(lower=0).sum())

    def crediteurs(self, *racines, sauf=()) -> float:
        return float(-self._choix(racines, sauf).clip(upper=0).sum())


def analyser(df: pd.DataFrame, part_emprunts_court_terme: float = 0.2) -> dict:
    """Postes attendus par le modèle, SIG et contrôle actif = passif.

    Le FEC ne dit pas quelle part des emprunts est due sous un an : c'est une hypothèse.
    """
    b = _Balance(df)
    resultat = b.credit("7") - b.debit("6")

    # Actif
    immobilise = b.debit("2", sauf=("269", "279"))
    stocks = b.debit("3", sauf=("39",))
    clients = b.debiteurs("41")
    tiers = ("42", "43", "44", "45", "46", "47")
    autres_creances = b.debiteurs("40") + b.debiteurs(*tiers, sauf=("476", "477"))
    tresorerie = b.debiteurs("5", sauf=("59",))
    avance = b.debit("486")
    depreciations = b.credit("39", "49", "59")
    circulant = stocks + clients + autres_creances + tresorerie + avance - depreciations
    hors_circulant = b.debit("109", "169", "476", "481")
    actif = immobilise + circulant + hors_circulant

    # Passif
    propres = b.credit("10", "11", "12", "13", "14", sauf=("109",)) + resultat
    provisions = b.credit("15")
    emprunts = b.credit("16", "17", sauf=("169",)) + b.crediteurs("455")
    decouverts = b.crediteurs("5", sauf=("59",))
    fournisseurs = b.crediteurs("40", sauf=("404", "405"))
    autres_dettes = b.crediteurs(*tiers, sauf=("455", "476", "477"))
    divers = b.crediteurs("404", "405", "41") + b.credit("487", "269", "279")
    dettes = emprunts + decouverts + fournisseurs + autres_dettes + divers
    court_terme = dettes - emprunts * (1 - part_emprunts_court_terme)
    ecart = actif - (propres + provisions + dettes + b.credit("477", "18"))

    # Compte de résultat
    ca = b.credit("70")
    marge = b.credit("707", "7087", "7097") - b.debit("607", "6037", "6087", "6097")
    production = b.credit("70", sauf=("707", "7087", "7097")) + b.credit("71", "72")
    consommations = b.debit("60", "61", "62", sauf=("607", "6037", "6087", "6097"))
    va = marge + production - consommations
    subventions, impots, personnel = b.credit("74"), b.debit("63"), b.debit("64")
    ebe = va + subventions - impots - personnel
    dotations, reprises = b.debit("681"), b.credit("781", "791")
    exploitation = ebe + reprises + b.credit("75") - dotations - b.debit("65")
    financier = b.credit("76", "786", "796") - b.debit("66", "686")
    exceptionnel = b.credit("77", "787", "797") - b.debit("67", "687")
    cessions = b.credit("775", "757") - b.debit("675", "657")
    caf = resultat + b.debit("68") - b.credit("78") - cessions - b.credit("777", "747")

    postes = {
        "total_actif": actif,
        "actif_circulant": circulant,
        "stocks": stocks,
        "clients": clients,
        "autres_creances": autres_creances,
        "tresorerie": tresorerie,
        "capital": b.credit("101", "108"),
        "reserves_report": b.credit("106", "11", "12"),
        "capitaux_propres": propres,
        "dettes": dettes,
        "dettes_court_terme": court_terme,
        "fournisseurs": fournisseurs,
        "autres_dettes_exploitation": autres_dettes,
        "ca": ca,
        "resultat_exploitation": exploitation,
        "dotations": dotations,
        "reprises_autres_produits": reprises + b.credit("75"),
        "charges_personnel": personnel,
        "impots_taxes": impots,
        "subventions": subventions,
        "autres_charges": b.debit("65"),
        "charges_financieres": b.debit("66", sauf=("666", "667")),
        "resultat_net": resultat,
    }
    sig = {
        "Chiffre d'affaires": ca,
        "Marge commerciale": marge,
        "Production de l'exercice": production,
        "Valeur ajoutée": va,
        "Excédent brut d'exploitation": ebe,
        "Résultat d'exploitation": exploitation,
        "Résultat courant avant impôt": exploitation + financier,
        "Résultat exceptionnel": exceptionnel,
        "Résultat net": resultat,
        "Capacité d'autofinancement": caf,
    }
    avis = []
    if abs(ecart) > 1:
        avis.append(f"L'actif et le passif reconstitués diffèrent de {ecart:.0f} €.")
    if ca <= 0 and abs(b.credit("12")) > 0:
        avis.append("Les comptes 6 et 7 sont soldés : le FEC contient l'écriture de clôture.")
    if b.debit("20", "21", "22", "23", "25", "26", "27") == 0 and b.credit("10") == 0:
        avis.append("Pas d'à-nouveaux dans ce FEC : le bilan reconstitué est incomplet.")
    return {"postes": postes, "sig": sig, "ecart": ecart, "avis": avis, "cloture": df["date"].max()}


def exemple(graine: int = 7, annee: int = 2025) -> bytes:
    """FEC d'une société fictive de négoce, avec à-nouveaux et douze mois d'activité."""
    rng = np.random.default_rng(graine)
    lignes = []
    numero = 0
    resultat = 0.0

    def ecrire(journal, date, libelle, *mouvements):
        """mouvements : (compte, libellé, tiers, montant), positif au débit."""
        nonlocal numero, resultat
        numero += 1
        if date.dayofweek == 6:
            date += pd.Timedelta(days=1 if date.day < 28 else -1)
        for compte, nom, tiers, montant in mouvements:
            montant = round(montant, 2)
            if compte[0] in "67":
                resultat -= montant
            d = f"{max(montant, 0):.2f}".replace(".", ",")
            c = f"{max(-montant, 0):.2f}".replace(".", ",")
            jour = f"{date:%Y%m%d}"
            lignes.append(
                [journal, journal, str(numero), jour, compte, nom, tiers, tiers, f"P{numero}",
                 jour, libelle, d, c, "", "", jour, "", ""]
            )  # fmt: skip

    ouverture = pd.Timestamp(f"{annee}-01-01")
    ecrire(
        "AN", ouverture, "A nouveaux",
        ("218300", "Materiel", "", 180000), ("281830", "Amortissements", "", -70000),
        ("370000", "Stocks de marchandises", "", 95000), ("411000", "Clients", "CLI01", 120000),
        ("512000", "Banque", "", 60000), ("101300", "Capital", "", -50000),
        ("106100", "Reserves", "", -85000), ("164000", "Emprunt", "", -110000),
        ("401000", "Fournisseurs", "FOU01", -95000), ("445510", "TVA a payer", "", -45000),
    )  # fmt: skip
    ecrire("BQ", ouverture + pd.Timedelta(days=19), "TVA decembre",
           ("445510", "TVA a payer", "", 45000), ("512000", "Banque", "", -45000))  # fmt: skip
    a_payer = 0.0
    for mois in range(1, 13):
        collectee = deductible = 0.0
        jour = pd.Timestamp(f"{annee}-{mois:02d}-10")
        for i in range(4):
            ht = round(float(rng.normal(27000, 4000)), 2)
            tiers = f"CLI{rng.integers(1, 6):02d}"
            date = jour + pd.Timedelta(days=i * 3)
            tva = round(ht * 0.2, 2)
            collectee += tva
            ecrire("VE", date, f"Facture {mois}-{i}", ("411000", "Clients", tiers, ht + tva),
                   ("707000", "Ventes", "", -ht), ("445710", "TVA collectee", "", -tva))  # fmt: skip
            if mois < 12:
                ecrire("BQ", date + pd.Timedelta(days=16), f"Reglement {mois}-{i}",
                       ("512000", "Banque", "", ht + tva),
                       ("411000", "Clients", tiers, -(ht + tva)))  # fmt: skip
            achat = round(ht * 0.66, 2)
            tva = round(achat * 0.2, 2)
            deductible += tva
            ecrire("AC", date, f"Achat {mois}-{i}", ("607000", "Achats", "", achat),
                   ("445660", "TVA deductible", "", tva),
                   ("401000", "Fournisseurs", "FOU01", -(achat + tva)))  # fmt: skip
            if mois < 12:
                ecrire("BQ", date + pd.Timedelta(days=15), f"Paiement {mois}-{i}",
                       ("401000", "Fournisseurs", "FOU01", achat + tva),
                       ("512000", "Banque", "", -(achat + tva)))  # fmt: skip
        ecrire("AC", jour, "Loyer", ("613200", "Loyer", "", 4200),
               ("445660", "TVA deductible", "", 840),
               ("512000", "Banque", "", -5040))  # fmt: skip
        ecrire("OD", jour, "Salaires", ("641100", "Salaires", "", 19000),
               ("645100", "Charges sociales", "", 7000), ("431000", "URSSAF", "", -10700),
               ("512000", "Banque", "", -15300))  # fmt: skip
        if mois < 12:
            ecrire("BQ", jour + pd.Timedelta(days=12), "URSSAF",
                   ("431000", "URSSAF", "", 10700), ("512000", "Banque", "", -10700))  # fmt: skip
        if a_payer:
            ecrire("BQ", jour + pd.Timedelta(days=9), "Paiement TVA",
                   ("445510", "TVA a payer", "", a_payer),
                   ("512000", "Banque", "", -a_payer))  # fmt: skip
        a_payer = round(collectee - deductible - 840, 2)
        ecrire("OD", jour + pd.offsets.MonthEnd(0), "Liquidation TVA",
               ("445710", "TVA collectee", "", collectee),
               ("445660", "TVA deductible", "", -(deductible + 840)),
               ("445510", "TVA a payer", "", -a_payer))  # fmt: skip
        ecrire("BQ", jour, "Echeance emprunt", ("164000", "Emprunt", "", 1800),
               ("661160", "Interets", "", 340), ("512000", "Banque", "", -2140))  # fmt: skip
    fin = pd.Timestamp(f"{annee}-12-31")
    ecrire("OD", fin, "CFE", ("635110", "CFE", "", 5200), ("447000", "Etat", "", -5200))
    ecrire("OD", fin, "Dotations", ("681120", "Dotations", "", 24000),
           ("281830", "Amortissements", "", -24000))  # fmt: skip
    ecrire("OD", fin, "Variation de stock", ("603700", "Variation de stock", "", -8000),
           ("370000", "Stocks de marchandises", "", 8000))  # fmt: skip
    impot = round(max(resultat, 0) * 0.25)
    ecrire("OD", fin, "Impot sur les societes", ("695000", "IS", "", impot),
           ("444000", "Etat, IS", "", -impot))  # fmt: skip
    texte = "\r\n".join("\t".join(x) for x in [COLONNES, *lignes]) + "\r\n"
    return texte.encode("utf-8")
