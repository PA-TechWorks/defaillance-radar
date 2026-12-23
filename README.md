# defaillance-radar

Peut-on repérer une entreprise qui va déposer le bilan à partir de ses comptes publiés ? Et le
machine learning fait-il vraiment mieux que les scores qu'on apprend en analyse financière ?

Je compare ici deux scores classiques, le Z'' d'Altman et Conan-Holder, à une régression logistique
et à LightGBM, sur les entreprises françaises. Tout vient de l'open data : comptes déposés à
l'INPI, procédures collectives du BODACC, répertoire SIRENE.

![Application, sur des entreprises fictives](docs/img/application.png)

## Résultats

À venir : l'entraînement sur les données réelles n'est pas encore fait. La démo tourne sur des
entreprises fictives et ses chiffres n'ont pas de valeur.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -e ".[dev]"
```

Démo, sans rien télécharger :

```bash
defaillance demo
streamlit run app.py
```

Données réelles (prévoir environ 4 Go) :

```bash
defaillance collecter
defaillance verifier
defaillance entrainer            # rapport dans sorties/reel/rapport.md
```

Sans rien installer : onglet *Actions* du dépôt, *entrainement*, *Run workflow*. Le rapport
s'affiche à la fin de l'exécution.

## Choix de méthode

La cible est l'ouverture d'un redressement ou d'une liquidation dans les 12 mois. Le point délicat
est la date à laquelle on se place : des comptes clos au 31 décembre ne sont connus que plusieurs
mois après. Je prédis donc à la clôture + 8 mois, et les entreprises déjà en procédure à cette
date sont retirées.

Le test porte sur des années postérieures à l'apprentissage, avec une période tampon entre les
deux. J'ai aussi réestimé les poids d'Altman sur les données françaises : comparer un modèle récent
à des coefficients américains anciens serait trop facile.

Côté mesures : PR-AUC, Gini, KS, PSI pour la stabilité, et la part des défaillances retrouvées en
ne surveillant que 5 % des entreprises.

La correspondance entre codes de liasse et ratios, ainsi que les limites, sont dans
[docs/methodologie.md](docs/methodologie.md). Les réglages sont dans `config.yaml`.

## Données

- [Bilans INPI, retraités par Signaux Faibles](https://www.data.gouv.fr/datasets/6587efa36e80ab61d5792fdd)
- [BODACC, DILA](https://www.data.gouv.fr/datasets/bodacc)
- SIRENE, Insee

Licence Ouverte 2.0. Les noms cités dans les jugements ne sont pas conservés, et l'application
n'affiche pas les SIREN (sauf en local avec `AFFICHER_SIREN=1`). Un score reste une estimation,
pas un avis sur une entreprise donnée.

Code sous licence MIT.
