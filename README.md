# defaillance-radar

Peut-on repérer une entreprise qui va déposer le bilan à partir de ses comptes publiés ? Et le
machine learning fait-il vraiment mieux que les scores qu'on apprend en analyse financière ?

Je compare ici deux scores classiques, le Z'' d'Altman et Conan-Holder, à une régression logistique
et à LightGBM, sur les entreprises françaises. Tout vient de l'open data : comptes déposés à
l'INPI, procédures collectives du BODACC, répertoire SIRENE.

## Résultats

Test sur 333 603 bilans et 3 000 défaillances, prédits entre janvier 2024 et octobre 2025. Le
modèle a été entraîné sur des prédictions antérieures à 2021.

![Part des défaillances retrouvées](docs/img/resultats.png)

| Score | PR-AUC | Gini | Défaillances retrouvées (5 % surveillés) |
|---|---:|---:|---:|
| Conan-Holder | 0,022 | 0,499 | 14,2 % |
| Altman Z'' | 0,026 | 0,502 | 21,5 % |
| Altman recalé | 0,031 | 0,538 | 25,4 % |
| Régression logistique | 0,040 | 0,632 | 27,9 % |
| LightGBM | 0,059 | 0,719 | 35,6 % |

Ce que j'en retiens :

- LightGBM fait nettement mieux qu'Altman. Réestimer les poids d'Altman apporte peu : le gain vient
  surtout des variables ajoutées, puis des effets non linéaires.
- Le signal le plus utile est la trésorerie rapportée au CA. Chez les futures défaillantes, la
  médiane est de 2,3 %, contre 8,7 % pour les autres.
- Cela reste un outil de tri, pas un oracle. Parmi les 5 % les plus risqués, 6,4 % seulement font
  défaut dans l'année, et près de deux défaillances sur trois passent à travers.
- LightGBM perd contre Altman dans l'hébergement-restauration, l'enseignement-santé et l'immobilier.

Seules les entreprises au réel normal sont couvertes : le fichier source ne donne pas l'actif
détaillé des bilans simplifiés. Rapport complet : [docs/resultats.md](docs/resultats.md).

## L'application

- **Analyser une entreprise** : à partir d'une saisie ou d'un FEC. Le FEC est contrôlé puis converti
  en bilan et en SIG. On obtient le risque estimé, Altman, Conan-Holder, les raisons du score et la
  comparaison au secteur.
- **Scénarios** : baisse du CA, retard de paiement des clients, apport, étalement des dettes. Le
  bilan reste équilibré, la trésorerie absorbe le choc.
- **Portefeuille** : noter jusqu'à 5 000 entreprises depuis un CSV.
- **Panorama** : taux de défaillance par année et par secteur, ratios médians.
- **Export Excel** de chaque analyse.

![Analyse d'un FEC fictif](docs/img/application.png)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -e ".[dev]"
```

Application, avec le modèle déjà entraîné :

```bash
streamlit run app.py
```

`defaillance demo` fait tourner toute la chaîne sur des entreprises fictives, sans téléchargement.

Données réelles (prévoir environ 4 Go) :

```bash
defaillance collecter
defaillance verifier
defaillance entrainer            # rapport dans sorties/reel/rapport.md
```

Sans rien installer : onglet *Actions* du dépôt, *entrainement*, *Run workflow*. Le rapport
s'affiche à la fin de l'exécution, et le modèle est enregistré dans `modele/`. L'application
l'utilise directement ; aucun bilan d'entreprise n'est publié.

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
