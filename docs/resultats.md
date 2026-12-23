# Résultats

**LightGBM fait mieux qu'Altman**, et l'écart dépasse la marge d'erreur.

Question posée : l'entreprise entre-t-elle en redressement ou en liquidation judiciaire dans les
12 mois qui suivent la date où ses comptes sont supposés publics
(clôture + 8 mois) ?

## Comparaison sur le bloc de test

| Modèle | PR-AUC | Gini | KS | Rappel à 5 % | Précision à 5 % | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Altman Z'' (d'origine) | 0,026 | 0,502 | 0,373 | 21,5 % | 3,9 % | – |
| Conan-Holder | 0,022 | 0,499 | 0,401 | 14,2 % | 2,6 % | – |
| Altman recalé | 0,031 | 0,538 | 0,408 | 25,4 % | 4,6 % | 0,0089 |
| Régression logistique | 0,040 | 0,632 | 0,510 | 27,9 % | 5,0 % | 0,0088 |
| LightGBM | 0,059 | 0,719 | 0,568 | 35,6 % | 6,4 % | 0,0087 |

« Rappel à 5 % » : part des défaillances retrouvées en ne surveillant que les 5 %
d'entreprises jugées les plus risquées.

| Modèle | Écart de PR-AUC avec Altman (intervalle à 95 %) |
| --- | ---: |
| Conan-Holder | -0,006 à -0,004 |
| Altman recalé | +0,004 à +0,007 |
| Régression logistique | +0,012 à +0,016 |
| LightGBM | +0,029 à +0,038 |

![Défaillances retrouvées](img/capture.png)

## À quoi ressemblent les défaillantes

| Ratio (médiane) | Défaillantes | Autres |
| --- | ---: | ---: |
| Marge d'EBE | -0,2 % | 6,3 % |
| Marge nette | -1,5 % | 3,4 % |
| Capitaux propres / actif | 10,9 % | 38,1 % |
| Trésorerie / CA | 2,3 % | 8,7 % |
| Charges financières / CA | 0,3 % | 0,1 % |
| Charges de personnel / valeur ajoutée | 96,8 % | 75,3 % |
| Croissance du CA | -3,8 % | 3,0 % |
| Liquidité générale | 1,05 | 1,60 |
| BFR en jours de CA | 17 | 28 |
| Dettes fournisseurs (jours de CA) | 47 | 32 |

Comptes connus au moment de la prédiction, donc antérieurs à la procédure.

## Ce que regarde LightGBM

| Variable | Part de l'effet total |
| --- | ---: |
| Trésorerie / CA | 15 % |
| Taille (actif) | 8 % |
| Autonomie / secteur | 7 % |
| Charges de personnel / valeur ajoutée | 6 % |
| Marge nette | 6 % |
| Secteur d'activité | 5 % |
| Croissance du CA | 5 % |
| Âge de l'entreprise | 4 % |
| Taille (CA) | 4 % |
| Dettes fournisseurs (jours de CA) | 3 % |

## Coût métier

Hypothèse : une défaillance ratée coûte autant que 20 fausses
alertes. Les seuils d'alerte sont choisis sur la validation.

| Stratégie | Coût moyen par entreprise |
| --- | ---: |
| LightGBM | 0,164 |
| Régression logistique | 0,175 |
| Altman recalé | 0,180 |
| Conan-Holder | 0,180 |
| Aucune surveillance | 0,180 |
| Altman Z'' (d'origine) | 0,180 |

## Fiabilité des probabilités

![Calibration](img/calibration.png)

## Stabilité entre apprentissage et test

| Score | PSI |
| --- | ---: |
| Altman Z'' (d'origine) | 0,003 |
| Conan-Holder | 0,009 |
| Altman recalé | 0,004 |
| Régression logistique | 0,029 |
| LightGBM | 0,039 |

Repères usuels : stable sous 0,10, à surveiller jusqu'à 0,25, dérive au-delà.

## Par secteur

| Secteur | Défaillances | Vues par Altman | Vues par LightGBM |
| --- | ---: | ---: | ---: |
| Commerce | 688 | 18 % | 31 % |
| Construction | 532 | 12 % | 45 % |
| Industrie manufacturière | 426 | 16 % | 49 % |
| Services aux entreprises | 409 | 24 % | 30 % |
| Hébergement-restauration | 379 | 38 % | 29 % |
| Transports | 144 | 15 % | 50 % |
| Information-communication | 127 | 26 % | 28 % |
| Enseignement-santé | 103 | 24 % | 16 % |
| Autres services | 90 | 41 % | 44 % |
| Immobilier | 61 | 41 % | 3 % |
| Énergie, eau, déchets | 24 | 8 % | 21 % |
| Agriculture | 16 | 19 % | 25 % |
| Industries extractives | 1 | 100 % | 0 % |

## Par taille

| Chiffre d'affaires | Défaillances | Vues par Altman | Vues par LightGBM |
| --- | ---: | ---: | ---: |
| moins de 500 k€ | 807 | 32 % | 43 % |
| 500 k€ à 2 M€ | 1 173 | 22 % | 37 % |
| 2 à 10 M€ | 715 | 15 % | 31 % |
| plus de 10 M€ | 305 | 10 % | 21 % |

Les lignes avec peu de défaillances donnent des pourcentages très instables.

## Données

| Bloc | Bilans | Défaillances | Prédictions du | au |
| --- | ---: | ---: | ---: | ---: |
| apprentissage | 987 476 | 6 063 | 31/08/2017 | 30/12/2020 |
| validation | 209 361 | 1 393 | 30/01/2022 | 01/01/2023 |
| test | 333 603 | 3 000 | 15/01/2024 | 28/10/2025 |

| Année de prédiction | Bilans | Taux de défaillance |
| --- | ---: | ---: |
| 2017 | 222 233 | 0,80 % |
| 2018 | 274 345 | 0,78 % |
| 2019 | 251 431 | 0,57 % |
| 2020 | 239 467 | 0,31 % |
| 2021 | 220 619 | 0,46 % |
| 2022 | 209 360 | 0,67 % |
| 2023 | 241 291 | 0,88 % |
| 2024 | 186 991 | 0,91 % |
| 2025 | 146 612 | 0,89 % |

| Étape | Nombre |
| --- | ---: |
| bilans lus | 5 994 418 |
| avec les totaux nécessaires | 3 277 935 |
| comptablement cohérents | 3 268 510 |
| au-dessus du CA minimum | 2 263 709 |
| après dédoublonnage | 2 263 709 |
| écartés par secteur (finance, holdings) | 236 975 |
| dont régime simplifié | 0 |
| écartés car déjà en procédure | 19 168 |
| horizon pas encore écoulé (scorés, mais hors apprentissage) | 15 217 |
| observations retenues | 2 007 566 |
