# Méthodologie

## Cible

Sont comptés comme défaillance : l'ouverture d'un redressement ou d'une liquidation judiciaire, la
conversion en liquidation et la résolution d'un plan avec liquidation. La sauvegarde n'est pas
comptée, puisque l'entreprise n'est pas en cessation des paiements.

Pour des comptes clos le 31/12/2022, la prédiction est datée du 31/08/2023 et couvre la période
jusqu'au 31/08/2024. Le délai de 8 mois correspond à l'approbation (6 mois) et au dépôt en ligne
(2 mois). C'est une approximation : le fichier des bilans ne donne pas la date réelle du dépôt.

## De la liasse aux postes

| Poste | Réel normal (2050-2053) | Simplifié (2033) |
|---|---|---|
| Total actif net | EE | 180 |
| Actif circulant net | CJ − CK | 096 − 098 |
| Capitaux propres | DL | 142 |
| Réserves et report à nouveau | DD + DE + DF + DG + DH | 126 + 130 + 132 + 134 |
| Dettes | EC | 176 |
| Dettes à moins d'un an | EG | 176 − 195 |
| Chiffre d'affaires | FL | 210 + 214 + 218 |
| Charges de personnel | FY + FZ | 250 + 252 |
| Résultat d'exploitation | GG | 270 |
| Résultat net | HN | 310 |

Le reste est dans `src/defaillance/postes.py`.

EBE = résultat d'exploitation + dotations + autres charges − reprises et transferts − autres
produits. VA = EBE + personnel + impôts et taxes − subventions.

## Altman Z''

Z'' = 6,56·X1 + 3,26·X2 + 6,72·X3 + 1,05·X4 (danger sous 1,1, sain au-dessus de 2,6)

- X1 = (actif circulant − dettes à moins d'un an) / actif
- X2 = (réserves + report à nouveau + résultat) / actif
- X3 = résultat d'exploitation / actif
- X4 = capitaux propres / dettes

Le résultat de l'exercice est ajouté à X2 parce que les *retained earnings* l'incluent, alors que
le PCG le laisse sur une ligne séparée jusqu'à l'affectation.

## Conan-Holder

Z = 0,24·R1 + 0,22·R2 + 0,16·R3 − 0,87·R4 − 0,10·R5 (danger sous 0,04, sain au-dessus de 0,09)

- R1 = EBE / dettes
- R2 = capitaux permanents / actif, avec capitaux permanents = actif − dettes à moins d'un an
- R3 = (actif circulant − stocks) / actif
- R4 = charges d'intérêts / CA
- R5 = charges de personnel / VA

Certaines sources donnent 0,84 pour R4. J'ai gardé 0,87, valeur la plus citée. Le score a été
étalonné sur des PME industrielles, il est donc moins à sa place dans les services.

## Modèles

Altman recalé (mêmes ratios, poids réestimés), régression logistique et LightGBM. Les bornes, les
médianes sectorielles et les imputations sont calculées sur l'apprentissage seul. La validation sert
à l'arrêt anticipé, au recalage des probabilités et au choix du modèle ; le test ne sert qu'à mesurer.

## Du FEC au bilan

Les soldes sont calculés par compte et par tiers : un client créditeur va au passif, il ne réduit pas
les créances. Le résultat est l'écart entre classes 7 et 6, donc le FEC doit être pris avant
l'écriture de clôture. L'actif et le passif reconstitués sont comparés, et tout écart est affiché.

Deux approximations : la part des emprunts due sous un an est une hypothèse, car le FEC ne donne pas
l'échéancier, et les charges financières reprennent le compte 66 sauf 666 et 667.

## Limites

- Les bilans simplifiés (2033) sont exclus. Le fichier source donne leur passif et leur compte de
  résultat, mais pas le détail de l'actif : ni liquidité, ni trésorerie, ni stocks. Beaucoup de
  très petites entreprises manquent donc.
- Beaucoup de petites entreprises demandent la confidentialité de leurs comptes. Les résultats ne
  valent que pour celles qui publient.
- Une entreprise en difficulté dépose souvent en retard, ou pas du tout, et échappe au modèle.
- Les aides Covid ont fait chuter les défaillances en 2020-2021, en plein dans l'apprentissage.
- La durée de l'exercice n'est pas connue, ce qui fausse les ratios en jours s'il ne fait pas 12 mois.
- Le fichier source plafonne à 2,1 milliards d'euros, les très grands groupes y sont incomplets.
- Une radiation amiable compte comme une non-défaillance.
- Le secteur est celui enregistré aujourd'hui dans SIRENE.

## Pistes

Ajouter le retard de dépôt (BODACC C), tester un horizon de 18 mois, faire un modèle par taille.
