# Mesures prévues pour le rapport (campagne X, à lancer plus tard, rien n'est lancé)

**Fait le 2026-12-07 (campagne 9, intégrée au rapport).** Version retenue : G avec `--w 3` (nouveau défaut).

Code : main 8cb2472 (G = réglages par défaut de `test_vslam.py`). Chaque version de la lignée se reproduit avec des
options sur ce même code, ce qui évite de garder plusieurs copies.

Options communes : `--duree 90 --no-video` (`--img-par-s` vaut 6 par défaut depuis le 2026-12-07 ; les campagnes 1 à 8 étaient à 15) (vol.csv n'est rempli qu'avec la vidéo : la laisser si on veut les trajectoires).

| version | options en plus des défauts |
|---|---|
| base | `--k-unk 0.35 --r-unk 0 --no-r-unk-repli --k-unk-v 0 --no-cible-repli` |
| A | `--r-unk 0 --no-r-unk-repli --k-unk-v 0 --no-cible-repli` |
| C | `--k-unk-v 0 --no-cible-repli` |
| F | `--no-cible-repli` |
| G | (aucune) |
| G-vraie | `--pose vraie` : la VIO n'observe que ; isole l'effet de la localisation |
| G-coins | `--front coins` : ancienne VIO Harris + KLT + ZNCC, carte coins + SGBM 8 m |

Graines : 0 à 49 pour `murs`, `foret`, `ville` (jamais `batiment` ni `vide` : pas de cible).

Priorités si la nuit ne suffit pas (~150 vols/h sur 8 machines d'après la campagne 7) :
1. G sur les 3 environnements (150 vols) ;
2. base, A, C, F sur les murs (200 vols) ;
3. G-vraie et G-coins sur les 3 environnements (300 vols) ;
4. base, A, C, F en forêt et en ville (400 vols).

Graphiques (après `agrege.py`, qui écrit `resultats.csv` avec env = `VERSION_env`) :

    python Notebook/graphiques_campagne.py --resultats campagne9/resultats.csv --runs campagne9/runs9 \
        --ordre base A C F G G-coins G-vraie --version-vio G --sortie Notebook/figures/campagne9

Attention : le nom de version ne doit pas contenir `_` (le script coupe `VERSION_env` au dernier `_`) ;
G-vraie et G-coins conviennent.

Figures produites et place dans le rapport :
- `reussite_versions.png` : remplace la figure 8 (avec les 3 environnements) ; tableau 3 à mettre à jour ;
- `causes_echec.png` : remplace la figure 9 ;
- `erreur_vio.png` : remplace la figure 11 ; tableau 4 à refaire avec G ;
- `temps_calcul.png` : remplace la figure 12 ;
- G contre G-vraie : écart de réussite dû à la localisation (nouvelle phrase en IV.3) ;
- G contre G-coins : flot DIS + SGBM contre Harris + KLT + ZNCC, sur 50 vols au lieu de 5 (IV.4).

## Temps de calcul (Louis, 2026-12-07)
Les temps des campagnes sont faux (plusieurs vols en parallèle par machine, ex. 356 ms en forêt). À refaire avec
UN vol à la fois par machine (PC de Louis ou X), quelques graines par environnement, avec G ; budget visé 6 img/s
(167 ms par image hors rendu, ligne tracée par graphiques_campagne.py). Section IV.5 et figure 12 à remplir ensuite.

## Voxels positifs (Louis, 2026-12-08)
Ce soir : 50 vols pour vérifier si ça marche mieux avec deux variantes de la règle des voxels positifs :
V1 = les voxels positifs peuvent être abaissés par les rayons libres ; V2 = comme V1 mais chaque point apporte son
propre score. Seulement noté, ne pas lancer.

## classify limité à 8 m (Louis, 2026-12-08)
Ce soir aussi : évaluer la version limitée à une fenêtre de 8 m autour du drone (`--no-classify-classique`),
non évaluée jusqu'ici (phrase de IV.5). Seulement noté, ne pas lancer.
