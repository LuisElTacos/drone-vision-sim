# drone-vision-sim

Simulation de drone en Python (moderngl + MuJoCo) pour le projet du cours CSC_51073 *Analyse d'Image et Vision par Ordinateur* (IP Paris). Le drone porte deux caméras frontales (stéréo) et un IMU simulé. Il estime sa pose par VIO, construit une carte de voxels par stéréo dense et rejoint une cible en planifiant avec A*.

Rapport : [rapport/rapport.pdf](rapport/rapport.pdf).

<p align="center">
  <a href="rapport/teaser.mp4"><img src="rapport/figures/readme/teaser.gif" width="720" alt="Teaser : vol en ville, profondeur stéréo, carte de voxels et chemin A*"></a>
  <br><em>Teaser (13 s, ville) : caméra, profondeur SGBM, carte de voxels et chemin A* vers la cible. <a href="rapport/teaser.mp4">Vidéo MP4</a>.</em>
</p>

## En images

| | |
|:---:|:---:|
| <img src="rapport/figures/readme/foret_suivi.jpg" width="420"> | <img src="rapport/figures/readme/ville_aerien.jpg" width="420"> |
| Vol autonome en forêt | Vol autonome en ville (cible : boule verte) |
| <img src="rapport/figures/readme/foret_stereo.jpg" width="420"> | <img src="rapport/figures/readme/ville_stereo.jpg" width="420"> |
| Caméra gauche et profondeur stéréo (SGBM) en forêt | Caméra gauche et profondeur stéréo en ville |

<p align="center">
  <img src="rapport/figures/readme/ville_voxels.jpg" width="720">
  <br><em>Carte de voxels occupés construite en vol (couleur : distance au drone) et chemin A* jusqu'à la cible.</em>
</p>

## Installation

```bash
pip install -r requirements.txt
```

Testé avec Python 3.12 (Anaconda). Les modèles 3D nécessaires (drone, pin, ville) sont dans `assets/`.

Toutes les commandes se lancent depuis la racine du dépôt.

## Vol autonome : `scripts/voler.py`

```bash
python scripts/voler.py                          # forêt, graine 0, réglages par défaut (version finale)
python scripts/voler.py --env murs --seed 3
python scripts/voler.py --env ville --seed 0
python scripts/voler.py --pose vraie             # vole avec la pose vraie (MuJoCo) ; la VIO tourne en observateur
python scripts/voler.py --no-video --duree 60    # sans vidéo (plus rapide), 60 s simulées au plus
```

Options principales :

| Option | Défaut | Rôle |
|---|---|---|
| `--env murs\|foret\|ville` | `foret` | environnement (`batiment` et `vide`, sans cible, ne sont disponibles qu'en pilotage manuel) |
| `--seed N` | 0 | graine de l'environnement et du bruit IMU |
| `--pose vio\|vraie` | `vio` | pose utilisée pour la carte et la commande |
| `--front flot\|coins` | `flot` | front-end VIO : flot DIS + SGBM, ou ancienne version Harris + KLT + ZNCC |
| `--img-par-s` | 6 | images traitées par seconde simulée |
| `--duree` | 90 | durée simulée max (s) |
| `--no-video` | non | ne pas écrire la vidéo |
| `--save DIR` | `sorties/vol/<env>/` | dossier de sortie |

La liste complète est donnée par `python scripts/voler.py --help`. Les valeurs par défaut sont celles de la version finale du rapport.

Autres réglages par options : `--realisme` (`tout` ajoute la distorsion, `aucun` désactive le rendu réaliste ; par défaut tout sauf la distorsion), `--no-mix-prio` (mélangeur moteurs sans désaturation : le lacet ne cède plus la place à la poussée), `--no-sgbm-pad` (pas de colonnes ajoutées à gauche avant la SGBM).

Sorties dans `sorties/vol/<env>/` : `vol.mp4` (caméra, vue de suivi, vue de dessus de la carte), `vslam.csv` (pose vraie et estimée à chaque image traitée), `vol.csv`, `temps.csv`, `recap_temps.txt`, `erreur_vio.png`.

Sans écran (serveur Linux) : `xvfb-run -a python scripts/voler.py ...`.

## Pilotage manuel : `scripts/pilotage_manuel.py`

```bash
python scripts/pilotage_manuel.py --env murs --seed 0
```

Options : `--env` (`murs`, `foret`, `ville`, `batiment`, `vide`), `--seed`, `--realisme`.

| Touche | Action |
|---|---|
| Z/Q/S/D (W/A/S/D en QWERTY) | avancer, gauche, reculer, droite |
| Espace / Ctrl | monter / descendre |
| Shift | aller plus vite |
| Souris (après clic dans une vue) | lacet du drone, inclinaison des caméras |
| Échap | libérer la souris, puis quitter |
| Tab | caméra de suivi |

Une manette est aussi prise en charge. Le panneau de gauche permet de choisir les vues, de régler le vol et de changer d'environnement.

## Organisation

```
scripts/
  voler.py                   script de lancement du vol autonome
  pilotage_manuel.py         vol manuel dans la scène 3D
environments/
  murs/walls_env.py          murs troués (passages, culs-de-sac)
  foret/forest_env.py        forêt de pins ; prepare_pine.py prépare le modèle (Blender)
  ville/city_env.py          quartier de ville (jeu de test, jamais utilisé pour régler)
  batiment/building.py       bâtiment industriel procédural (base des murs troués)
  commun.py                  matériaux, shader et géométrie de boîte communs aux environnements
graphics/
  scene.py                   scène, drone, caméras
  capture.py                 capture stéréo hors écran (images, profondeur, poses)
  realisme.py                rendu réaliste : ombres, SSAO, bruit, flou, exposition, distorsion, JPEG
  contexte.py                contexte OpenGL caché
  affichage.py               vidéo de vol : vue de dessus, panneau caméra, texte
  gltf_loader.py, ui_panel.py
dynamique/
  mujoco_flight.py           dynamique de vol MuJoCo et contrôleur en cascade
  collision.py               formes de collision des environnements
vision/
  flot.py                    front-end VIO par flot DIS (défaut)
  vslam.py                   VIO : préintégration, fenêtre glissante (Levenberg-Marquardt + Schur) ; ancien front-end coins + KLT
  imu.py                     IMU simulé et préintégration
  stereo_dense.py            disparité SGBM et filtre des bords
  corners.py, klt.py, matching.py, triangulation.py
  voxels.py                  carte de voxels
  planner.py                 classification des voxels et A*
  planification.py           classify + A* avec les replis, état entre deux replanifications
  perception.py              perception par image : stéréo, VIO, points de la carte
  follow.py                  suivi du chemin
assets/                      modèles 3D
rapport/                     rapport (Pres.ipynb, pres.py, rapport.tex) et figures
```
