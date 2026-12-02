# %% [markdown]
r"""
<div class="titre" markdown="1">

# Navigation autonome d'un drone par vision stéréo


Adrien Chaudeurge et Louis Volland — CSC_51073

</div>

## I. Introduction

### I.1. Présentation du problème

On souhaite qu'un drone puisse rejoindre une cible dont il connaît les coordonnées, dans un lieu qu'il n'a jamais vu et qui contient des obstacles. Il n'a pas de carte et ne dispose que de deux caméras frontales et d'une centrale inertielle (IMU). Ainsi, à chaque image, il doit répondre aux questions suivantes : où sont les obstacles ? et où est-il lui-même ? Le chemin à suivre découle des deux réponses.

Nous avons choisi ce sujet parce qu'il oblige à faire fonctionner ensemble différentes notions du cours (détection de coins, appariement, géométrie épipolaire, RANSAC, triangulation) mais aussi car il s'agit d'un problème réel, que résolvent les drones commerciaux.

### I.2. Structure du projet

Nous avons réalisé ce projet en deux temps:

Dans un premier temps, notre objectif était d'être capable d'atteindre la cible en évitant les obstacles. Pour percevoir la scène, nous avons construit un algorithme de vision qui calcule les points 3D dans le repère de la caméra, puis les place dans le repère monde à l'aide de la pose du drone. Comme l'environnement est simulé, cette pose est donnée à tout instant par le simulateur. Il s'agit d'une forme de "triche" car le drone sait en permanence, et exactement, où il se trouve.

Dans un second temps, nous avons souhaité que notre drone puisse se localiser lui-même, sans cette information, pour être plus proche de la réalité. Nous avons donc remplacé la pose du simulateur par une pose estimée à partir des images et de l'IMU, par une méthode de type SLAM inspirée de VINS-Mono [[1]](#ref-1). La pose vraie ne sert alors plus qu'à fixer le point de départ et à mesurer l'erreur.

Entre les deux, nous avons également changé la source des points de la carte : aux coins de Harris s'est ajoutée une stéréo dense (SGBM), pour une raison que nous mesurons en section IV.2.

### I.3. Environnement de simulation

L'environnement de vol a été construit, avec l'aide d'outils d'IA, autour de MuJoCo pour la dynamique (quadrotor de 377 g à l'échelle d'un DJI Avata 2, chocs compris) et de moderngl pour les images. Il n'est pas le sujet de ce rapport ; nous en retenons uniquement ce qui concerne la vision :

- deux caméras parallèles, base $B = 18$ cm, images de $865 \times 650$ pixels, focale $f \approx 563$ px : la paire est rectifiée par construction ;
- un rendu volontairement dégradé : bruit de capteur, flou de mouvement, exposition automatique, ombres portées, compression JPEG ;
- une profondeur vraie par pixel (z-buffer), qui ne sert qu'à l'évaluation ;
- trois environnements principaux (figure 1) : des **murs troués**, où il faut trouver les ouvertures, une **forêt** dense, et une **ville** avec des objets fins comme les lampadaires.

<figure><img src="figures/environnements.png"><figcaption>Figure 1. Les trois environnements, vus par la caméra gauche du drone.</figcaption></figure>
"""

# %% [markdown]
r"""
## II. Travaux sur lesquels nous nous sommes appuyés

### II.1. Le premier algorithme de vision

Le premier temps repose essentiellement sur les méthodes vues en cours [[2]](#ref-2) : détecteur de Harris, corrélation de fenêtres le long des lignes épipolaires et triangulation. L'algorithme des huit points et RANSAC servent dans le second temps à nettoyer le suivi de points, qui est celui de Lucas-Kanade dans sa version pyramidale.

La carte est une grille de voxels à trois états (libre, occupé, inconnu), mise à jour par lancer de rayons, et le chemin est cherché par A\*. Enfin, la stéréo dense utilise SGBM, la variante par blocs de *Semi-Global Matching* [[3]](#ref-3) disponible dans OpenCV. Son principe est rappelé en section III.3.

Nous nous sommes aussi appuyés sur des outils d'IA, en plus de la construction de l'environnement de simulation : pour des conseils sur le choix des méthodes et leur implémentation, et pour optimiser le code, notamment avec numba.

### II.2. Le SLAM visuel-inertiel

La seconde partie du projet est fondée sur **VINS-Mono** [[1]](#ref-1), de Qin, Li et Shen. Ce système estime la pose d'un appareil à partir d'une seule caméra et d'une IMU. Les deux capteurs se complètent : la caméra dérive peu mais ne donne pas l'échelle et décroche si l'image est floue ; l'IMU donne l'échelle et la gravité à haute fréquence, mais sa double intégration dérive très vite. La chaîne de VINS-Mono comporte les étapes suivantes :

1. Un **suivi de points** : Dans chaque image, on conserve entre 100 et 300 coins de Shi-Tomasi, un critère proche de celui de Harris. Ils sont suivis d'une image à la suivante par l'algorithme KLT. Certains suivis sont faux : on les élimine en estimant par RANSAC la matrice fondamentale entre les deux images, puis en rejetant les points qui ne vérifient pas la contrainte épipolaire. Enfin, on ne retient comme images clés que celles qui apportent une information nouvelle : la parallaxe depuis la dernière image clé est suffisante, ou trop peu de points sont encore suivis.

2. La **préintégration des mesures IMU** entre deux images : L'IMU fournit de nombreuses mesures entre deux images. Les intégrer directement exige de connaître l'orientation et la vitesse de départ, que l'optimisation corrige sans cesse : il faudrait tout réintégrer à chaque correction. On les intègre donc dans le repère de la première des deux images. On obtient une rotation, une variation de vitesse et une variation de position relatives, indépendantes de l'état de départ et calculées une seule fois. Si l'estimation des biais de l'IMU change peu, une correction au premier ordre suffit.

3. L'**initialisation** : Avec une seule caméra, la scène n'est reconstruite qu'à un facteur d'échelle près. On calcule d'abord une trajectoire à partir des images seules, puis on l'aligne sur les mesures de l'IMU. Cet alignement donne l'échelle, la direction de la gravité, les vitesses et le biais du gyromètre.

4. Une **optimisation non linéaire sur fenêtre glissante** : On estime conjointement les poses, les vitesses et les biais des dernières images clés, ainsi que la profondeur des points. On minimise la somme de trois termes : l'erreur de reprojection (écart entre la position observée d'un point et celle prédite par l'état), le résidu IMU (écart entre le mouvement préintégré et celui que donnent les états) et un terme d'*a priori*. Ce dernier vient de la *marginalisation* : pour borner le coût de calcul, les images anciennes sortent de la fenêtre, mais l'information qu'elles apportaient est conservée sous la forme d'une contrainte sur les états restants.

5. Enfin une **fermeture de boucle** : Les étapes précédentes accumulent une dérive. Quand la caméra revient dans un lieu déjà vu, il est reconnu par un modèle de sacs de mots visuels (DBoW2), et les points retrouvés servent à recaler la pose courante. La trajectoire passée est ensuite corrigée par l'optimisation d'un graphe de poses, sur quatre degrés de liberté seulement : la position et le lacet. Le roulis et le tangage ne dérivent pas, car l'IMU mesure la direction de la gravité.

Pour passer d'une à deux caméras, nous nous sommes inspirés de VINS-Fusion, l'extension de VINS-Mono proposée par la même équipe. Le tableau 1 compare chaque étape à notre implémentation.

<div class="tab" markdown="1">

| Étape | VINS-Mono | Notre implémentation |
|---|---|---|
| Capteurs | 1 caméra + IMU | 2 caméras + IMU |
| Points | Shi-Tomasi + KLT | Harris + KLT, prédiction par le gyromètre |
| Aberrants | RANSAC sur $F$ | idem (8 points, distance de Sampson), puis rejet par reprojection |
| Échelle | estimée à l'initialisation | observée directement par la stéréo |
| État initial | estimé | donné (pose de départ du drone) |
| Points 3D | profondeur inverse | position 3D dans le monde |
| Résidu visuel | sphère unité | pixels, caméras gauche et droite |
| Biais IMU | estimés | non estimés (biais nuls en simulation) |
| Sortie de fenêtre | marginalisation | image retirée, sans a priori conservé |
| Solveur | Ceres | Levenberg-Marquardt et Schur, écrits en numpy / numba |
| Boucles | relocalisation + graphe de poses | non implémentées |

<p class="legende">Tableau 1. Ce que nous reprenons de VINS-Mono et ce que nous simplifions.</p>
</div>

Nous détaillons dans la partie III.4 ce que nous avons implémenté. Par ailleurs, nous n'avons pas mis en place la fermeture de boucle. Elle n'est utile que si le drone revient dans un lieu déjà observé. Or, en forêt et en ville, il se dirige presque directement vers la cible et ne repasse quasiment jamais par les mêmes endroits. Sans cette étape, notre système est en réalité une **odométrie visuelle-inertielle** (VIO), c'est-à-dire la partie « localisation » d'un SLAM ; la partie « cartographie » est assurée par la grille de voxels. En contrepartie, l'erreur de position s'accumule au cours du vol, sans mécanisme pour la corriger a posteriori. Nous mesurons cette dérive en section IV : dans ces deux environnements, elle reste le plus souvent inférieure à 3 % de la distance parcourue, et atteint 5 % dans le pire cas. La fermeture de boucle serait en revanche plus utile dans les murs troués, où le drone explore et peut revenir sur ses pas.
"""

# %% [markdown]
r"""
## III. Méthodes

### III.1. Premier temps : une stéréo éparse proche du cours

**Détection de coins** 

Après un lissage gaussien ($\sigma_d = 1$), on utilise les gradients de Sobel pour obtenir en chaque pixel la matrice d'autocorrélation, pondérée par une gaussienne ($\sigma_i = 1{,}5$), puis on calcule la réponse de Harris :

$$M = \sum_{W} w \begin{pmatrix} I_x^2 & I_xI_y \\ I_xI_y & I_y^2 \end{pmatrix}, \qquad R = \det M - k\,(\operatorname{tr} M)^2, \quad k = 0{,}04.$$

Un même coin produit une réponse élevée sur plusieurs pixels voisins. On ne garde donc que les maxima locaux de $R$ : un pixel est retenu si sa réponse est la plus grande dans le carré de $5 \times 5$ pixels centré sur lui, et si elle dépasse un seuil proportionnel au maximum de $R$ sur l'image. En ne gardant ensuite que les meilleures réponses de l'image entière, on concentrerait les points sur les zones les plus contrastées (le feuillage, figure 2), au détriment des troncs. Nous découpons donc l'image en $12 \times 16$ cases et gardons les meilleurs coins de chaque case, jusqu'à 3000 au total. Le seuil relatif est volontairement très bas ($10^{-6}$) : le tri se fait surtout à l'étape d'appariement.

**Appariement entre les deux caméras** 

Les deux caméras sont identiques, parallèles et décalées horizontalement de $B$ : la paire est donc rectifiée, et un point situé en $(u, v)$ dans l'image gauche a son correspondant sur la même ligne de l'image droite, en $(u - d, v)$, où $d$ est la disparité. Pour chaque coin de gauche, on parcourt les disparités de 1 à 120 px, ce qui correspond à des profondeurs supérieures à environ 0,85 m. Le coin est ainsi comparé à tous les pixels de cet intervalle, et pas seulement aux coins détectés à droite : on ne perd pas un point parce que le détecteur l'a manqué dans cette image.

La ressemblance est mesurée sur des fenêtres $11 \times 11$ par corrélation croisée normalisée et centrée (ZNCC), insensible à un changement affine de luminosité (de gain positif) entre les deux images. On en tire le coût $c(d) = 2 - 2\,\mathrm{ZNCC}(d)$, qui est la distance au carré entre les deux fenêtres une fois centrées et normalisées : il vaut 0 pour des fenêtres identiques. La disparité retenue est celle de coût minimal, à condition de passer quatre tests :

- **ressemblance** : la ZNCC est supérieure à 0,8 ;
- **unicité** : $c_1 \le 0{,}6\, c_2$, où $c_1$ est le coût minimal et $c_2$ le meilleur coût à plus de 2 px de ce minimum. Ce test écarte les appariements ambigus, typiques des motifs répétitifs ;
- **minimum intérieur** : le minimum n'est pas au bord de l'intervalle de recherche, où rien ne garantit qu'il s'agit d'un vrai minimum ;
- **cohérence gauche-droite** : en repartant du point trouvé à droite, la recherche dans l'image gauche redonne la même disparité à 1 px près.

La disparité est enfin affinée sous le pixel, en prenant le minimum de la parabole qui passe par le coût minimal et ses deux voisins.

**Triangulation** 

Avec une paire rectifiée, elle se fait directement :

$$Z = \frac{fB}{d}, \qquad X = \frac{(u-c_x)Z}{f}, \qquad Y = \frac{(v-c_y)Z}{f}, \qquad P_w = R_{wc}\,(X,Y,Z)^\top + C.$$

L'erreur de profondeur croît avec le carré de la distance : $\delta Z \approx \frac{Z^2}{fB}\,\delta d$. Ici $fB \approx 101$ m·px, donc une erreur d'un demi-pixel coûte 12 cm à 5 m et 1,1 m à 15 m. C'est pourquoi la carte ignore les points au-delà de 15 m.

<figure><img src="figures/harris_matching.png"><figcaption>Figure 2. Réponse de Harris (rouge : coin, bleu : arête), coins retenus, et coins appariés colorés par leur profondeur.</figcaption></figure>

### III.2. Carte de voxels et planification

L'espace est découpé en voxels de 25 cm. Chaque voxel porte un score de type log-vraisemblance $L$, nul au départ. Pour chaque point triangulé, on parcourt le rayon entre la caméra et le point : les voxels traversés reçoivent $-0{,}4$, celui du point $+0{,}85$, et $L$ est borné à $[-2 ; 3{,}5]$. Un voxel compte au plus une fois par image, pour qu'une zone riche en points ne l'emporte pas sur les autres. Un voxel de score positif n'est plus abaissé par les rayons libres : nous préférons garder un obstacle fantôme plutôt que d'effacer un obstacle réel.

Un voxel est **occupé** si $L > 1{,}2$, ce qui demande deux impacts, donc deux images ; **libre** si $L < -0{,}6$ ; **inconnu** sinon. Cette distinction est nécessaire car l'absence de points n'est pas une preuve de vide, puisqu'un mur uni n'a pas de coins.

Le chemin vers la cible est recalculé à chaque image par A\* pondéré ($w = 2$), sur les 26 voisins. Les voxels situés à moins de 44 cm d'un obstacle (rayon du drone plus marge) sont interdits. Le coût d'un pas est majoré dans l'inconnu et près des obstacles :

$$c(n \to m) = \lVert n - m \rVert \,\Big(1 + 0{,}35\,\mathbf{1}_{\text{inconnu}}(m) + 8\,\max\!\big(0, 1 - \tfrac{d(m)}{1\,\text{m}}\big)^2\Big),$$

où $d(m)$ est la distance à l'obstacle le plus proche, obtenue par transformée en distance. L'inconnu est donc permis mais plus cher. En contrepartie, le suivi de chemin ralentit devant tout voxel qui n'est pas franchement libre.

### III.3. De Harris à SGBM pour la carte

Les coins ont un défaut gênant pour l'évitement : ils sont rares sur les surfaces peu texturées. Un lampadaire ou un tronc lisse n'a par exemple que deux contours verticaux. Or, le long d'un contour, une seule des deux valeurs propres de $M$ est grande : la réponse $R$ est négative et Harris l'ignore. Un contour vertical suffit pourtant à mesurer une disparité, puisque celle-ci est horizontale.

C'est pour cette raison que nous avons finalement complété les coins par une stéréo dense, qui cherche une disparité $D_p$ pour **chaque** pixel $p$. Prise pixel par pixel, la ressemblance est trop ambiguë : dans une zone unie, de nombreuses disparités conviennent aussi bien. *Semi-Global Matching* [[3]](#ref-3) lève cette ambiguïté en supposant que des pixels voisins ont, le plus souvent, des disparités proches. Il cherche à minimiser l'énergie

$$E(D) = \sum_p \Big( C(p, D_p) + \sum_{q \in N_p} P_1\,\mathbf{1}[|D_p - D_q| = 1] + \sum_{q \in N_p} P_2\,\mathbf{1}[|D_p - D_q| > 1] \Big),$$

où $N_p$ désigne les voisins de $p$. Le terme $C(p, d)$ mesure à quel point les pixels mis en correspondance par la disparité $d$ diffèrent (dans OpenCV, le coût de Birchfield-Tomasi, sommé sur un bloc). Les deux autres imposent la régularité : $P_1$, faible, pénalise peu une variation d'un pixel, ce qui autorise les surfaces inclinées ; $P_2$, plus élevé, pénalise les sauts de profondeur sans les interdire, ce qui préserve les bords des objets.

Minimiser exactement $E$ sur toute l'image est trop coûteux. On traite donc le problème le long de quelques directions $r$, où la programmation dynamique s'applique. On note $L_r(p,d)$ le coût d'un chemin qui arrive en $p$ dans la direction $r$ avec la disparité $d$ :

$$L_r(p,d) = C(p,d) + \min\!\Big(L_r(p{-}r,d),\; L_r(p{-}r,d{\pm}1)+P_1,\; \min_k L_r(p{-}r,k)+P_2\Big) - \min_k L_r(p{-}r,k).$$

Le dernier terme ne dépend pas de $d$ : il évite seulement que les coûts ne croissent le long du chemin. La disparité retenue est $D_p = \arg\min_d \sum_r L_r(p,d)$. Ainsi, une information fiable, par exemple le bord d'un tronc, se propage vers l'intérieur peu texturé. Nous utilisons l'implémentation d'OpenCV (trois directions, blocs $5\times5$, $P_1 = 8\cdot 5^2$, $P_2 = 32\cdot 5^2$, contrôle gauche-droite, test d'unicité, filtre des petites composantes), sur des images réduites de moitié dans chaque dimension. Cela permet d'avoir quatre fois moins de pixels et deux fois moins de disparités à explorer.

Trois précautions limitent l'effet du bruit sur la carte. Les points denses ne sont gardés que jusqu'à 8 m, car l'erreur de profondeur croît en $Z^2$ ; au-delà, seuls les coins remplissent la carte, jusqu'à 15 m. Sur une image, un voxel n'est retenu que s'il contient au moins 3 des pixels échantillonnés (un sur deux en ligne et en colonne). Enfin, chaque voxel retenu ne fournit qu'un point moyen. **SGBM complète donc les coins dans la carte, mais n'intervient pas dans la localisation** : la VIO a besoin de points que l'on sait retrouver d'une image à la suivante, ce qui est précisément la qualité recherchée d'un coin.
"""

# %% [markdown]
r"""
### III.4. Second temps : localisation visuelle-inertielle

On cherche, pour chaque image $i$, la rotation $R_i$, la position $p_i$ et la vitesse $v_i$ du drone.

**Suivi des points** 

La VIO suit 250 points de la caméra gauche. Entre deux images, le suivi pyramidal de Lucas-Kanade (3 niveaux, fenêtres $15\times15$) cherche le déplacement $\delta$ qui minimise $\sum_W \big(J(x+\delta) - I(x)\big)^2$, par itérations de

$$\begin{pmatrix} \sum I_x^2 & \sum I_xI_y \\ \sum I_xI_y & \sum I_y^2 \end{pmatrix} \delta = \sum \big(I(x) - J(x+\delta)\big)\,\nabla I .$$

On reconnaît la matrice $M$ de Harris : un bon point à détecter est aussi un bon point à suivre. Comme l'hypothèse de petit déplacement est violée quand le drone tourne, le point de départ est prédit par l'homographie de rotation $H = K R_{cc} K^{-1}$, où $R_{cc}$ vient du gyromètre. Trois filtres sont ensuite implémentés : un résidu photométrique, un suivi aller-retour (écart inférieur à 1 px) et un RANSAC sur la matrice fondamentale (200 tirages, 8 points normalisés, distance de Sampson inférieure à 1 px). Les points perdus sont remplacés par de nouveaux coins de Harris, à plus de 15 px des points existants. Chaque point est enfin apparié en stéréo par la méthode de III.1, avec un ratio de 0,8 et des disparités jusqu'à 160 px, ce qui initialise sa position 3D.

<figure><img src="figures/klt.png"><figcaption>Figure 3. Suivi KLT entre deux images consécutives. Les segments relient l'ancienne position à la nouvelle ; les croix rouges violent la géométrie épipolaire.</figcaption></figure>

**Préintégration IMU** 

Entre deux images, l'IMU fournit six ou sept mesures de vitesse angulaire $\omega$ et de force spécifique $a$. Les intégrer dans le repère monde obligerait à tout recalculer dès que l'optimisation modifie $R_i$ ou $v_i$. On les accumule donc dans le repère de l'image $i$ :

$$\Delta R = \prod_k \mathrm{Exp}(\omega_k\,\delta t), \qquad \Delta v = \sum_k \Delta R_k\, a_k\,\delta t, \qquad \Delta p = \sum_k \big(\Delta v_k\,\delta t + \tfrac12 \Delta R_k\, a_k\,\delta t^2\big).$$

Ces quantités ne dépendent pas de l'état. Elles fournissent une prédiction de l'état suivant, puis un résidu à neuf composantes, pondéré par la covariance $\Sigma$ propagée pendant l'accumulation :

$$r_{\mathrm{IMU}} = \begin{pmatrix} \mathrm{Log}\big(\Delta R^\top R_i^\top R_j\big) \\ R_i^\top (v_j - v_i - g\,\Delta t) - \Delta v \\ R_i^\top (p_j - p_i - v_i \Delta t - \tfrac12 g\,\Delta t^2) - \Delta p \end{pmatrix}.$$

**Fenêtre glissante**

Les états des 15 dernières images clés, plus l'image courante, et les positions $P_l$ de tous les points vus au moins deux fois sont estimés ensemble, en minimisant

$$\sum_{i}\; \lVert r_{\mathrm{IMU}}^{i,i+1} \rVert^2_{\Sigma^{-1}} \;+\; \sum_{(i,l,c)} \rho\Big( \big\lVert \pi\big(R_{bc}^\top (R_i^\top (P_l - p_i) - p_{bc})\big) - z_{ilc} \big\rVert \Big),$$

où $c$ désigne la caméra (gauche ou droite), $\pi$ la projection, $z$ le pixel observé et $\rho$ la fonction de Huber, qui limite le poids des aberrants. La plus ancienne image de la fenêtre est fixe et sert de référence.

Le problème est résolu par Levenberg-Marquardt (5 itérations au plus). Il compte plus d'un millier de points 3D pour une quinzaine d'états, mais deux points n'interagissent jamais directement : le bloc $H_{ll}$ de la hessienne est diagonal par blocs $3\times3$. On élimine donc les points par **complément de Schur**,

$$\big(H_{pp} - H_{pl} H_{ll}^{-1} H_{lp}\big)\,\delta_p = -g_p + H_{pl} H_{ll}^{-1} g_l ,$$

et il ne reste à résoudre qu'un système de taille $9 \times 15 = 135$. Les points dont l'erreur de reprojection dépasse 3 px sont ensuite supprimés.

**Images clés** 

Une image devient clé si la parallaxe moyenne depuis la dernière clé dépasse 50 px, s'il reste trop peu de points communs (moins de 20 ou de 10 %), ou après 1 s. Sinon, elle est remplacée par la suivante et ses mesures IMU sont fusionnées.

**Boucle complète** 

Entre deux images (15 par seconde simulée), l'IMU propage l'état à 100 Hz. La pose estimée sert partout : pour placer les points dans la carte, comme départ de l'A\*, et pour la commande. Une erreur de localisation déforme donc aussi la carte.
"""

# %% [markdown]
r"""
## IV. Résultats

### IV.1. Protocole

La stéréo est évaluée sur 9 séquences de 30 paires d'images (trois par environnement), en comparant les profondeurs estimées au z-buffer. Les vols sont évalués sur trois scènes par environnement, obtenues en changeant la graine du générateur aléatoire : elle détermine la position des arbres en forêt, la disposition des murs et des ouvertures dans les murs troués, et les points de départ et d'arrivée en ville, où le décor est fixe. Chaque vol dure au plus 90 s. On croise deux sources de pose (pose vraie ou VIO) et deux cartes (coins seuls ou coins et SGBM), soit 36 vols. Un vol est réussi si le drone, d'après la pose qu'il utilise, arrive à moins de 1 m de la cible. L'IMU simulée est bruitée : l'écart-type du bruit vaut 5 % de l'amplitude du signal. En vol, nous utilisons les versions OpenCV de Harris et du KLT, plus rapides que les nôtres ; pour Harris, la pondération y est uniforme et non gaussienne.

### IV.2. Comparaison Coins de Harris et SGBM 

La précision est comparée sur les mêmes pixels, ceux où les trois méthodes donnent une disparité.

<div class="tab" markdown="1">

| | Murs | Forêt | Ville |
|---|---|---|---|
| Erreur médiane, Harris (px) | 0,26 | 0,40 | 0,31 |
| Erreur médiane, SGBM pleine résolution (px) | 0,27 | 0,44 | 0,31 |
| Erreur médiane, SGBM demi-résolution (px) | 0,30 | 0,43 | 0,37 |
| Erreur inférieure à 1 px, Harris | 94 % | 79 % | 86 % |
| Erreur inférieure à 1 px, SGBM demi-résolution | 97 % | 82 % | 88 % |
| Pixels mesurés, Harris | 0,3 % | 0,2 % | 0,3 % |
| Pixels mesurés, SGBM demi-résolution | 77 % | 80 % | 83 % |
| Objets fins détectés, Harris | – | 2 % | 10 % |
| Objets fins détectés, SGBM demi-résolution | – | 65 % | 84 % |

<p class="legende">Tableau 2. Comparaison des deux stéréos (3000 coins au plus). Un objet fin est détecté si au moins 5 de ses pixels ont une profondeur juste à 10 % près.</p>
</div>

À pixels identiques, les deux méthodes sont proches : l'erreur médiane de Harris est un peu plus faible, mais SGBM commet un peu moins de grosses erreurs. La différence essentielle est la couverture. Les coins mesurent moins de 1 % des pixels et manquent presque tous les objets fins, alors que SGBM en retrouve la majorité (figure 4). Sur l'ensemble des pixels que chaque méthode mesure, les coins restent plus précis (figure 5), car SGBM se prononce aussi sur des zones difficiles.

<figure><img src="figures/coins_vs_sgbm.png"><figcaption>Figure 4. Profondeur vraie, coins appariés et SGBM, en forêt (haut) et en ville (bas). La bande de gauche n'est pas mesurée par SGBM.</figcaption></figure>

<figure><img src="figures/erreur_disparite.png"><figcaption>Figure 5. Erreur médiane de disparité selon la profondeur, sur tous les pixels mesurés par chaque méthode.</figcaption></figure>

Cette couverture a un prix. Employé seul jusqu'à 15 m, SGBM crée de 32 à 43 % de voxels occupés à tort. C'est ce qui motive la carte mixte (SGBM jusqu'à 8 m, coins au-delà), évaluée ici avec 800 coins : les voxels occupés à tort redescendent entre 9 et 15 %. Surtout, la part des voxels d'objets fins crus libres, que le drone pourrait donc traverser, vaut 0,7 % en forêt et 1,1 % en ville, contre 8,9 % et 3,8 % avec 3000 coins seuls. En revanche, la carte mixte ne retrouve pas toujours plus d'obstacles au total : 44 % contre 37 % en forêt, mais 63 % contre 67 % en ville et 70 % contre 85 % dans les murs.

### IV.3. Navigation

<div class="tab" markdown="1">

| Pose | Carte | Forêt | Ville | Murs |
|---|---|---|---|---|
| vraie | coins | 3/3 | 3/3 | 1/3 |
| vraie | coins et SGBM | 3/3 | 3/3 | 0/3 |
| VIO | coins | 3/3 | 3/3 | 1/3 |
| VIO | coins et SGBM | 3/3 | 3/3 | 0/3 |

<p class="legende">Tableau 3. Nombre de vols ayant atteint la cible.</p>
</div>

En forêt et en ville, tous les vols atteignent la cible, y compris avec la pose estimée, et aucun contact n'a lieu dans les 36 vols. La figure 6 montre un vol en forêt. Avec la VIO, la distance vraie à la cible à l'arrivée reste inférieure à 2 m.

Dans les murs troués, seuls 2 vols sur 12 réussissent : les autres s'arrêtent faute de chemin, s'immobilisent ou épuisent le temps. L'échec se produit aussi avec la pose vraie, donc la localisation n'en est pas la seule cause. Une explication possible est la carte : un voxel de score positif n'est plus jamais abaissé, si bien que quelques faux obstacles suffisent à fermer une ouverture. Nous ne l'avons pas vérifiée. SGBM n'améliore donc pas le taux de réussite sur ces essais ; son intérêt mesuré est la détection des objets fins.

<figure><img src="figures/vol_vslam.png"><figcaption>Figure 6. Vol en forêt avec la pose estimée : image et points suivis, vue extérieure, carte vue de dessus avec le chemin A*, la trajectoire vraie et la trajectoire estimée.</figcaption></figure>

### IV.4. Localisation

<div class="tab" markdown="1">

| | Distance parcourue | RMSE de position | Erreur finale | Dérive finale |
|---|---|---|---|---|
| Forêt | 61 à 63 m | 40 à 145 cm | 10 à 178 cm | 0,2 à 2,9 % |
| Ville | 27 à 39 m | 13 à 23 cm | 25 à 59 cm | 0,8 à 1,5 % |
| Murs | 110 à 221 m | 42 à 59 cm | 79 à 96 cm | 0,4 à 0,7 % |

<p class="legende">Tableau 4. Erreur de la VIO utilisée pour voler (carte coins et SGBM, trois vols par environnement).</p>
</div>

Sur ces vols, la dérive finale reste inférieure à 3 % de la distance parcourue. Sur les vols pilotés avec la pose vraie, où la VIO ne fait qu'observer, elle atteint 4,9 % dans le pire cas (en forêt). La forêt est l'environnement le plus difficile : le feuillage, les motifs répétitifs et le flou de mouvement gênent le suivi, et environ un tiers seulement des points survivent d'une image à la suivante. Les points étant renouvelés sans cesse, peu d'entre eux contraignent longtemps la trajectoire.

### IV.5. Limites

Le nombre de vols est faible, et ils ne sont pas parfaitement reproductibles : deux vols de même réglage en forêt ont donné des RMSE de 125 et 40 cm. Les différences entre configurations doivent donc être lues avec prudence. Le calcul n'est pas encore en temps réel : hors rendu, le traitement d'une image prend 72 à 107 ms selon l'exécution, pour un budget de 67 ms à 15 images par seconde, et la simulation ne modélise pas cette latence. Enfin, le point de départ est connu, les biais de l'IMU sont nuls et les caméras parfaitement calibrées, ce qui est plus favorable que la réalité.
"""

# %% [markdown]
r"""
## Références

<p id="ref-1">[1] T. Qin, P. Li et S. Shen. VINS-Mono: A Robust and Versatile Monocular Visual-Inertial State Estimator. <em>IEEE Transactions on Robotics</em>, 34(4), 2018. arXiv:1708.03852.</p>
<p id="ref-2">[2] Cours CSC_51073, Analyse d'Image et Vision par Ordinateur.</p>
<p id="ref-3">[3] H. Hirschmüller. Stereo Processing by Semiglobal Matching and Mutual Information. <em>IEEE TPAMI</em>, 30(2), 2008.</p>
"""

# %%
# Génération du PDF :  pip install markdown ; python Notebook/pres.py
# Lit les cellules markdown de ce fichier, les met en page en HTML (équations par MathJax, donc
# connexion internet nécessaire) et imprime pres.pdf avec Chrome sans fenêtre.
def construire_pdf():
    import re, shutil, subprocess
    from pathlib import Path
    import markdown

    ici = Path(__file__).resolve().parent
    cellules = re.findall(r'^# %% \[markdown\]\nr"""\n(.*?)\n"""', Path(__file__).read_text(encoding="utf8"), re.S | re.M)
    maths = []

    def cache(m):                      # le markdown ne doit pas toucher aux équations
        maths.append(m.group(0).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        return f"@@M{len(maths) - 1}@@"

    texte = re.sub(r" ([:;?!»])", "\u00a0\\1", "\n\n".join(cellules)).replace("« ", "«\u00a0")
    texte = re.sub(r"\$\$.+?\$\$|\$[^$\n]+?\$", cache, texte, flags=re.S)
    corps = markdown.markdown(texte, extensions=["tables", "md_in_html", "fenced_code", "sane_lists"])
    corps = re.sub(r"@@M(\d+)@@", lambda m: maths[int(m.group(1))], corps)
    html = r"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Navigation autonome d'un drone par vision stéréo</title>
<script>MathJax = {tex: {inlineMath: [['$', '$']], displayMath: [['$$', '$$']]}, svg: {fontCache: 'global'}};</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<style>
@page { size: A4; margin: 20mm 20mm 18mm; @bottom-center { content: counter(page); font: 9pt Georgia, serif; } }
body { font: 10.4pt/1.42 Georgia, 'Times New Roman', serif; color: #111; text-align: justify; hyphens: auto; margin: 0; }
.titre { text-align: center; margin: 0 0 14pt; border-bottom: .6pt solid #999; padding-bottom: 8pt; }
.titre h1 { font-size: 19pt; margin: 0 0 4pt; } .titre p { margin: 3pt 0; }
h2 { font-size: 14pt; margin: 16pt 0 5pt; } h3 { font-size: 11.6pt; margin: 11pt 0 4pt; }
h2, h3 { break-after: avoid; text-align: left; } p { margin: 4.5pt 0; orphans: 3; widows: 3; }
ul, ol { margin: 4pt 0; padding-left: 18pt; } li { margin: 1.5pt 0; }
figure { margin: 8pt 0; text-align: center; break-inside: avoid; } figure img { max-width: 100%; max-height: 105mm; }
figcaption, .legende { font-size: 9pt; color: #333; text-align: center; margin: 3pt 0 6pt; }
table { border-collapse: collapse; margin: 6pt auto 3pt; font-size: 9pt; text-align: left; }
th { border-bottom: .8pt solid #222; border-top: .8pt solid #222; } td, th { padding: 2pt 7pt; }
tbody tr:last-child td { border-bottom: .8pt solid #222; } .tab { break-inside: avoid; }
code { font-size: 9pt; } mjx-container[display="true"] { margin: 6pt 0 !important; break-inside: avoid; }
</style></head><body>""" + corps + "</body></html>"
    f_html = ici / "pres.html"
    f_html.write_text(html, encoding="utf8")
    chrome = next((c for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", shutil.which("google-chrome"),
                               shutil.which("chromium"), shutil.which("chrome")) if c and Path(c).exists()), None)
    if chrome is None:
        raise SystemExit(f"Chrome introuvable : ouvrir {f_html} dans un navigateur et imprimer en PDF")
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=30000",
                    f"--print-to-pdf={ici / 'pres.pdf'}", f_html.as_uri()], check=True, capture_output=True)
    f_html.unlink()
    print("->", ici / "pres.pdf")


if __name__ == "__main__" and "__file__" in globals():
    construire_pdf()
