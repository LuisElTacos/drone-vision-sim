# %% [markdown]
r"""
<div class="titre" markdown="1">

# Navigation autonome d'un drone par vision stéréo


Adrien Chaudeurge et Louis Volland — CSC_51073

</div>

## I. Introduction

### I.1. Présentation du problème

On souhaite qu'un drone puisse rejoindre une cible dont il connaît les coordonnées, dans un lieu qu'il n'a jamais vu et qui contient des obstacles. Il n'a pas de carte et ne dispose que de deux caméras frontales et d'une centrale inertielle (IMU). Ainsi, à chaque image, il doit répondre aux questions suivantes : où sont les obstacles ? et où est-il lui-même ? Le chemin à suivre découle des deux réponses, et il reste à le transformer en commandes pour les moteurs.

Nous avons choisi ce sujet parce qu'il oblige à faire fonctionner ensemble différentes notions du cours (détection de points, appariement, géométrie épipolaire, RANSAC, triangulation, stéréo dense) mais aussi car il s'agit d'un problème réel, que résolvent les drones commerciaux.

### I.2. Structure du projet

Nous avons réalisé ce projet en trois temps.

Dans un premier temps, notre objectif était d'être capable d'atteindre la cible en évitant les obstacles. Pour percevoir la scène, nous avons construit un algorithme de vision qui calcule les points 3D dans le repère de la caméra, puis les place dans le repère monde à l'aide de la pose du drone. Comme l'environnement est simulé, cette pose est donnée à tout instant par le simulateur. Il s'agit d'une forme de « triche » car le drone sait en permanence, et exactement, où il se trouve.

Dans un second temps, nous avons souhaité que notre drone puisse se localiser lui-même, sans cette information, pour être plus proche de la réalité. Nous avons donc remplacé la pose du simulateur par une pose estimée à partir des images et de l'IMU, par une méthode de type SLAM inspirée de VINS-Mono [[1]](#ref-1). La pose vraie ne sert alors plus qu'à fixer le point de départ et à mesurer l'erreur.

Dans un troisième temps, nous avons remplacé les briques qui limitaient le système. Le rendu volontairement dégradé (flou, bruit, compression) faisait décrocher le suivi de coins : il est remplacé par un flot optique dense (DIS [[4]](#ref-4)). Les coins ratent les objets fins : la carte est désormais remplie par une stéréo dense (SGBM [[3]](#ref-3)). Enfin, le planificateur a été amélioré pas à pas, chaque version étant évaluée sur 50 vols par environnement (section IV.3).

La figure 1 résume la chaîne finale, qui correspond aux réglages par défaut de `test_vslam.py`. Les sections III.1 à III.6 en détaillent chaque bloc.

<figure><img src="figures/architecture.png"><figcaption>Figure 1. Chaîne complète, réglages par défaut de `test_vslam.py`. Les zones correspondent aux sections III.2 à III.6 ; la pose vraie n'intervient nulle part dans la boucle.</figcaption></figure>

### I.3. Environnement de simulation

L'environnement de vol a été construit, avec l'aide d'outils d'IA, autour de MuJoCo pour la dynamique (quadrotor de 377 g à l'échelle d'un DJI Avata 2, chocs compris) et de moderngl pour les images. Il n'est pas le sujet de ce rapport ; nous en retenons uniquement ce qui concerne la vision et le contrôle :

- deux caméras parallèles, fixées au châssis, base $B = 18$ cm, images de $865 \times 650$ pixels, champ vertical de 60°, donc focale $f \approx 563$ px : la paire est rectifiée par construction ;
- un rendu volontairement dégradé : bruit de capteur, flou de mouvement, exposition automatique, ombres portées, compression JPEG ;
- une IMU simulée à 100 Hz, à partir de l'état MuJoCo, avec un bruit blanc dont l'écart-type vaut 5 % de l'amplitude du signal, et sans biais ;
- une profondeur vraie par pixel (z-buffer), qui ne sert qu'à l'évaluation ;
- trois environnements principaux (figure 2) : des **murs troués**, où il faut trouver les ouvertures, une **forêt** dense, et une **ville** avec des objets fins comme les lampadaires.

<figure><img src="figures/environnements.png"><figcaption>Figure 2. Les trois environnements, vus par la caméra gauche du drone.</figcaption></figure>
"""

# %% [markdown]
r"""
## II. Travaux sur lesquels nous nous sommes appuyés

### II.1. Le premier algorithme de vision

Le premier temps repose essentiellement sur les méthodes vues en cours [[2]](#ref-2) : détecteur de Harris, corrélation de fenêtres le long des lignes épipolaires et triangulation. L'algorithme des huit points et RANSAC servent dans le second temps à nettoyer le suivi de points.

La carte est une grille de voxels à trois états (libre, occupé, inconnu), mise à jour par lancer de rayons, et le chemin est cherché par A\*. La stéréo dense utilise SGBM, la variante par blocs de *Semi-Global Matching* [[3]](#ref-3) disponible dans OpenCV, et le suivi de points le flot optique dense DIS [[4]](#ref-4), lui aussi disponible dans OpenCV. Leurs principes sont rappelés en sections III.2 et III.5. Le contrôleur de vol suit le contrôle géométrique sur $SO(3)$ de Lee *et al.* [[5]](#ref-5).

Nous nous sommes aussi appuyés sur des outils d'IA, en plus de la construction de l'environnement de simulation : pour des conseils sur le choix des méthodes et leur implémentation, pour optimiser le code, notamment avec numba, et pour lancer et dépouiller les campagnes de vols.

### II.2. Le SLAM visuel-inertiel

La seconde partie du projet est fondée sur **VINS-Mono** [[1]](#ref-1), de Qin, Li et Shen. Ce système estime la pose d'un appareil à partir d'une seule caméra et d'une IMU. Les deux capteurs se complètent : la caméra dérive peu mais ne donne pas l'échelle et décroche si l'image est floue ; l'IMU donne l'échelle et la gravité à haute fréquence, mais sa double intégration dérive très vite. La chaîne de VINS-Mono comporte les étapes suivantes :

1. Un **suivi de points** : Dans chaque image, on conserve entre 100 et 300 coins de Shi-Tomasi, un critère proche de celui de Harris. Ils sont suivis d'une image à la suivante par l'algorithme KLT. Certains suivis sont faux : on les élimine en estimant par RANSAC la matrice fondamentale entre les deux images, puis en rejetant les points qui ne vérifient pas la contrainte épipolaire. Enfin, on ne retient comme images clés que celles qui apportent une information nouvelle : la parallaxe depuis la dernière image clé est suffisante, ou trop peu de points sont encore suivis.

2. La **préintégration des mesures IMU** entre deux images : L'IMU fournit de nombreuses mesures entre deux images. Les intégrer directement exige de connaître l'orientation et la vitesse de départ, que l'optimisation corrige sans cesse : il faudrait tout réintégrer à chaque correction. On les intègre donc dans le repère de la première des deux images. On obtient une rotation, une variation de vitesse et une variation de position relatives, indépendantes de l'état de départ et calculées une seule fois. Si l'estimation des biais de l'IMU change peu, une correction au premier ordre suffit.

3. L'**initialisation** : Avec une seule caméra, la scène n'est reconstruite qu'à un facteur d'échelle près. On calcule d'abord une trajectoire à partir des images seules, puis on l'aligne sur les mesures de l'IMU. Cet alignement donne l'échelle, la direction de la gravité, les vitesses et le biais du gyromètre.

4. Une **optimisation non linéaire sur fenêtre glissante** : On estime conjointement les poses, les vitesses et les biais des dernières images clés, ainsi que la profondeur des points. On minimise la somme de trois termes : l'erreur de reprojection (écart entre la position observée d'un point et celle prédite par l'état), le résidu IMU (écart entre le mouvement préintégré et celui que donnent les états) et un terme d'*a priori*. Ce dernier vient de la *marginalisation* : pour borner le coût de calcul, les images anciennes sortent de la fenêtre, mais l'information qu'elles apportaient est conservée sous la forme d'une contrainte sur les états restants.

5. Enfin une **fermeture de boucle** : Les étapes précédentes accumulent une dérive. Quand la caméra revient dans un lieu déjà vu, il est reconnu par un modèle de sacs de mots visuels (DBoW2), et les points retrouvés servent à recaler la pose courante. La trajectoire passée est ensuite corrigée par l'optimisation d'un graphe de poses, sur quatre degrés de liberté seulement : la position et le lacet. Le roulis et le tangage ne dérivent pas, car l'IMU mesure la direction de la gravité.

Pour passer d'une à deux caméras, nous nous sommes inspirés de VINS-Fusion, l'extension de VINS-Mono proposée par la même équipe. Le tableau 1 compare chaque étape à notre implémentation.

<div class="tab" markdown="1">

| Étape | VINS-Mono | Notre implémentation (version finale) |
|---|---|---|
| Capteurs | 1 caméra + IMU | 2 caméras + IMU |
| Points | coins de Shi-Tomasi | pixels à fort gradient (Harris dans la 1re version) |
| Suivi | KLT | flot dense DIS, image précédente recalée par le gyromètre (KLT dans la 1re version) |
| Aberrants | RANSAC sur $F$ | aller-retour, résidu photométrique, RANSAC sur $F$ (8 points, Sampson), puis rejet par reprojection |
| Échelle | estimée à l'initialisation | observée directement par la stéréo (disparité SGBM lue au point) |
| État initial | estimé | donné (pose de départ du drone) |
| Points 3D | profondeur inverse | position 3D dans le monde |
| Résidu visuel | sphère unité | pixels, caméras gauche et droite |
| Biais IMU | estimés | non estimés (biais nuls en simulation) |
| Sortie de fenêtre | marginalisation | image retirée, sans a priori conservé |
| Solveur | Ceres | Levenberg-Marquardt et Schur, écrits en numpy / numba |
| Boucles | relocalisation + graphe de poses | non implémentées |

<p class="legende">Tableau 1. Ce que nous reprenons de VINS-Mono et ce que nous simplifions.</p>
</div>

Nous détaillons dans la partie III.5 ce que nous avons implémenté. Par ailleurs, nous n'avons pas mis en place la fermeture de boucle. Elle n'est utile que si le drone revient dans un lieu déjà observé. Or, en forêt et en ville, il se dirige presque directement vers la cible et ne repasse quasiment jamais par les mêmes endroits. Sans cette étape, notre système est en réalité une **odométrie visuelle-inertielle** (VIO), c'est-à-dire la partie « localisation » d'un SLAM ; la partie « cartographie » est assurée par la grille de voxels. En contrepartie, l'erreur de position s'accumule au cours du vol, sans mécanisme pour la corriger a posteriori. Nous mesurons cette dérive en section IV.4 : elle reste en médiane entre 0,45 et 1,6 % de la distance parcourue selon l'environnement. La fermeture de boucle serait en revanche plus utile dans les murs troués, où le drone explore et peut revenir sur ses pas.
"""

# %% [markdown]
r"""
## III. Méthodes

### III.1. Premier temps : une stéréo éparse proche du cours

Cette première version reste disponible (`test_vslam.py --front coins`) et sert de point de comparaison en section IV.2.

**Détection de coins** 

Après un lissage gaussien ($\sigma_d = 1$), on utilise les gradients de Sobel pour obtenir en chaque pixel la matrice d'autocorrélation, pondérée par une gaussienne ($\sigma_i = 1{,}5$), puis on calcule la réponse de Harris :

$$M = \sum_{W} w \begin{pmatrix} I_x^2 & I_xI_y \\ I_xI_y & I_y^2 \end{pmatrix}, \qquad R = \det M - k\,(\operatorname{tr} M)^2, \quad k = 0{,}04.$$

Un même coin produit une réponse élevée sur plusieurs pixels voisins. On ne garde donc que les maxima locaux de $R$ : un pixel est retenu si sa réponse est la plus grande dans le carré de $5 \times 5$ pixels centré sur lui, et si elle dépasse un seuil proportionnel au maximum de $R$ sur l'image. En ne gardant ensuite que les meilleures réponses de l'image entière, on concentrerait les points sur les zones les plus contrastées (le feuillage, figure 3), au détriment des troncs. Nous découpons donc l'image en $12 \times 16$ cases et gardons les meilleurs coins de chaque case, jusqu'à 3000 au total. Le seuil relatif est volontairement très bas ($10^{-6}$) : le tri se fait surtout à l'étape d'appariement.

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

L'erreur de profondeur croît avec le carré de la distance : $\delta Z \approx \frac{Z^2}{fB}\,\delta d$. Ici $fB \approx 101$ m·px, donc une erreur d'un demi-pixel coûte 12 cm à 5 m, 1,1 m à 15 m et 1,6 m à 18 m, la portée de la carte.

<figure><img src="figures/harris_matching.png"><figcaption>Figure 3. Réponse de Harris (rouge : coin, bleu : arête), coins retenus, et coins appariés colorés par leur profondeur.</figcaption></figure>

### III.2. De Harris à SGBM pour la carte

Les coins ont un défaut gênant pour l'évitement : ils sont rares sur les surfaces peu texturées. Un lampadaire ou un tronc lisse n'a par exemple que deux contours verticaux. Or, le long d'un contour, une seule des deux valeurs propres de $M$ est grande : la réponse $R$ est négative et Harris l'ignore. Un contour vertical suffit pourtant à mesurer une disparité, puisque celle-ci est horizontale.

C'est pour cette raison que nous sommes passés à une stéréo dense, qui cherche une disparité $D_p$ pour **chaque** pixel $p$. Prise pixel par pixel, la ressemblance est trop ambiguë : dans une zone unie, de nombreuses disparités conviennent aussi bien. *Semi-Global Matching* [[3]](#ref-3) lève cette ambiguïté en supposant que des pixels voisins ont, le plus souvent, des disparités proches. Il cherche à minimiser l'énergie

$$E(D) = \sum_p \Big( C(p, D_p) + \sum_{q \in N_p} P_1\,\mathbf{1}[|D_p - D_q| = 1] + \sum_{q \in N_p} P_2\,\mathbf{1}[|D_p - D_q| > 1] \Big),$$

où $N_p$ désigne les voisins de $p$. Le terme $C(p, d)$ mesure à quel point les pixels mis en correspondance par la disparité $d$ diffèrent (dans OpenCV, le coût de Birchfield-Tomasi, sommé sur un bloc). Les deux autres imposent la régularité : $P_1$, faible, pénalise peu une variation d'un pixel, ce qui autorise les surfaces inclinées ; $P_2$, plus élevé, pénalise les sauts de profondeur sans les interdire, ce qui préserve les bords des objets.

Minimiser exactement $E$ sur toute l'image est trop coûteux. On traite donc le problème le long de quelques directions $r$, où la programmation dynamique s'applique. On note $L_r(p,d)$ le coût d'un chemin qui arrive en $p$ dans la direction $r$ avec la disparité $d$ :

$$L_r(p,d) = C(p,d) + \min\!\Big(L_r(p{-}r,d),\; L_r(p{-}r,d{\pm}1)+P_1,\; \min_k L_r(p{-}r,k)+P_2\Big) - \min_k L_r(p{-}r,k).$$

Le dernier terme ne dépend pas de $d$ : il évite seulement que les coûts ne croissent le long du chemin. La disparité retenue est $D_p = \arg\min_d \sum_r L_r(p,d)$. Ainsi, une information fiable, par exemple le bord d'un tronc, se propage vers l'intérieur peu texturé.

**Réglages.** Nous utilisons l'implémentation d'OpenCV (mode `SGBM_3WAY`, blocs $5\times5$, $P_1 = 8\cdot 5^2$, $P_2 = 32\cdot 5^2$, contrôle gauche-droite à 1 px, test d'unicité à 10 %, filtre des petites composantes), sur des images réduites de moitié dans chaque dimension : quatre fois moins de pixels et deux fois moins de disparités à explorer. Nous cherchons 256 disparités en pleine résolution (128 en demi-résolution), soit des profondeurs à partir de $fB/256 \approx 0{,}40$ m. Sans précaution, SGBM ne donne rien sur une bande de gauche aussi large que l'intervalle de disparités, puisque l'homologue d'un pixel de cette bande peut sortir de l'image droite : nous ajoutons donc à gauche des deux images une marge noire de cette largeur, si bien que seuls les pixels dont l'homologue sort réellement de l'image restent sans estimation.

**Filtre de bords.** Aux bords des objets, SGBM étale la disparité de l'avant-plan sur quelques pixels du fond. Dans la carte, ces pixels deviennent des voxels fantômes, collés aux obstacles, qui referment les passages étroits. Nous retirons donc tout pixel situé à moins de 12 px d'un saut de disparité, défini comme un écart $\max - \min > 0{,}10 \max$ dans la fenêtre $25 \times 25$ qui l'entoure (dilatation et érosion morphologiques de la carte de disparité).

**Du pixel au voxel.** La carte de disparité est échantillonnée un pixel sur deux en ligne et en colonne, triangulée jusqu'à 18 m, puis les points sont regroupés par voxel : un voxel n'est retenu que s'il contient au moins 3 points de l'image, et il ne fournit qu'un point, leur moyenne. Dans la version finale, **SGBM est la seule source de la carte** ; la même carte de disparité sert aussi à la VIO, qui y lit la disparité de ses points suivis (III.5). Dans la version à coins, SGBM ne servait que jusqu'à 8 m et les coins appariés au-delà.

### III.3. Carte de voxels

L'espace est découpé en voxels de 20 cm, dans une boîte qui englobe le départ et la cible avec 16 m de marge, sur 10 m de haut. Chaque voxel porte un score de type log-vraisemblance $L$, nul au départ. Pour chaque point, on parcourt le rayon entre la caméra et le point par pas d'un demi-voxel : les voxels traversés reçoivent $-0{,}4$, celui du point $+0{,}85$, et $L$ est borné à $[-2 ; 3{,}5]$. Un voxel n'est mis à jour qu'une fois par image, comme libre et comme occupé, pour qu'une zone riche en points ne l'emporte pas sur les autres. Un voxel de score positif n'est plus abaissé par les rayons libres : nous préférons garder un obstacle fantôme plutôt que d'effacer un obstacle réel.

Un voxel est **occupé** si $L > 1{,}2$, ce qui demande deux impacts, donc deux images ; **libre** si $L < -0{,}6$, soit deux rayons ; **inconnu** sinon. Cette distinction est nécessaire car l'absence de points n'est pas une preuve de vide : un mur uni ou trop proche ne donne aucune disparité.

### III.4. Planification

À chaque image traitée (6 par seconde par défaut), la carte est lue dans la tranche d'altitude $[0{,}6 ; 4{,}4]$ m, puis A\* cherche un chemin du voxel où la VIO place le drone jusqu'à celui de la cible.

**Voxels interdits.** Sont interdits : les voxels occupés ; ceux dont le centre est à moins de $r = 0{,}24$ m d'un voxel occupé (rayon du drone 14 cm plus 10 cm de marge), la distance étant donnée par une transformée en distance euclidienne ; et les voxels inconnus à moins de 0,5 m d'un voxel occupé (option `r-unk`). Cette dernière règle ferme l'inconnu qui borde un obstacle : sans elle, l'A\* passait par l'inconnu collé aux murs, derrière l'arête d'une ouverture ou au fond d'une poche, là où le mur n'a simplement pas encore été vu. Les 26 voisins du drone sont toujours débloqués, sauf s'ils sont occupés, pour qu'il puisse repartir s'il frôle un obstacle.

**Coût.** A\* pondéré ($w = 3$, donc un chemin au plus trois fois plus cher que l'optimum) parcourt les 26 voisins de chaque voxel, avec l'heuristique euclidienne. Le coût d'un pas de $n$ vers $m$ est

$$c(n \to m) = \lVert n - m \rVert \,\Big(1 + 2\,\mathbf{1}_{\text{inconnu}}(m) + 8\,\max\!\big(0, 1 - \tfrac{d(m)}{1{,}5\,\text{m}}\big)^2 + 0{,}15\,\mathbf{1}_{\text{hors couloir}}(m) + 10\,\mathbf{1}_{\text{vertical}}\,\mathbf{1}_{\text{non libre}}(m)\Big),$$

où $d(m)$ est la distance à l'obstacle le plus proche. L'inconnu est donc permis mais trois fois plus cher que le libre ; avec $w = 3$, l'heuristique compte autant que ce coût, ce qui évite à l'A\* d'explorer tout l'inconnu autour de la ligne droite (IV.5). Le terme d'**hystérésis** (0,15) pénalise les voxels à plus de 4 voxels du chemin précédent : l'A\* ne change de route que si l'autre est nettement moins chère, ce qui évite au drone d'osciller entre deux ouvertures. Le dernier terme pénalise les pas qui montent ou descendent vers un voxel qui n'est pas franchement libre, à moins de 3 m du drone horizontalement : les caméras regardent devant elles, si bien que le plafond et le sol des poches restent inconnus et formaient une fausse issue.

**Replis.** S'il n'existe aucun chemin, l'A\* est relancé sans la règle `r-unk`. Si la cible est interdite ou toujours inaccessible, il vise le voxel libre le plus proche de la cible, à moins de 1 m, dans la même composante connexe que le drone (cinq candidats essayés par distance croissante) : dans les murs troués, la cible est parfois placée si près d'un mur que les voxels gonflés l'enferment. Faute de chemin, le drone s'arrête et tourne sur lui-même pour observer ; le vol est déclaré perdu après 20 s sans chemin.

La version de ces règles, appelée G, est le résultat de la lignée décrite en section IV.3.
"""

# %% [markdown]
r"""
### III.5. Localisation visuelle-inertielle

On cherche, pour chaque image $i$, la rotation $R_i$, la position $p_i$ et la vitesse $v_i$ du drone.

**Suivi des points : de KLT au flot dense**

La VIO suit au plus 700 points de la caméra gauche. La première version les suivait par Lucas-Kanade pyramidal (KLT, 3 niveaux, fenêtres $15\times15$), qui cherche le déplacement $\delta$ minimisant $\sum_W \big(J(x+\delta) - I(x)\big)^2$, par itérations de

$$\begin{pmatrix} \sum I_x^2 & \sum I_xI_y \\ \sum I_xI_y & \sum I_y^2 \end{pmatrix} \delta = \sum \big(I(x) - J(x+\delta)\big)\,\nabla I .$$

On reconnaît la matrice $M$ de Harris : un bon point à détecter est aussi un bon point à suivre. Mais le KLT ne regarde qu'une fenêtre par point, et notre rendu dégradé le gêne beaucoup : sur des séquences de vol, il ne garde que 45 % des points visibles d'une image à la suivante (erreur médiane 0,81 px), contre 91 % sans les effets de rendu. Le flou, le bruit et la compression, pris séparément, coûtent peu ; c'est leur cumul qui le fait décrocher.

La version finale utilise donc **DIS** (*Dense Inverse Search*) [[4]](#ref-4), un flot optique dense. DIS cherche, par descente de gradient inverse, le déplacement de petits patchs qui se chevauchent sur une grille, d'une pyramide grossière vers la fine, puis fusionne ces déplacements en un champ dense et le lisse par une régularisation variationnelle. Chaque point profite ainsi de l'information de ses voisins. Nous utilisons le préréglage `FAST` d'OpenCV :

1. le gyromètre donne la rotation caméra $R_{cc}$ entre les deux images ; l'image précédente est d'abord recalée par l'homographie de rotation $H = K R_{cc} K^{-1}$, pour que le flot restant soit petit ;
2. le flot dense est calculé, puis lu aux points par interpolation bilinéaire ;
3. un point est rejeté si le flot calculé en sens inverse ne le ramène pas à moins de 1 px de son départ, si l'écart photométrique moyen sur un patch $7\times7$ dépasse 0,15 (niveaux de gris dans $[0,1]$), ou s'il viole la géométrie épipolaire : RANSAC sur la matrice fondamentale (200 tirages, 8 points normalisés, distance de Sampson inférieure à 1 px) ;
4. les points perdus sont remplacés par des pixels à fort gradient (norme de Sobel) : on prend le maximum de chaque case de $7\times7$ pixels, puis les meilleurs, à plus de 15 px des points existants et au-dessus de 2 % du gradient maximal. Contrairement à Harris, un pixel de contour est accepté, puisque le flot dense le suit grâce à ses voisins.

Mesuré sur les mêmes séquences, DIS garde 72 % des points (erreur médiane 0,35 px) ; sans le recalage par le gyromètre, 53 % seulement. Les deux flots coûtent environ 14 ms par image.

**Stéréo des points suivis**

La disparité de chaque point suivi est lue dans la carte SGBM déjà calculée pour la carte (III.2), au pixel le plus proche. Un point dont la disparité est inconnue reste suivi, sans observation dans l'image droite. À sa première observation stéréo valide ($d \ge 1$ px, $Z \le 25$ m), il est triangulé, ce qui initialise sa position 3D.

**Préintégration IMU** 

Entre deux images, l'IMU fournit une quinzaine de mesures (100 Hz pour 6 images par seconde) de vitesse angulaire $\omega$ et de force spécifique $a$. Les intégrer dans le repère monde obligerait à tout recalculer dès que l'optimisation modifie $R_i$ ou $v_i$. On les accumule donc dans le repère de l'image $i$ :

$$\Delta R = \prod_k \mathrm{Exp}(\omega_k\,\delta t), \qquad \Delta v = \sum_k \Delta R_k\, a_k\,\delta t, \qquad \Delta p = \sum_k \big(\Delta v_k\,\delta t + \tfrac12 \Delta R_k\, a_k\,\delta t^2\big).$$

Ces quantités ne dépendent pas de l'état. Elles fournissent une prédiction de l'état suivant, puis un résidu à neuf composantes, pondéré par la covariance $\Sigma$ propagée pendant l'accumulation :

$$r_{\mathrm{IMU}} = \begin{pmatrix} \mathrm{Log}\big(\Delta R^\top R_i^\top R_j\big) \\ R_i^\top (v_j - v_i - g\,\Delta t) - \Delta v \\ R_i^\top (p_j - p_i - v_i \Delta t - \tfrac12 g\,\Delta t^2) - \Delta p \end{pmatrix}.$$

**Fenêtre glissante**

Les états des 15 dernières images clés, plus l'image courante, et les positions $P_l$ de tous les points vus au moins deux fois sont estimés ensemble, en minimisant

$$\sum_{i}\; \lVert r_{\mathrm{IMU}}^{i,i+1} \rVert^2_{\Sigma^{-1}} \;+\; \sum_{(i,l,c)} \rho\Big( \big\lVert \pi\big(R_{bc}^\top (R_i^\top (P_l - p_i) - p_{bc})\big) - z_{ilc} \big\rVert \Big),$$

où $c$ désigne la caméra (gauche ou droite), $\pi$ la projection, $z$ le pixel observé et $\rho$ la fonction de Huber de seuil 2 px, qui limite le poids des aberrants. La plus ancienne image de la fenêtre est fixe et sert de référence.

Le problème est résolu par Levenberg-Marquardt (10 itérations au plus, arrêt dès que le coût baisse de moins de 0,1 %). Il compte plus d'un millier de points 3D pour une quinzaine d'états, mais deux points n'interagissent jamais directement : le bloc $H_{ll}$ de la hessienne est diagonal par blocs $3\times3$. On élimine donc les points par **complément de Schur**,

$$\big(H_{pp} - H_{pl} H_{ll}^{-1} H_{lp}\big)\,\delta_p = -g_p + H_{pl} H_{ll}^{-1} g_l ,$$

et il ne reste à résoudre qu'un système de taille $9 \times 15 = 135$. Le complément est assemblé en numba, un bloc par couple (image, point) observé. Les points dont l'erreur de reprojection dépasse 3 px sont ensuite supprimés.

**Images clés** 

Une image devient clé si la parallaxe moyenne depuis la dernière clé dépasse 50 px, s'il reste trop peu de points communs (moins de 20 ou de 10 %), ou après 1 s. Sinon, elle est remplacée par la suivante et ses mesures IMU sont fusionnées.

**Boucle complète** 

Entre deux images (6 par seconde simulée par défaut), l'IMU propage l'état à 100 Hz. La pose estimée sert partout : pour placer les points dans la carte, comme départ de l'A\*, et pour la commande. Une erreur de localisation déforme donc aussi la carte.

<figure><img src="figures/klt.png"><figcaption>Figure 4. Suivi KLT (première version) entre deux images consécutives. Les segments relient l'ancienne position à la nouvelle ; les croix rouges violent la géométrie épipolaire.</figcaption></figure>
"""

# %% [markdown]
r"""
### III.6. Du chemin à la commande des moteurs

Le chemin de l'A\* est une suite de centres de voxels, recalculée à chaque image traitée, 6 fois par seconde par défaut. La commande, elle, est envoyée toutes les 10 ms, et les moteurs sont recalculés toutes les 2 ms. La figure 5 détaille les deux étages qui font le lien.

<figure><img src="figures/controle.png"><figcaption>Figure 5. Chaîne de contrôle : suivi du chemin (vision/follow.py) puis contrôleur de vol en cascade (mujoco_flight.py).</figcaption></figure>

**Suivi du chemin (100 Hz).** La fonction `follow` reçoit le dernier chemin, deux informations par point du chemin (le voxel est-il franchement libre ? à quelle distance est l'obstacle le plus proche ?), la position et le lacet estimés par la VIO, propagés par l'IMU depuis la dernière image. Elle renvoie une vitesse voulue dans le repère du drone et une vitesse de lacet.

1. *Point visé.* On cherche le point du chemin le plus proche du drone, puis le point situé 1,3 m plus loin le long du chemin (*lookahead*, comme dans la poursuite pure). Viser plus loin que la taille d'un voxel lisse les marches de la grille.

2. *Norme de la vitesse.* Elle est le minimum de plusieurs limites, avec $v_{\max} = 5$ m/s et une décélération de référence $a = 3$ m/s² :
    - $v_{\text{sûr}} = \sqrt{2a\,(d_{\text{libre}} - 0{,}8)}$, où $d_{\text{libre}}$ est la longueur de chemin jusqu'au premier voxel qui n'est pas franchement libre : le drone doit pouvoir s'arrêter 0,8 m avant l'inconnu. Si tout le chemin est libre, cette limite disparaît ;
    - une limite de proximité, qui décroît de $v_{\max}$ à 0,3 m/s quand la distance à l'obstacle le plus proche (mesurée au point du chemin le plus proche du drone) passe de 1,5 m à 0, appliquée avec un poids de 60 % : elle descend donc au plus à 2,2 m/s ;
    - une limite de courbure, $v \le \sqrt{4 / \kappa_{\max}}$, où $\kappa_{\max}$ est la plus grande courbure des 3 m de chemin à venir (cercles passant par trois points espacés de 0,75 m, sur le chemin lissé) : l'accélération latérale reste sous 4 m/s² ;
    - un plancher de 0,2 m/s, pour que le drone ne reste pas figé devant de l'inconnu.

3. *Direction et lacet.* La vitesse est dirigée vers le point visé, en 3D, la composante verticale étant bornée à 4 m/s. Le lacet visé est la direction horizontale du point visé, et $\dot\psi = 5\,e_\psi$ (en degrés par seconde, borné à 180 °/s), réduit à 45 °/s à l'arrêt : un pivot rapide sur place produit un flot énorme que la VIO suit mal. Comme les caméras ne regardent que devant, le drone doit **regarder là où il va** : la vitesse est multipliée par $\cos(e_\psi)^{1+8f}$, où $f$ passe de 0 à 1 quand la distance à l'obstacle le plus proche passe de 3 m à 0. Loin des obstacles, le drone tourne en avançant ; près d'eux, il tourne d'abord.

4. *Repère du drone et rayon devant.* La vitesse est exprimée en (avant, droite, haut) à l'aide du lacet. Enfin, un rayon est lancé dans la grille gonflée le long de l'axe avant du drone, jusqu'à $v_{\max}^2/2a + 1 \approx 5{,}2$ m : la vitesse avant est bornée par la distance de freinage jusqu'au premier voxel interdit, moins 1 m, avec un poids de 50 % : elle ne descend pas sous 2,5 m/s et ne peut donc pas arrêter le drone à elle seule. Cette limite protège d'un obstacle situé devant le drone mais hors du chemin, par exemple pendant un virage.

Sans chemin, la vitesse voulue est nulle et le drone tourne sur lui-même à 30 °/s pour observer. Le vol s'arrête quand la VIO place le drone à moins de 1 m de la cible.

**Contrôleur de vol en cascade (500 Hz).** Le drone est commandé en vitesse, comme le mode « assisté » d'un drone commercial. La vitesse voulue est d'abord ramenée dans le repère monde, et le lacet voulu $\psi_d$ est obtenu en intégrant $\dot\psi$, en restant à moins de 60° du lacet réel. Toutes les 2 ms (le pas de MuJoCo), le contrôleur calcule ensuite :

- une **accélération voulue** par une boucle PI sur la vitesse, $a = 8\,(v_d - v) + 0{,}8\!\int (v_d - v)$, l'intégrale (bornée à 2 m/s²) compensant la traînée ; la composante horizontale est bornée à 15 m/s² ;
- une **force voulue** $f = m\,(a + g)$, dont l'inclinaison est limitée à 40°, ce qui borne aussi le freinage à $g \tan 40° \approx 8$ m/s² ;
- une **attitude voulue** $R_d$ : son axe vertical $b_3 = f / \lVert f \rVert$ est la direction de la force, et son cap est $\psi_d$ ;
- les **couples**, par le contrôle géométrique sur $SO(3)$ de Lee *et al.* [[5]](#ref-5) : avec l'erreur d'attitude $e_R = \tfrac12 (R_d^\top R - R^\top R_d)^\vee$,

$$\tau = -K_R\,J e_R - K_\omega\,J\omega + \omega \times J\omega, \qquad K_R = 300,\; K_\omega = 30,$$

où $J$ est la matrice d'inertie, et la **poussée totale** $T = f \cdot R\,e_3$, projection de la force voulue sur l'axe vertical actuel du drone ;

- enfin les **quatre poussées** $u$ par le **mélangeur**, qui inverse la relation linéaire $(T, \tau_x, \tau_y, \tau_z) = A\,u$ donnée par la position des rotors et leur sens de rotation. Chaque moteur est borné à $[0 ; f_{\max}]$, $f_{\max}$ valant les trois quarts du poids. Écrêter chaque moteur séparément déforme toute la commande quand un moteur sature. Le mélangeur avec priorité (`MIX_PRIO`, actif par défaut) calcule d'abord les poussées qui donnent $T$, $\tau_x$ et $\tau_y$, puis ajoute la plus grande fraction du couple de lacet $\tau_z$ qui garde chaque moteur dans ses bornes. Le lacet, le moins urgent, cède donc la place à la poussée et à l'inclinaison.

Ce contrôleur utilise la vitesse, l'attitude et la vitesse angulaire vraies de MuJoCo, comme le ferait le contrôleur de vol embarqué d'un drone réel avec ses propres capteurs. La vision, elle, n'agit que par la vitesse et le lacet voulus, calculés à partir de la pose estimée.
"""

# %% [markdown]
r"""
## IV. Résultats

### IV.1. Protocole

La stéréo est évaluée sur 9 séquences de 30 paires d'images (trois par environnement), en comparant les profondeurs estimées au z-buffer.

Les vols sont lancés en campagnes sur les machines de l'École, quatre vols en parallèle par machine. Une graine du générateur aléatoire fixe la scène : la position des arbres en forêt, la disposition des murs et des ouvertures dans les murs troués, et les points de départ et d'arrivée en ville, où le décor est fixe. Chaque version est évaluée sur les graines 0 à 49 dans les trois environnements, soit 150 vols, à 6 images traitées par seconde, le budget visé pour le temps réel (IV.5). Le drone vole avec la pose estimée par la VIO. Un vol s'arrête quand la VIO place le drone à moins de 1 m de la cible, après 90 s, après 5 contacts, après 25 s d'immobilité ou après 20 s sans chemin. Il est compté réussi si la VIO a déclaré l'arrivée **et** si le drone est vraiment à moins de 1,5 m de la cible ; sinon, une arrivée déclarée est une « fausse arrivée ».

### IV.2. Comparaison des coins de Harris et de SGBM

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

À pixels identiques, les deux méthodes sont proches : l'erreur médiane de Harris est un peu plus faible, mais SGBM commet un peu moins de grosses erreurs. La différence essentielle est la couverture. Les coins mesurent moins de 1 % des pixels et manquent presque tous les objets fins, alors que SGBM en retrouve la majorité (figure 6). Sur l'ensemble des pixels que chaque méthode mesure, les coins restent plus précis (figure 7), car SGBM se prononce aussi sur des zones difficiles.

<figure><img src="figures/coins_vs_sgbm.png"><figcaption>Figure 6. Profondeur vraie, coins appariés et SGBM, en forêt (haut) et en ville (bas). Figure faite avant l'ajout de la marge à gauche : la bande de gauche n'y est pas mesurée par SGBM.</figcaption></figure>

<figure><img src="figures/erreur_disparite.png"><figcaption>Figure 7. Erreur médiane de disparité selon la profondeur, sur tous les pixels mesurés par chaque méthode.</figcaption></figure>

Cette couverture a un prix. Employé seul jusqu'à 15 m, sans filtre de bords, SGBM créait de 32 à 43 % de voxels occupés à tort ; c'est ce qui avait motivé, dans la version à coins, une carte mixte (SGBM jusqu'à 8 m, coins au-delà), qui ramenait ce taux entre 9 et 15 % et la part des voxels d'objets fins crus libres à 0,7 % en forêt et 1,1 % en ville, contre 8,9 % et 3,8 % avec les coins seuls. Dans la version finale, les coins ont disparu : SGBM remplit seule la carte jusqu'à 18 m, et ce sont le filtre de bords, le minimum de 3 pixels par voxel et les deux impacts exigés pour déclarer un voxel occupé qui limitent les fantômes. Ils n'ont pas disparu pour autant : sur quatre vols des murs troués examinés en détail, 27 à 37 % des voxels occupés sont à plus de 30 cm de la vraie surface (section IV.6).

Pour vérifier ce choix dans les conditions du vol, nous avons repris 10 images par environnement, prises pendant un vol de la version finale à plus de 1 m/s (graine 0, rendu dégradé actif), et appliqué les deux stéréos aux mêmes images (tableau 3). On compte cette fois tout ce qui entrerait dans la carte, c'est-à-dire les pixels estimés à moins de 18 m, et non plus seulement les pixels communs aux méthodes.

<div class="tab" markdown="1">

| | Murs | Forêt | Ville |
|---|---|---|---|
| Pixels mesurés, SGBM filtrée | 46 % | 25 % | 46 % |
| Pixels mesurés, SGBM sans filtre | 84 % | 87 % | 89 % |
| Pixels mesurés, Harris | 0,2 % | 0,2 % | 0,3 % |
| Erreur supérieure à 10 %, SGBM filtrée | 1,7 % | 5,9 % | 2,5 % |
| Erreur supérieure à 10 %, SGBM sans filtre | 4,4 % | 26,9 % | 12,2 % |
| Erreur supérieure à 10 %, Harris | 3,4 % | 22,5 % | 10,5 % |
| Trop proches, SGBM filtrée | 0,9 % | 5,5 % | 2,2 % |
| Trop proches, SGBM sans filtre | 1,9 % | 17,5 % | 8,6 % |
| Trop proches, Harris | 2,6 % | 17,4 % | 9,0 % |
| Temps par image, SGBM filtrée (ms) | 33 | 31 | 32 |
| Temps par image, SGBM sans filtre (ms) | 18 | 19 | 19 |
| Temps par image, Harris (ms) | 54 | 51 | 53 |

<p class="legende">Tableau 3. Stéréo sur 10 images prises en vol par environnement, comparée au z-buffer. Pixels mesurés : part des pixels à moins de 18 m qui reçoivent une profondeur ; les erreurs portent sur les pixels estimés à moins de 18 m ; un point est trop proche s'il est placé à moins de 90 % de sa vraie distance. Harris : 3000 coins au plus, appariement ZNCC (III.1). Temps mesurés sur un PC, un calcul à la fois.</p>
</div>

Sur ces images de vol, les coins ne sont pas plus fiables que SGBM : en forêt et en ville, ils placent autant de points trop près que SGBM sans filtre, probablement sur les silhouettes des troncs et des façades, où la fenêtre de corrélation mélange l'avant-plan et le fond. Le filtre de bords divise ces fantômes par deux à quatre et ramène les grosses erreurs sous 6 %, au prix d'environ la moitié des pixels mesurés (les trois quarts en forêt, où les bords sont partout). SGBM filtrée est la meilleure des trois options dans les trois environnements. En vol, deux réglages plus permissifs du filtre (saut de 0,20 avec 12 px de bord, ou de 0,15 avec 8 px) ne réussissent que 23 vols sur 40 dans les murs (graines 0 à 39), contre 35 pour le réglage retenu (0,10 et 12 px, avec $w = 2$).

### IV.3. Navigation

Le tableau 4 et la figure 8 retracent la lignée des versions du planificateur. Chaque version ajoute une règle à la précédente ; toutes ont été évaluées sur les mêmes 50 graines dans les trois environnements.

<div class="tab" markdown="1">

| Version | Ajout | Murs | Forêt | Ville |
|---|---|---|---|---|
| base | réglages de III.4 sans les options ci-dessous, inconnu à 0,35, $w = 2$ | 8/50 | 46/50 | 49/50 |
| A | coût de l'inconnu porté à 2 | 8/50 | 50/50 | 48/50 |
| C | + inconnu interdit à moins de 0,5 m d'un obstacle (`r-unk`), repli sans | 34/50 | 50/50 | 49/50 |
| F | + coût 10 pour monter ou descendre vers l'inconnu, à moins de 3 m | 40/50 | 48/50 | 49/50 |
| G ($w = 2$) | + repli de cible (voxel libre à moins de 1 m) | 42/50 | 49/50 | 49/50 |
| **G** | + A\* plus glouton, $w = 3$ | **39/50** | **47/50** | **49/50** |

<p class="legende">Tableau 4. Vols réussis par version (graines 0 à 49, 6 images par seconde). La version retenue, G, passe à $w = 3$ pour le temps de calcul (IV.5).</p>
</div>

<figure><img src="figures/reussite_versions.png" style="width:85%"><figcaption>Figure 8. Taux de réussite selon la version et l'environnement (50 vols chacun), avec l'intervalle de confiance de Wilson à 95 %. G est la version retenue ($w = 3$).</figcaption></figure>

En forêt et en ville, toutes les versions réussissent au moins 46 vols sur 50 : les règles ajoutées visent les murs troués, où se concentrent les échecs. Le coût de l'inconnu seul (A) n'y change rien (8 vols sur 50, comme la base) ; le saut principal vient de `r-unk` (C). En base et en A, 35 et 36 des 42 échecs sont des immobilisations dans une poche en cul-de-sac (figure 9) : le drone s'y engage tôt, découvre le fond, puis n'en ressort plus. Avec `r-unk`, l'inconnu qui longe les murs devient interdit et le drone entre beaucoup plus rarement dans ces poches. Dans les poches restantes, le chemin sortait par le plafond ou le sol, jamais observés puisque les caméras regardent devant : c'est ce que corrige le coût vertical (F). Le repli de cible règle enfin les graines où la cible, placée 2,5 m derrière le dernier mur, était enfermée par les voxels gonflés de ce mur. Passer de $w = 2$ à $w = 3$ coûte trois vols dans les murs et deux en forêt, mais divise le temps de l'A\* par deux à cinq (IV.5) : nous avons retenu ce compromis.

Avec 50 vols, l'intervalle de confiance reste large (65 à 87 % pour G dans les murs), et deux vols identiques peuvent diverger : l'ordre des calculs parallèles (SGBM, DIS, numba) change les arrondis, et la boucle fermée amplifie ces écarts. D'une campagne à l'autre, nous avons mesuré un écart de deux à trois vols, et des valeurs voisines de $w$ le confirment (37 vols sur 50 dans les murs avec $w = 2{,}75$, 39 avec 3, 37 avec 4). Plusieurs variantes testées ensuite (anti-stagnation, recul, portée réduite à 15 m) n'ont pas fait mieux que ce bruit de façon convaincante et n'ont pas été retenues.

<figure><img src="figures/causes_echec.png" style="width:70%"><figcaption>Figure 9. Causes d'échec dans les murs troués selon la version (en nombre de vols, sur 50).</figcaption></figure>

Les onze échecs de G dans les murs sont des vols trop longs (7) ou des immobilisations (4), sans aucun contact : le drone reste coincé dans une poche de murs, ou tourne face à un mur trop proche, sur lequel SGBM ne mesure presque rien ; la VIO, privée de points stéréo, dérive alors de plusieurs mètres (IV.4). En forêt, les trois échecs sont des fausses arrivées : la VIO a dérivé et le drone s'arrête à environ 2 m de la cible. L'unique échec en ville est une immobilisation. Avec la pose vraie à la place de la VIO, G ($w = 2$) réussit autant de vols dans les murs (42 sur 50) et tous en forêt et en ville : les échecs des murs viennent de la carte et du planificateur, pas de la localisation. Aucun contact n'a été compté sur l'ensemble de ces campagnes (environ 1600 vols). Ce compteur ne voit toutefois que les interpénétrations : nous avons observé quelques vols où le drone pousse contre un mur à moins de 2 cm sans que le contact soit compté.

<figure><img src="figures/vol_vslam.png"><figcaption>Figure 10. Vol en forêt avec la pose estimée : image et points suivis, vue extérieure, carte vue de dessus avec le chemin A*, la trajectoire vraie et la trajectoire estimée.</figcaption></figure>

### IV.4. Localisation

Le passage du KLT à DIS a d'abord été évalué sur 5 vols par environnement (graines 0 à 4) : en forêt, 5 vols réussis sur 5 au lieu de 3, et une erreur médiane de 50 cm au lieu de 84 ; dans les murs, 20 cm au lieu de 33. Sur 50 vols, l'ancienne chaîne à coins (VIO Harris, KLT et ZNCC, carte des coins et SGBM jusqu'à 8 m, `--front coins`) ne réussit que 18 vols dans les murs, 43 en forêt et 48 en ville, contre 42, 49 et 49 pour la chaîne finale avec le même planificateur ($w = 2$). Le tableau 5 donne l'erreur de la VIO finale sur la campagne.

<div class="tab" markdown="1">

| | Vols | Distance parcourue | RMSE de position | Erreur finale / distance |
|---|---|---|---|---|
| Murs | 50 | 74 m | 21 cm | 0,45 % (max 1,1 % hors 2 vols) |
| Forêt | 50 | 62 m | 55 cm | 1,6 % (max 3,9 %) |
| Ville | 50 | 34 m | 18 cm | 0,9 % (max 2,1 %) |

<p class="legende">Tableau 5. Erreur de la VIO utilisée pour voler, version G (médianes sur les vols ; max : pire vol).</p>
</div>

<figure><img src="figures/erreur_vio.png" style="width:85%"><figcaption>Figure 11. Distribution de l'erreur de la VIO par environnement (version G, 50 vols ; deux vols décrochés sont retirés du graphique de RMSE).</figcaption></figure>

La forêt est l'environnement le plus difficile pour la VIO : le feuillage, les motifs répétitifs et le flou de mouvement gênent le suivi, et les points sont renouvelés sans cesse. Dans les murs, l'erreur est faible en médiane, mais quelques vols décrochent quand le drone fait face à un mur à moins d'un mètre : la carte de disparité y est presque vide et presque aucun point suivi n'a de profondeur. Deux vols (graines 39 et 40) en sont l'exemple extrême : immobilisé face à un mur, le drone voit son estimation dériver jusqu'à 10 et 53 m, pour une RMSE de 3,6 et 16,8 m ; ils sont retirés du graphique de RMSE de la figure 11 pour qu'il reste lisible.

### IV.5. Temps de calcul

Le budget visé est de 6 images par seconde, soit 167 ms par image hors rendu. Les campagnes faisant voler quatre drones en parallèle par machine, les temps ont été mesurés à part : 10 vols par environnement (graines 0 à 9, version G), un seul à la fois, sur un Intel i7-14700K, numba limité à 6 threads et OpenCV à 1. Les médianes par image sont de 113 ms dans les murs, 131 ms en forêt et 98 ms en ville, donc dans le budget partout (figure 12). SGBM (24 à 27 ms) et la VIO (25 à 32 ms) pèsent peu ; le premier poste est la classification (36 ms, 64 ms en forêt), qui recalcule la transformée en distance sur toute la carte à chaque image. Une version limitée à une fenêtre de 8 m autour du drone existe (`--no-classify-classique`), mais elle n'a pas été évaluée.

<figure><img src="figures/temps_calcul.png" style="width:75%"><figcaption>Figure 12. Temps médian par image et par étape, hors rendu (version G, 10 vols par environnement, un vol à la fois par machine).</figcaption></figure>

Le poids $w$ de l'A\* compte beaucoup. Avec $w = 2$, les médianes étaient de 153, 256 et 138 ms, et l'A\* seul prenait 400 à 500 ms par image en début de vol en forêt, où la cible est à près de 60 m. Son temps croît plus vite que la distance à la cible : l'inconnu coûte 3 par mètre alors que l'heuristique n'en compte que $w = 2$, si bien que l'A\* explore tout un volume autour de la ligne droite. Avec $w = 3$, l'heuristique égale le coût de l'inconnu, et le temps moyen de l'A\* en forêt tombe de 169 à 32 ms. Ne relancer l'A\* qu'une image sur deux ou trois divisait la moyenne d'autant, mais laissait des images à 400 ms. La simulation attend la fin du calcul au lieu de modéliser cette latence.

### IV.6. Limites

Le nombre de vols reste modeste au regard de la variabilité d'un vol à l'autre : un écart de deux ou trois vols sur 50 entre deux réglages n'est pas significatif. La carte garde des voxels fantômes : sur quatre vols des murs examinés en détail, 27 à 37 % des voxels occupés étaient à plus de 30 cm de la vraie surface, surtout en hauteur, et ils peuvent fermer une ouverture réelle. Un voxel touché n'étant jamais effacé, ces erreurs s'accumulent ; une variante qui les efface par les rayons libres (trois rayons suffisent) a nettement dégradé les résultats (12 vols réussis sur 40, combinée à une portée de 15 m, qui seule ne change rien). Le point de départ est connu, les biais de l'IMU sont nuls, les caméras parfaitement calibrées et le contrôleur de vol utilise l'état vrai, ce qui est plus favorable que la réalité.

## V. Pour aller plus loin

Les deux caméras ne voient que devant le drone : le plafond et le sol des poches des murs troués ne sont jamais observés, et face à un mur trop proche la paire ne mesure presque rien. Ajouter des caméras, notamment vers le haut et vers le bas, couvrirait ces zones, au prix d'un temps de calcul plus élevé : chaque caméra ajoute un rendu, un traitement d'image et une mise à jour de la carte, alors que la chaîne doit déjà tenir dans 167 ms par image.

Une autre piste serait de remplacer certaines briques par des réseaux de neurones : la stéréo, le suivi de points, voire tout le passage des images à la commande, appris à partir de vols réussis. Dans notre simulateur, ces réseaux fonctionneraient sans doute bien, mais ce résultat voudrait dire peu de chose : nos environnements sont peu variés (trois types de scènes, des textures et des objets qui se répètent), et un réseau entraîné et évalué sur ces mêmes scènes pourrait en apprendre les particularités plutôt que la géométrie. Il faudrait des scènes beaucoup plus diverses, ou de vraies images, pour savoir s'il généralise. Nous avons surtout préféré construire une chaîne fondée sur les méthodes du cours, dont chaque étape se comprend et se mesure, plutôt qu'une boîte noire dont il serait difficile d'expliquer les erreurs.
"""

# %% [markdown]
r"""
## Références

<p id="ref-1">[1] T. Qin, P. Li et S. Shen. VINS-Mono: A Robust and Versatile Monocular Visual-Inertial State Estimator. <em>IEEE Transactions on Robotics</em>, 34(4), 2018. arXiv:1708.03852.</p>
<p id="ref-2">[2] Cours CSC_51073, Analyse d'Image et Vision par Ordinateur.</p>
<p id="ref-3">[3] H. Hirschmüller. Stereo Processing by Semiglobal Matching and Mutual Information. <em>IEEE TPAMI</em>, 30(2), 2008.</p>
<p id="ref-4">[4] T. Kroeger, R. Timofte, D. Dai et L. Van Gool. Fast Optical Flow using Dense Inverse Search. <em>ECCV</em>, 2016.</p>
<p id="ref-5">[5] T. Lee, M. Leok et N. H. McClamroch. Geometric Tracking Control of a Quadrotor UAV on SE(3). <em>IEEE Conference on Decision and Control</em>, 2010.</p>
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
