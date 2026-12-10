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

Dans un premier temps, notre objectif était d'être capable d'atteindre la cible en évitant les obstacles, avec la pose du drone donnée à tout instant par le simulateur. Il s'agit d'une forme de « triche » car le drone sait en permanence, et exactement, où il se trouve.

Dans un second temps, nous avons souhaité que notre drone puisse se localiser lui-même, sans cette information, pour être plus proche de la réalité. Nous avons donc remplacé la pose du simulateur par une pose estimée à partir des images et de l'IMU, par une méthode de type SLAM inspirée de VINS-Mono [[1]](#ref-1), plus précisément une odométrie visuelle-inertielle (VIO). La pose vraie ne sert alors plus qu'à fixer le point de départ et à mesurer l'erreur.

Dans un troisième temps, nous avons remplacé les briques qui limitaient le système. Le rendu volontairement dégradé (flou, bruit, compression) faisait décrocher le suivi de coins : il est remplacé par un flot optique dense (DIS [[4]](#ref-4)). Les coins ratent les objets fins : la carte est désormais remplie par une stéréo dense (SGBM [[3]](#ref-3)). Enfin, le planificateur a été amélioré pas à pas, chaque version étant évaluée sur 50 vols par environnement (section III.3).

Nous nous appuyons sur les méthodes vues en cours [[2]](#ref-2) (détecteur de Harris, corrélation le long des lignes épipolaires, triangulation, algorithme des huit points et RANSAC), sur deux algorithmes disponibles dans OpenCV, SGBM [[3]](#ref-3) pour la stéréo dense et DIS [[4]](#ref-4) pour le flot optique, et sur le contrôle géométrique sur $SO(3)$ de Lee *et al.* [[5]](#ref-5) pour le contrôleur de vol. Nous avons aussi utilisé des outils d'IA, en plus de la construction de l'environnement de simulation (I.3) : pour des conseils sur le choix des méthodes et leur implémentation, pour optimiser le code, notamment avec numba, et pour lancer et dépouiller les campagnes de vols.


### I.3. Environnement de simulation

L'environnement de vol a été construit, avec l'aide d'outils d'IA, autour de MuJoCo pour la dynamique (quadrotor de 377 g à l'échelle d'un DJI Avata 2, chocs compris) et de moderngl pour les images. Il n'est pas le sujet de ce rapport ; nous en retenons uniquement ce qui concerne la vision et le contrôle :

- deux caméras parallèles, fixées au châssis, base $B = 18$ cm, images de $865 \times 650$ pixels, champ vertical de 60°, donc focale $f \approx 563$ px : la paire est rectifiée par construction ;
- un rendu volontairement dégradé : bruit de capteur, flou de mouvement, exposition automatique, ombres portées, compression JPEG ;
- une IMU simulée à 100 Hz, à partir de l'état MuJoCo, avec un bruit blanc dont l'écart-type vaut 5 % de l'amplitude du signal, et sans biais ;
- une profondeur vraie par pixel (z-buffer), qui ne sert qu'à l'évaluation ;
- trois environnements principaux (figure 1) : des **murs troués**, où il faut trouver les ouvertures, une **forêt** dense, et une **ville** avec des objets fins comme les lampadaires.

<figure><img src="figures/environnements.png"><figcaption>Figure 1. Les trois environnements, vus par la caméra gauche du drone.</figcaption></figure>
"""

# %% [markdown]
r"""
## II. Méthodes

### II.1. Premier temps

La figure 2 donne la structure du système. À chaque image, la vision stéréo calcule des points 3D dans le repère de la caméra. La pose du drone permet de les placer dans le repère monde pour mettre à jour une carte de voxels, dans laquelle l'A\* cherche un chemin vers la cible ; le contrôleur transforme ensuite ce chemin en commandes pour les moteurs. Dans ce premier temps, la pose est donnée par le simulateur ; dans la version finale, elle est estimée par la VIO (II.5). Nous décrivons ici la vision de ce premier temps : des coins de Harris appariés entre les deux caméras, puis triangulés.

<figure><img src="figures/structure.png"><figcaption>Figure 2. Structure simplifiée du système.</figcaption></figure>

Cette première version reste disponible (`scripts/voler.py --front coins --stereo coins --pose vraie`), et sa stéréo sert de point de comparaison en section III.2.

**Détection de coins** 

Après un lissage gaussien ($\sigma_d = 1$), on utilise les gradients de Sobel pour obtenir en chaque pixel la matrice d'autocorrélation, sommée sur une fenêtre de $7 \times 7$ pixels (fonction `cornerHarris` d'OpenCV, utilisée par défaut ; notre version, qui pondère cette somme par une gaussienne de largeur voisine, $\sigma_i = 1{,}5$, reste disponible), puis on calcule la réponse de Harris :

$$M = \sum_{W} w \begin{pmatrix} I_x^2 & I_xI_y \\ I_xI_y & I_y^2 \end{pmatrix}, \qquad R = \det M - k\,(\operatorname{tr} M)^2, \quad k = 0{,}04.$$

Un même coin produit une réponse élevée sur plusieurs pixels voisins. On ne garde donc que les maxima locaux de $R$ : un pixel est retenu si sa réponse est la plus grande dans le carré de $5 \times 5$ pixels centré sur lui, et si elle dépasse un seuil proportionnel au maximum de $R$ sur l'image. En ne gardant ensuite que les meilleures réponses de l'image entière, on concentrerait les points sur les zones les plus contrastées (le feuillage, figure 3), au détriment des troncs. Nous découpons donc l'image en $12 \times 16$ cases et gardons les meilleurs coins de chaque case, jusqu'à 3000 au total. Le seuil relatif est volontairement très bas ($10^{-6}$) : le tri se fait surtout à l'étape d'appariement.

**Appariement entre les deux caméras** 

On suppose les deux caméras identiques, parfaitement calibrées (sans distorsion), parallèles et décalées horizontalement de $B$ : la paire est donc rectifiée, et un point situé en $(u, v)$ dans l'image gauche a son correspondant sur la même ligne de l'image droite, en $(u - d, v)$, où $d$ est la disparité. Pour chaque coin de gauche, on parcourt les disparités de 1 à 120 px, ce qui correspond à des profondeurs supérieures à environ 0,85 m. Le coin est ainsi comparé à tous les pixels de cet intervalle, et pas seulement aux coins détectés à droite : on ne perd pas un point parce que le détecteur l'a manqué dans cette image.

La ressemblance est mesurée sur des fenêtres $11 \times 11$ par corrélation croisée normalisée et centrée (ZNCC), insensible à un changement affine de luminosité (de gain positif) entre les deux images. On en tire le coût $c(d) = 2 - 2\,\mathrm{ZNCC}(d)$, qui est la distance au carré entre les deux fenêtres une fois centrées et normalisées : il vaut 0 pour des fenêtres identiques. La disparité retenue est celle de coût minimal, à condition de passer quatre tests :

- **ressemblance** : la ZNCC est supérieure à 0,8 ;
- **unicité** : $c_1 \le 0{,}6\, c_2$, où $c_1$ est le coût minimal et $c_2$ le meilleur coût à plus de 2 px de ce minimum. Ce test écarte les appariements ambigus, typiques des motifs répétitifs ;
- **minimum intérieur** : le minimum n'est pas au bord de l'intervalle de recherche, où rien ne garantit qu'il s'agit d'un vrai minimum ;
- **cohérence gauche-droite** : en repartant du point trouvé à droite, la recherche dans l'image gauche redonne la même disparité à 1 px près.

La disparité est enfin affinée sous le pixel, en prenant le minimum de la parabole qui passe par le coût minimal et ses deux voisins. Ces réglages sont ceux de la carte ; pour les points suivis par la VIO de cette version (II.5), le test d'unicité est moins strict ($c_1 \le 0{,}8\, c_2$) et la recherche va jusqu'à 160 px.

**Triangulation** 

Avec une paire rectifiée, elle se fait directement :

$$Z = \frac{fB}{d}, \qquad X = \frac{(u-c_x)Z}{f}, \qquad Y = \frac{(v-c_y)Z}{f}, \qquad P_w = R_{wc}\,(X,Y,Z)^\top + C.$$

L'erreur de profondeur croît avec le carré de la distance : $\delta Z \approx \frac{Z^2}{fB}\,\delta d$. Ici $fB \approx 101$ m·px, donc une erreur d'un demi-pixel coûte 12 cm à 5 m, 1,1 m à 15 m et 1,6 m à 18 m, la portée de la carte.

<figure><img src="figures/harris_matching.png"><figcaption>Figure 3. Réponse de Harris (rouge : coin, bleu : arête), coins retenus, et coins appariés colorés par leur profondeur.</figcaption></figure>

### II.2. De Harris à SGBM pour la carte

Les coins ont un défaut gênant pour l'évitement : ils sont rares sur les surfaces peu texturées. Un lampadaire ou un tronc lisse n'a par exemple que deux contours verticaux. Or, le long d'un contour, une seule des deux valeurs propres de $M$ est grande : la réponse $R$ est négative et Harris l'ignore. Un contour vertical suffit pourtant à mesurer une disparité, puisque celle-ci est horizontale.

C'est pour cette raison que nous sommes passés à une stéréo dense, qui cherche une disparité $D_p$ pour **chaque** pixel $p$. Prise pixel par pixel, la ressemblance est trop ambiguë : dans une zone unie, de nombreuses disparités conviennent aussi bien. *Semi-Global Matching* [[3]](#ref-3) lève cette ambiguïté en supposant que des pixels voisins ont, le plus souvent, des disparités proches. Il cherche à minimiser l'énergie

$$E(D) = \sum_p \Big( C(p, D_p) + \sum_{q \in N_p} P_1\,\mathbf{1}[|D_p - D_q| = 1] + \sum_{q \in N_p} P_2\,\mathbf{1}[|D_p - D_q| > 1] \Big),$$

où $N_p$ désigne les voisins de $p$. Le terme $C(p, d)$ mesure à quel point les pixels mis en correspondance par la disparité $d$ diffèrent (dans OpenCV, le coût de Birchfield-Tomasi, sommé sur un bloc). Les deux autres imposent la régularité : $P_1$, faible, pénalise peu une variation d'un pixel, ce qui autorise les surfaces inclinées ; $P_2$, plus élevé, pénalise les sauts de profondeur sans les interdire, ce qui préserve les bords des objets.

Minimiser exactement $E$ sur toute l'image est trop coûteux. On traite donc le problème le long de quelques directions $r$, où la programmation dynamique s'applique. On note $L_r(p,d)$ le coût d'un chemin qui arrive en $p$ dans la direction $r$ avec la disparité $d$ :

$$L_r(p,d) = C(p,d) + \min\!\Big(L_r(p{-}r,d),\; L_r(p{-}r,d{\pm}1)+P_1,\; \min_k L_r(p{-}r,k)+P_2\Big) - \min_k L_r(p{-}r,k).$$

Le dernier terme ne dépend pas de $d$ : il évite seulement que les coûts ne croissent le long du chemin. La disparité retenue est $D_p = \arg\min_d \sum_r L_r(p,d)$. Ainsi, une information fiable, par exemple le bord d'un tronc, se propage vers l'intérieur peu texturé.

**Réglages.** Nous utilisons l'implémentation d'OpenCV (mode `SGBM_3WAY`, blocs $5\times5$, $P_1 = 8\cdot 5^2$, $P_2 = 32\cdot 5^2$, contrôle gauche-droite à 1 px en demi-résolution, soit 2 px en pleine résolution, test d'unicité à 10 %, filtre des petites composantes), sur des images réduites de moitié dans chaque dimension (moyenne de chaque bloc de 2×2 pixels) : quatre fois moins de pixels et deux fois moins de disparités à explorer. Nous cherchons 256 disparités en pleine résolution (128 en demi-résolution), soit des profondeurs à partir de $fB/256 \approx 0{,}40$ m. Sans précaution, SGBM ne donne rien sur une bande de gauche aussi large que l'intervalle de disparités, puisque l'homologue d'un pixel de cette bande peut sortir de l'image droite : nous ajoutons donc à gauche des deux images une marge noire de cette largeur, si bien que seuls les pixels dont l'homologue sort réellement de l'image restent sans estimation.

**Filtre de bords.** Aux bords des objets, SGBM étale la disparité de l'avant-plan sur quelques pixels du fond. Dans la carte, ces pixels deviennent des voxels fantômes, collés aux obstacles, qui referment les passages étroits. Nous retirons donc tout pixel situé à moins de 12 px d'un saut de disparité, défini comme un écart $\max - \min > 0{,}10 \max$ dans la fenêtre $25 \times 25$ qui l'entoure (dilatation et érosion morphologiques de la carte de disparité).

**Du pixel au voxel.** La carte de disparité est échantillonnée un pixel sur deux en ligne et en colonne (ce qui revient à garder chaque pixel calculé en demi-résolution), triangulée jusqu'à 18 m, puis les points sont regroupés par voxel : un voxel n'est retenu que s'il contient au moins 3 points de l'image, et il ne fournit qu'un point, leur moyenne : on limite ainsi le nombre de rayons à lancer pour mettre à jour la carte (II.3), et un pixel isolé et faux ne crée pas d'obstacle. Dans la version finale, **SGBM est la seule source de la carte** ; la même carte de disparité sert aussi à la VIO, qui y lit la disparité de ses points suivis (II.5). Dans la version à coins, SGBM ne servait que jusqu'à 8 m et les coins appariés au-delà.

### II.3. Carte de voxels

L'espace est découpé en voxels de 20 cm, dans une boîte qui englobe le départ et la cible avec 16 m de marge, sur 10 m de haut. Chaque voxel porte un score de type log-vraisemblance $L$, nul au départ. Pour chaque point, on parcourt le rayon entre la caméra et le point par pas d'un demi-voxel : les voxels traversés reçoivent $-0{,}4$, celui du point $+0{,}85$, et $L$ est borné à $[-2 ; 3{,}5]$. Un voxel n'est mis à jour qu'une fois par image, comme libre et comme occupé, pour qu'une zone riche en points ne l'emporte pas sur les autres. Un voxel de score positif n'est plus abaissé par les rayons libres : nous préférons garder un obstacle fantôme plutôt que d'effacer un obstacle réel. Laisser les rayons libres abaisser ces voxels n'aide pas : 26 vols réussis sur 50 dans les murs au lieu de 39 (tableau 2, V1), et 28 si en plus chaque point compte (V2) ; le drone y reste souvent immobile (11 et 16 vols).

Un voxel est **occupé** si $L > 1{,}2$, ce qui demande deux impacts, donc deux images, pour un voxel jamais observé (jusqu'à quatre s'il a d'abord été vu libre, à $L = -2$) ; **libre** si $L < -0{,}6$, soit deux rayons ; **inconnu** sinon. Cette distinction est nécessaire car l'absence de points n'est pas une preuve de vide : un mur uni ou trop proche ne donne aucune disparité.

### II.4. Planification

À chaque image traitée (6 par seconde par défaut), la carte est lue dans la tranche d'altitude $[0{,}6 ; 4{,}4]$ m, puis A\* cherche un chemin du voxel où la VIO place le drone jusqu'à celui de la cible.

**Voxels interdits.** Sont interdits : les voxels occupés ; ceux dont le centre est à moins de $r = 0{,}24$ m du centre d'un voxel occupé (rayon du drone 14 cm plus 10 cm de marge ; comme les distances entre centres valent 0,20, 0,28, 0,35 m, etc., seuls les six voisins par face d'un voxel occupé sont en fait interdits, et en diagonale la marge au bord du voxel occupé peut tomber à zéro : c'est surtout le coût de proximité, ci-dessous, qui écarte le drone des obstacles) ; et les voxels inconnus à moins de 0,5 m d'un voxel occupé (option `r-unk`). Cette dernière règle ferme l'inconnu qui borde un obstacle : sans elle, l'A\* passait par l'inconnu collé aux murs, derrière l'arête d'une ouverture ou au fond d'une poche, là où le mur n'a simplement pas encore été vu. Les 26 voisins du drone sont toujours débloqués, sauf s'ils sont occupés, pour qu'il puisse repartir s'il frôle un obstacle.

**Coût.** A\* pondéré ($w = 3$, donc un chemin au plus trois fois plus cher que l'optimum) parcourt les 26 voisins de chaque voxel, avec l'heuristique euclidienne. Le coût d'un pas de $n$ vers $m$ est

$$c(n \to m) = \lVert n - m \rVert \,\Big(1 + 2\,\mathbf{1}_{\text{inconnu}}(m) + 8\,\max\!\big(0, 1 - \tfrac{d(m)}{1{,}5\,\text{m}}\big)^2 + 0{,}15\,\mathbf{1}_{\text{hors couloir}}(m) + 10\,\mathbf{1}_{\text{vertical}}\,\mathbf{1}_{\text{non libre}}(m)\Big),$$

où $d(m)$ est la distance à l'obstacle le plus proche, recalculée à chaque image par une transformée en distance sur toute la carte ; cette étape, qui fixe aussi l'état de chaque voxel et les voxels interdits, est appelée classification en III.5. L'inconnu est donc permis mais trois fois plus cher que le libre ; le choix de $w = 3$ est discuté en III.5. Le terme d'**hystérésis** (0,15) pénalise les voxels à plus de 4 voxels du chemin précédent : l'A\* ne change de route que si l'autre est nettement moins chère, ce qui évite au drone d'osciller entre deux ouvertures. Le dernier terme pénalise les pas qui montent ou descendent vers un voxel qui n'est pas franchement libre, dans un carré horizontal de 3 m de demi-côté centré sur le drone : les caméras regardent devant elles, si bien que le plafond et le sol des poches restent inconnus et formaient une fausse issue.

**Replis.** S'il n'existe aucun chemin, l'A\* est relancé sans la règle `r-unk`. Si la cible est interdite (dès le premier essai) ou reste inaccessible, il vise à la place le voxel non interdit (libre ou inconnu) le plus proche de la cible, à moins de 1 m, dans la même composante connexe que le drone (cinq candidats essayés par distance croissante) : dans les murs troués, la cible est parfois placée si près d'un mur que les voxels gonflés l'enferment. Faute de chemin, le drone s'arrête et tourne sur lui-même pour observer ; le vol est déclaré perdu après 20 s sans chemin.

La version de ces règles, appelée G, est le résultat de la lignée décrite en section III.3.
"""

# %% [markdown]
r"""
### II.5. Localisation visuelle-inertielle

On cherche, pour chaque image $i$, la rotation $R_i$, la position $p_i$ et la vitesse $v_i$ du drone. Nous suivons le schéma de VINS-Mono [[1]](#ref-1), qui associe une caméra et une IMU : la caméra dérive peu mais décroche si l'image est floue, l'IMU mesure le mouvement à haute fréquence mais sa double intégration dérive vite. On suit des points d'image en image, on préintègre les mesures de l'IMU entre deux images, puis on estime ensemble les derniers états et les points 3D par une optimisation sur une fenêtre glissante. VINS-Mono n'utilise qu'une caméra ; pour exploiter la paire stéréo, nous nous sommes inspirés de son extension VINS-Fusion. Nous indiquons au fil du texte ce que nous avons changé.

**Suivi des points : de KLT au flot dense**

La VIO suit au plus 700 points de la caméra gauche. La première version les suivait, comme VINS-Mono, par Lucas-Kanade pyramidal (KLT, 3 niveaux, fenêtres $15\times15$), qui cherche le déplacement $\delta$ minimisant $\sum_W \big(J(x+\delta) - I(x)\big)^2$, par itérations de

$$\begin{pmatrix} \sum I_x^2 & \sum I_xI_y \\ \sum I_xI_y & \sum I_y^2 \end{pmatrix} \delta = \sum \big(I(x) - J(x+\delta)\big)\,\nabla I .$$

On reconnaît la matrice $M$ de Harris : un bon point à détecter est aussi un bon point à suivre. Mais le KLT ne regarde qu'une fenêtre par point, et notre rendu dégradé le gêne beaucoup : sur des séquences de vol, il ne garde que 45 % des points visibles d'une image à la suivante (erreur médiane 0,81 px), contre 91 % sans les effets de rendu (figure 4). Le flou, le bruit et la compression, pris séparément, coûtent peu ; c'est leur cumul qui le fait décrocher.

<figure><img src="figures/klt.png"><figcaption>Figure 4. Suivi KLT (première version) entre deux images consécutives d'un vol (15 images par seconde, rendu dégradé). Les segments relient l'ancienne position à la nouvelle ; les croix rouges violent la géométrie épipolaire ; les points jaunes sont perdus par le KLT.</figcaption></figure>

La version finale utilise donc **DIS** (*Dense Inverse Search*) [[4]](#ref-4), un flot optique dense. DIS cherche, par descente de gradient inverse, le déplacement de petits patchs qui se chevauchent sur une grille, d'une pyramide grossière vers la fine, puis fusionne ces déplacements en un champ dense et le lisse par une régularisation variationnelle. Chaque point profite ainsi de l'information de ses voisins. Nous utilisons le préréglage `FAST` d'OpenCV :

1. le gyromètre donne la rotation caméra $R_{cc}$ entre les deux images ; l'image précédente est d'abord recalée par l'homographie de rotation $H = K R_{cc} K^{-1}$, pour que le flot restant soit petit ;
2. le flot dense est calculé, puis lu aux points par interpolation bilinéaire ;
3. un point est rejeté si le flot calculé en sens inverse ne le ramène pas à moins de 1 px de son départ, si l'écart photométrique moyen sur un patch $7\times7$ dépasse 0,15 (niveaux de gris dans $[0,1]$), ou s'il viole la géométrie épipolaire, test repris de VINS-Mono : RANSAC sur la matrice fondamentale (200 tirages, 8 points normalisés, distance de Sampson inférieure à 1 px) ;
4. les points perdus sont remplacés par des pixels à fort gradient (norme de Sobel) : on prend le maximum de chaque case de $7\times7$ pixels, puis les meilleurs, à plus de 15 px des points existants et au-dessus de 2 % du gradient maximal. Contrairement à Harris et aux coins de Shi-Tomasi [[6]](#ref-6) de VINS-Mono, un pixel de contour est accepté, puisque le flot dense le suit grâce à ses voisins.

Mesuré sur les mêmes séquences, DIS garde 72 % des points (erreur médiane 0,35 px) ; sans le recalage par le gyromètre, 53 % seulement. Les deux flots coûtent environ 14 ms par image.

**Stéréo des points suivis**

La disparité de chaque point suivi est lue dans la carte SGBM déjà calculée pour la carte (II.2), au pixel le plus proche. Un point dont la disparité est inconnue reste suivi, sans observation dans l'image droite. À sa première observation stéréo valide ($d \ge 1$ px, $Z \le 25$ m), il est triangulé, ce qui initialise sa position 3D. C'est la principale différence avec VINS-Mono : avec une seule caméra, la scène n'est connue qu'à un facteur d'échelle près, et une phase d'initialisation doit estimer cette échelle, la gravité et les vitesses en alignant une trajectoire visuelle sur l'IMU. Ici, la stéréo donne directement l'échelle, et l'état initial est celui du simulateur au départ du vol.

**Préintégration IMU** 

Entre deux images, l'IMU fournit une quinzaine de mesures (100 Hz pour 6 images par seconde) de vitesse angulaire $\omega$ et de force spécifique $a$. Les intégrer dans le repère monde obligerait à tout recalculer dès que l'optimisation modifie $R_i$ ou $v_i$. On les accumule donc dans le repère de l'image $i$ :

$$\Delta R = \prod_k \mathrm{Exp}(\omega_k\,\delta t), \qquad \Delta v = \sum_k \Delta R_k\, a_k\,\delta t, \qquad \Delta p = \sum_k \big(\Delta v_k\,\delta t + \tfrac12 \Delta R_k\, a_k\,\delta t^2\big).$$

Ces quantités ne dépendent pas de l'état. VINS-Mono estime aussi les biais de l'IMU et corrige ces quantités au premier ordre quand ils changent ; notre IMU simulée n'ayant pas de biais, nous les supposons nuls. Les quantités préintégrées fournissent une prédiction de l'état suivant, puis un résidu à neuf composantes, pondéré par la covariance $\Sigma$ propagée pendant l'accumulation :

$$r_{\mathrm{IMU}}^{i,j} = \begin{pmatrix} \mathrm{Log}\big(\Delta R^\top R_i^\top R_j\big) \\ R_i^\top (v_j - v_i - g\,\Delta t) - \Delta v \\ R_i^\top (p_j - p_i - v_i \Delta t - \tfrac12 g\,\Delta t^2) - \Delta p \end{pmatrix}.$$

**Fenêtre glissante**

Les états des 15 dernières images clés, plus l'image courante, et les positions $P_l$ de tous les points vus au moins deux fois sont estimés ensemble, en minimisant

$$\sum_{i}\; \lVert r_{\mathrm{IMU}}^{i,i+1} \rVert^2_{\Sigma^{-1}} \;+\; \sum_{(i,l,c)} \rho\Big( \big\lVert \pi\big(R_{bc}^\top (R_i^\top (P_l - p_i) - p_{bc})\big) - z_{ilc} \big\rVert \Big),$$

où $c$ désigne la caméra (gauche ou droite), $\pi$ la projection, $z$ le pixel observé et $\rho$ la fonction de Huber de seuil 2 px, qui limite le poids des aberrants. La plus ancienne image de la fenêtre est fixe et sert de référence. Quand une image sort de la fenêtre, elle est simplement retirée : contrairement à VINS-Mono, nous ne conservons pas son information sous forme d'*a priori* (marginalisation).

Le problème est résolu par un Levenberg-Marquardt, là où VINS-Mono utilise le solveur Ceres (10 itérations au plus, arrêt dès que le coût baisse de moins de 0,1 %). Il compte plus d'un millier de points 3D pour une quinzaine d'états, mais deux points n'interagissent jamais directement : le bloc $H_{ll}$ de la hessienne est diagonal par blocs $3\times3$. On élimine donc les points par **complément de Schur**,

$$\big(H_{pp} - H_{pl} H_{ll}^{-1} H_{lp}\big)\,\delta_p = -g_p + H_{pl} H_{ll}^{-1} g_l ,$$

et il ne reste à résoudre qu'un système de taille $9 \times 15 = 135$. Le complément est assemblé en numba, un bloc par couple (image, point) observé. Les points dont l'erreur de reprojection dépasse 3 px sont ensuite supprimés.

**Images clés** 

Une image devient clé si la parallaxe moyenne depuis la dernière clé dépasse 50 px (sans retirer la part due à la rotation, contrairement à VINS-Mono), s'il reste trop peu de points communs (moins de 20 ou de 10 %), ou après 1 s. Sinon, elle est remplacée par la suivante et ses mesures IMU sont fusionnées.

**Boucle complète** 

Entre deux images, l'IMU propage l'état à 100 Hz. La pose estimée sert partout : pour placer les points dans la carte, comme départ de l'A\*, et pour la commande. Une erreur de localisation déforme donc aussi la carte.

Enfin, nous n'avons pas mis en place la fermeture de boucle de VINS-Mono, qui reconnaît un lieu déjà vu pour corriger la trajectoire passée : en forêt et en ville, le drone va presque droit vers la cible et ne repasse quasiment jamais au même endroit. C'est pourquoi notre système est une odométrie et non un SLAM complet, la carte étant la grille de voxels. Sa dérive n'est pas corrigée ; elle reste en médiane entre 0,45 et 1,6 % de la distance parcourue (III.4).
"""

# %% [markdown]
r"""
### II.6. Du chemin à la commande des moteurs

Le chemin de l'A\* est une suite de centres de voxels, recalculée à chaque image traitée. La commande, elle, est envoyée toutes les 10 ms, et les moteurs sont recalculés toutes les 2 ms. La figure 5 détaille les deux étages qui font le lien.

<figure><img src="figures/controle.png"><figcaption>Figure 5. Chaîne de contrôle : suivi du chemin (vision/follow.py) puis contrôleur de vol en cascade (dynamique/mujoco_flight.py).</figcaption></figure>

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

**Contrôleur de vol en cascade (500 Hz).** Le drone est commandé en vitesse, comme le mode « assisté » d'un drone commercial. Toutes les 2 ms (le pas de MuJoCo), une boucle PI sur la vitesse donne une accélération voulue $a$, puis une force voulue $f = m\,(a + g)$, dont l'inclinaison est limitée à 40° (l'accélération horizontale demandée est aussi bornée à 15 m/s², et la poussée verticale à au moins 20 % du poids). L'attitude voulue $R_d$ a pour axe vertical la direction de $f$ et pour cap le lacet voulu, maintenu à moins de 60° du lacet réel. Les couples suivent le contrôle géométrique sur $SO(3)$ de Lee *et al.* [[5]](#ref-5) :

$$\tau = -K_R\,J e_R - K_\omega\,J\omega + \omega \times J\omega, \qquad e_R = \tfrac12 (R_d^\top R - R^\top R_d)^\vee,$$

où $J$ est la matrice d'inertie. Un mélangeur répartit enfin la poussée totale et les couples entre les quatre moteurs ; quand l'un d'eux sature, il sacrifie d'abord le couple de lacet, le moins urgent (option `--mix-prio`, active par défaut). Ce contrôleur utilise l'état vrai de MuJoCo, comme le ferait le contrôleur embarqué d'un drone réel avec ses propres capteurs ; la vision n'agit que par la vitesse et le lacet voulus.

La figure 6 rassemble les blocs décrits dans cette partie : c'est la chaîne finale, celle des réglages par défaut de `scripts/voler.py`.

<figure><img src="figures/architecture.png"><figcaption>Figure 6. Chaîne complète, réglages par défaut de `scripts/voler.py`. Les zones correspondent aux sections II.2 à II.6 ; la pose vraie n'intervient nulle part dans la boucle.</figcaption></figure>
"""

# %% [markdown]
r"""
## III. Résultats

### III.1. Protocole

Les vols sont lancés en campagnes sur les machines de l'École, quatre vols en parallèle par machine. Une graine du générateur aléatoire fixe la scène : la position des arbres en forêt, la disposition des murs et des ouvertures dans les murs troués, et les points de départ et d'arrivée en ville, où le décor est fixe. Chaque version est évaluée sur les graines 0 à 49 dans les trois environnements, soit 150 vols, à 6 images traitées par seconde, le budget visé pour le temps réel (III.5). Le drone vole avec la pose estimée par la VIO. Un vol s'arrête quand la VIO place le drone à moins de 1 m de la cible, après 90 s, après 5 contacts, après 25 s d'immobilité ou après 20 s sans chemin. Il est compté réussi si la VIO a déclaré l'arrivée **et** si le drone est vraiment à moins de 1,5 m de la cible ; sinon, une arrivée déclarée est une « fausse arrivée ».

### III.2. Comparaison des coins de Harris et de SGBM

Les deux stéréos sont appliquées aux mêmes images : 100 par environnement, prises pendant des vols de la version finale avec le rendu dégradé, à raison d'une image par seconde à plus de 1 m/s et de 10 images au plus par vol (10 vols dans les murs et en forêt, graines 0 à 9 ; 11 vols en ville, graines 1 à 11). SGBM est évaluée avec et sans le filtre de bords (II.2). Les erreurs portent sur tout ce qui entrerait dans la carte, c'est-à-dire les pixels estimés à moins de 18 m ; la précision en disparité est comparée sur les mêmes pixels, ceux où les trois méthodes donnent une disparité (tableau 1).

<div class="tab" markdown="1">

| | Murs F | B | H | Forêt F | B | H | Ville F | B | H |
|---|---|---|---|---|---|---|---|---|---|
| Pixels mesurés | 66 % | 89 % | 0,3 % | 24 % | 88 % | 0,2 % | 43 % | 90 % | 0,2 % |
| Erreur supérieure à 10 % | 0,7 % | 2,9 % | 2,7 % | 4,4 % | 25,7 % | 23,6 % | 5,3 % | 16,1 % | 14,9 % |
| Erreur de disparité médiane, pixels communs (px) | 0,29 | 0,29 | 0,24 | 0,34 | 0,34 | 0,26 | 0,33 | 0,33 | 0,24 |
| Erreur inférieure à 1 px, pixels communs | 97 % | 97 % | 93 % | 89 % | 89 % | 85 % | 90 % | 90 % | 88 % |
| Objets fins détectés | – | – | – | 21 % | 70 % | 3 % | 43 % | 86 % | 6 % |
| Temps par image (ms) | 34 | 21 | 56 | 35 | 22 | 59 | 34 | 22 | 58 |

<p class="legende">Tableau 1. Stéréo sur 100 images prises en vol par environnement (10 vols, 11 en ville), comparée au z-buffer. F : SGBM filtrée (12 px, 0,10) ; B : SGBM sans filtre ; H : Harris (3000 coins au plus, appariement ZNCC, II.1). Pixels mesurés : part des pixels à moins de 18 m qui reçoivent une profondeur ; l'erreur supérieure à 10 % porte sur les pixels estimés à moins de 18 m ; l'erreur de disparité porte sur les pixels mesurés par les trois méthodes, où F et B coïncident. Un objet fin est détecté si au moins 5 de ses pixels ont une profondeur juste à 10 % près. Temps mesurés sur un PC, un calcul à la fois (médiane par image) ; autre machine qu'en III.5.</p>
</div>

À pixels égaux, Harris est un peu plus précis (erreur médiane de 0,24 à 0,26 px, contre 0,29 à 0,34 px pour SGBM), mais SGBM a un peu plus souvent une erreur inférieure à 1 px. La différence essentielle est la couverture. Les coins mesurent moins de 1 % des pixels et manquent presque tous les objets fins (3 % en forêt, 6 % en ville), alors que SGBM sans filtre en retrouve 70 % en forêt et 86 % en ville (figure 7).

<figure><img src="figures/coins_vs_sgbm.png"><figcaption>Figure 7. Image prise en vol (rendu dégradé), profondeur vraie, coins de Harris appariés, SGBM sans filtre et SGBM filtrée, qui remplit la carte ; en forêt (haut) et en ville (bas).</figcaption></figure>

Cette couverture a un prix : sans filtre de bords, SGBM seule créait de nombreux voxels occupés à tort, ce qui avait motivé, dans la version à coins, une carte mixte (SGBM de près, coins au-delà). Dans la version finale, les coins ont disparu : SGBM remplit seule la carte jusqu'à 18 m, et ce sont le filtre de bords, le minimum de 3 pixels par voxel et les deux impacts exigés pour déclarer un voxel occupé qui limitent les fantômes, sans les supprimer (IV.1).

Sur tout ce qui entrerait dans la carte, en revanche, les coins ne sont pas plus fiables que SGBM : en forêt et en ville, ils font autant d'erreurs de plus de 10 % que SGBM sans filtre (24 % contre 26 % en forêt, 15 % contre 16 % en ville), probablement sur les silhouettes des troncs et des façades, où la fenêtre de corrélation mélange l'avant-plan et le fond. Le filtre de bords ramène ces erreurs à 4 % en forêt et 5 % en ville, mais il retire aussi des pixels (il en reste 24 à 66 %) et des objets fins : 21 % sont détectés en forêt et 43 % en ville, au lieu de 70 % et 86 % sans filtre. SGBM filtrée reste la meilleure des trois options dans les trois environnements. Ces valeurs varient d'un vol à l'autre, surtout en ville : selon le vol, SGBM filtrée y mesure 37 à 56 % des pixels, fait 1 à 11 % d'erreurs de plus de 10 % et détecte 27 à 67 % des objets fins. En vol, deux réglages plus permissifs du filtre (saut de 0,20 avec 12 px de bord, ou de 0,15 avec 8 px) ne réussissent que 23 vols sur 40 dans les murs (graines 0 à 39), contre 35 pour le réglage retenu (0,10 et 12 px, avec $w = 2$).

### III.3. Navigation

Le tableau 2 et la figure 8 retracent la lignée des versions du planificateur. Chaque version ajoute une règle à la précédente ; toutes ont été évaluées sur les mêmes 50 graines dans les trois environnements.

<div class="tab" markdown="1">

| Version | Ajout | Murs | Forêt | Ville |
|---|---|---|---|---|
| base | réglages de II.4 sans les options ci-dessous, inconnu à 0,35, $w = 2$ | 8/50 | 46/50 | 49/50 |
| C | + coût de l'inconnu porté à 2, inconnu interdit à moins de 0,5 m d'un obstacle (`r-unk`), repli sans | 34/50 | 50/50 | 49/50 |
| F | + coût 10 pour monter ou descendre vers l'inconnu, à moins de 3 m | 40/50 | 48/50 | 49/50 |
| G ($w = 2$) | + repli de cible (voxel non interdit à moins de 1 m) | 42/50 | 49/50 | 49/50 |
| **G** | + A\* plus glouton, $w = 3$ | **39/50** | **47/50** | **49/50** |
| V1 | G + rayons libres qui abaissent les voxels positifs | 26/50 | 47/50 | 50/50 |
| V2 | V1 + chaque point compte (ni moyenne par voxel, ni une seule mise à jour par image) | 28/50 | 49/50 | 47/50 |
| CL | G + classification dans une fenêtre de 8 m autour du drone | 15/50 | 47/50 | 48/50 |
| CO | G avec les coins seuls (VIO et carte), sans SGBM | 10/50 | 43/50 | 47/50 |

<p class="legende">Tableau 2. Vols réussis par version (graines 0 à 49, 6 images par seconde). La version retenue, G, passe à $w = 3$ pour le temps de calcul (III.5). V1, V2, CL et CO partent de G ($w = 3$) et n'en changent qu'un point (V2 part de V1), sur les mêmes graines.</p>
</div>

<figure><img src="figures/reussite_versions.png" style="width:85%"><figcaption>Figure 8. Taux de réussite selon la version et l'environnement (50 vols chacun), avec l'intervalle de confiance à 95 %. G est la version retenue ($w = 3$).</figcaption></figure>

En forêt et en ville, toutes les versions réussissent au moins 46 vols sur 50 : les règles ajoutées visent les murs troués, où se concentrent les échecs. Le saut principal vient de `r-unk` (C) : porter seul le coût de l'inconnu à 2 ne change rien (8 vols sur 50, comme la base). Dans la base, 35 des 42 échecs sont des immobilisations dans une poche en cul-de-sac (figure 9) : le drone s'y engage tôt, découvre le fond, puis n'en ressort plus. Avec `r-unk`, l'inconnu qui longe les murs devient interdit et le drone entre beaucoup plus rarement dans ces poches. Dans les poches restantes, le chemin sortait par le plafond ou le sol, jamais observés puisque les caméras regardent devant : c'est ce que corrige le coût vertical (F). Le repli de cible règle enfin les graines où la cible, placée 2,5 m derrière le dernier mur, était enfermée par les voxels gonflés de ce mur. Passer de $w = 2$ à $w = 3$ coûte trois vols dans les murs et deux en forêt, mais divise le temps de l'A\* par deux à cinq (III.5) : nous avons retenu ce compromis. Les quatre variantes du bas du tableau font toutes moins bien que G dans les murs ; en forêt et en ville, elles restent à trois vols de G au plus, ce qui reste dans le bruit d'une campagne à l'autre.

Avec 50 vols, l'intervalle de confiance reste large (65 à 87 % pour G dans les murs), et deux vols identiques peuvent diverger : l'ordre des calculs parallèles (SGBM, DIS, numba) change les arrondis, et la boucle fermée amplifie ces écarts. D'une campagne à l'autre, nous avons mesuré un écart de deux à trois vols, et des valeurs voisines de $w$ le confirment (37 vols sur 50 dans les murs avec $w = 2{,}75$, 39 avec 3, 37 avec 4). Plusieurs variantes testées auparavant sur 40 graines des murs (anti-stagnation, recul, portée réduite à 15 m) n'ont pas fait mieux que ce bruit de façon convaincante et n'ont pas été retenues.

<figure><img src="figures/causes_echec.png" style="width:70%"><figcaption>Figure 9. Causes d'échec dans les murs troués selon la version (en nombre de vols, sur 50).</figcaption></figure>

Les onze échecs de G dans les murs sont des vols trop longs (7) ou des immobilisations (4), sans aucun contact : le drone reste coincé dans une poche de murs, ou tourne face à un mur trop proche, sur lequel SGBM ne mesure presque rien ; la VIO, privée de points stéréo, dérive alors de plusieurs mètres (III.4). En forêt, les trois échecs sont des fausses arrivées : la VIO a dérivé et le drone s'arrête à environ 2 m de la cible. L'unique échec en ville est une immobilisation. Avec la pose vraie à la place de la VIO, G ($w = 2$) réussit autant de vols dans les murs (42 sur 50) et tous en forêt et en ville : les échecs des murs viennent de la carte et du planificateur, pas de la localisation. Aucun contact n'a été compté sur les campagnes de la lignée et des valeurs de $w$ (environ 1600 vols). Ce compteur ne voit toutefois que les interpénétrations : nous avons observé quelques vols où le drone pousse contre un mur à moins de 2 cm sans que le contact soit compté.

<figure><img src="figures/vol_vslam.png"><figcaption>Figure 10. Vol en forêt avec la pose estimée : image et points suivis, vue extérieure, carte vue de dessus avec le chemin A*, la trajectoire vraie et la trajectoire estimée.</figcaption></figure>

### III.4. Localisation

Sur 50 vols, l'ancienne chaîne à coins (VIO Harris, KLT et ZNCC, carte des coins et SGBM jusqu'à 8 m, `--front coins`) ne réussit que 18 vols dans les murs, 43 en forêt et 48 en ville, contre 42, 49 et 49 pour la chaîne finale avec le même planificateur ($w = 2$). Sans SGBM du tout, avec les coins seuls pour la VIO et la carte, G ne réussit plus que 10 vols dans les murs, 43 en forêt et 47 en ville (tableau 2, CO) : SGBM est indispensable dans les murs. La figure 11 donne l'erreur de la VIO finale sur la campagne, et la figure 10 un exemple de vol en forêt avec la pose estimée.

<figure><img src="figures/erreur_vio.png" style="width:85%"><figcaption>Figure 11. Distribution de l'erreur de la VIO par environnement (version G, 50 vols ; deux vols décrochés sont retirés du graphique de RMSE).</figcaption></figure>

La forêt est l'environnement le plus difficile pour la VIO : le feuillage, les motifs répétitifs et le flou de mouvement gênent le suivi, et les points sont renouvelés sans cesse. Dans les murs, l'erreur est faible en médiane, mais quelques vols décrochent quand le drone fait face à un mur à moins d'un mètre : la carte de disparité y est presque vide et presque aucun point suivi n'a de profondeur. Deux vols (graines 39 et 40) en sont l'exemple extrême : immobilisé face à un mur, le drone voit son estimation dériver jusqu'à 10 et 53 m, pour une RMSE de 3,6 et 16,8 m ; ils sont retirés du graphique de RMSE de la figure 11 pour qu'il reste lisible.

### III.5. Temps de calcul

Le budget visé est de 6 images par seconde, soit 167 ms par image hors rendu. Les temps ont été mesurés sur 10 vols par environnement (graines 0 à 9, version G), un seul à la fois, sur un Intel i7-14700K, numba limité à 6 threads et OpenCV à 1. Les médianes par image sont de 113 ms dans les murs, 131 ms en forêt et 98 ms en ville, donc dans le budget ; le 90e centile (141, 195 et 126 ms) le dépasse en forêt (figure 12). SGBM (24 à 27 ms) et la VIO (25 à 32 ms) pèsent peu ; le premier poste est la classification (36 ms, 64 ms en forêt), qui recalcule la transformée en distance sur toute la carte à chaque image. Une version limitée à une fenêtre de 8 m autour du drone (`--no-classify-classique`) n'aide pas : elle ne réussit que 15 vols sur 50 dans les murs, contre 39 pour G (tableau 2, CL). Hors de cette fenêtre, un carré de 8 m de demi-côté, les voxels occupés restent interdits mais ne sont plus gonflés, et l'inconnu qui les borde redevient franchissable (`r-unk` ne s'y applique plus) ; le drone tourne alors sans trouver la sortie : 33 vols sur 50 atteignent la durée maximale. Le poste « gris » de la figure 12 est la conversion des images en niveaux de gris.

<figure><img src="figures/temps_calcul.png" style="width:75%"><figcaption>Figure 12. Temps médian par image et par étape, hors rendu (version G, 10 vols par environnement, un à la fois) ; point : 90e centile.</figcaption></figure>

Le poids $w$ de l'A\* compte beaucoup : avec $w = 2$, l'inconnu coûte 3 par mètre alors que l'heuristique n'en compte que 2, si bien que l'A\* explore tout un volume autour de la ligne droite (médianes de 153, 256 et 138 ms par image) ; avec $w = 3$, l'heuristique égale le coût de l'inconnu, et le temps moyen de l'A\* en forêt tombe de 169 à 32 ms. La simulation attend la fin du calcul au lieu de modéliser cette latence.

## IV. Conclusion

### IV.1. Conclusion

Nous avons construit une chaîne complète, des images stéréo et de l'IMU jusqu'à la commande des moteurs, à partir des méthodes du cours : la version retenue (G) atteint la cible dans 39 vols sur 50 dans les murs troués, 47 en forêt et 49 en ville, sans aucun contact compté, en 98 à 131 ms par image en médiane, donc dans le budget de 6 images par seconde. Le passage de la chaîne à coins à la chaîne finale (flot DIS, carte par SGBM filtrée) a été décisif dans les murs (de 18 à 42 vols sur 50, $w = 2$, III.4).

Les échecs restants viennent surtout de la carte. Elle garde des voxels fantômes : sur quatre vols des murs examinés en détail, 27 à 37 % des voxels occupés étaient à plus de 30 cm de la vraie surface, surtout en hauteur, et ils peuvent fermer une ouverture réelle. Un voxel touché n'étant jamais effacé, ces erreurs s'accumulent, mais les effacer coûte plus cher : une variante qui les efface par les rayons libres (trois rayons suffisent) n'a réussi que 12 vols sur 40 (combinée à une portée de 15 m, qui seule ne change rien), et laisser les rayons libres abaisser les voxels positifs ne fait pas mieux (26 vols sur 50, tableau 2, V1). Enfin, pour des trajets plus longs, le temps de l'A\* croît avec la distance à la cible et la grille de voxels devient lourde.

### IV.2. Pour aller plus loin

Plusieurs hypothèses rendent notre simulation plus favorable que la réalité : le point de départ est connu, les biais de l'IMU sont nuls, les caméras sont parfaitement calibrées, le contrôleur de vol utilise l'état vrai et la simulation attend la fin du calcul. Une suite naturelle serait de les lever une à une : estimer les biais dans la VIO et initialiser l'état à partir des premières images, comme VINS-Mono [[1]](#ref-1), boucler le contrôleur sur l'état estimé et modéliser la latence du calcul.

Les deux caméras ne voient que devant le drone : le plafond et le sol des poches des murs troués ne sont jamais observés, et face à un mur trop proche la paire ne mesure presque rien. Ajouter des caméras, notamment vers le haut et vers le bas, couvrirait ces zones, au prix d'un temps de calcul plus élevé : chaque caméra ajoute un rendu, un traitement d'image et une mise à jour de la carte.

Enfin, on pourrait remplacer certaines briques par des réseaux de neurones : la stéréo, le suivi de points, voire tout le passage des images à la commande. Dans notre simulateur, ils fonctionneraient sans doute bien, mais ce résultat voudrait dire peu de chose : nos environnements sont peu variés, et un réseau entraîné et évalué sur ces mêmes scènes pourrait en apprendre les particularités plutôt que la géométrie. Nous avons préféré une chaîne fondée sur les méthodes du cours, dont chaque étape se comprend et se mesure, plutôt qu'une boîte noire dont il serait difficile d'expliquer les erreurs.
"""

# %% [markdown]
r"""
## Références

<p id="ref-1">[1] T. Qin, P. Li et S. Shen. VINS-Mono: A Robust and Versatile Monocular Visual-Inertial State Estimator. <em>IEEE Transactions on Robotics</em>, 34(4), 2018. arXiv:1708.03852.</p>
<p id="ref-2">[2] Cours CSC_51073, Analyse d'Image et Vision par Ordinateur.</p>
<p id="ref-3">[3] H. Hirschmüller. Stereo Processing by Semiglobal Matching and Mutual Information. <em>IEEE TPAMI</em>, 30(2), 2008.</p>
<p id="ref-4">[4] T. Kroeger, R. Timofte, D. Dai et L. Van Gool. Fast Optical Flow using Dense Inverse Search. <em>ECCV</em>, 2016.</p>
<p id="ref-5">[5] T. Lee, M. Leok et N. H. McClamroch. Geometric Tracking Control of a Quadrotor UAV on SE(3). <em>IEEE Conference on Decision and Control</em>, 2010.</p>
<p id="ref-6">[6] J. Shi et C. Tomasi. Good Features to Track. <em>IEEE CVPR</em>, 1994, pp. 593-600.</p>
"""

# %%
# Génération du PDF :  pip install markdown ; python rapport/pres.py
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
body { font: 9.4pt/1.42 Georgia, 'Times New Roman', serif; color: #111; text-align: justify; hyphens: auto; margin: 0; }
.titre { text-align: center; margin: 0 0 14pt; border-bottom: .6pt solid #999; padding-bottom: 8pt; }
.titre h1 { font-size: 18pt; margin: 0 0 4pt; } .titre p { margin: 3pt 0; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; } h3 { font-size: 10.6pt; margin: 11pt 0 4pt; }
h2, h3 { break-after: avoid; text-align: left; } p { margin: 4.5pt 0; orphans: 3; widows: 3; }
ul, ol { margin: 4pt 0; padding-left: 18pt; } li { margin: 1.5pt 0; }
figure { margin: 8pt 0; text-align: center; break-inside: avoid; } figure img { max-width: 100%; max-height: 105mm; }
figcaption, .legende { font-size: 8pt; color: #333; text-align: center; margin: 3pt 0 6pt; }
table { border-collapse: collapse; margin: 6pt auto 3pt; font-size: 8pt; text-align: left; }
th { border-bottom: .8pt solid #222; border-top: .8pt solid #222; } td, th { padding: 2pt 7pt; }
tbody tr:last-child td { border-bottom: .8pt solid #222; } .tab { break-inside: avoid; }
code { font-size: 8pt; } mjx-container[display="true"] { margin: 6pt 0 !important; break-inside: avoid; }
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
