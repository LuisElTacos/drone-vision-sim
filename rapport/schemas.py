"""Schémas du rapport : figures/architecture.svg et figures/controle.svg (+ .png si playwright est installé).

    python rapport/schemas.py
"""
from pathlib import Path
from html import escape

ICI = Path(__file__).resolve().parent / "figures"
FONT = "Helvetica, Arial, sans-serif"


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.el = w, h, []

    def zone(self, x, y, w, h, coul, titre, tx=None):
        self.el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{coul}" fill-opacity="0.07" '
                       f'stroke="{coul}" stroke-width="2.2" stroke-dasharray="9 6"/>')
        self.el.append(f'<text x="{x + 14 if tx is None else tx}" y="{y + 24}" font-size="17" font-weight="700" fill="{coul}">{escape(titre)}</text>')

    def texte(self, cx, cy, lignes, taille=13, gras_premiere=True, coul="#111", ancre="middle"):
        n = len(lignes)
        h = [taille + 3 if (i == 0 and gras_premiere) else taille for i in range(n)]
        y = cy - (sum(h) + 3 * (n - 1)) / 2
        for i, l in enumerate(lignes):
            y += h[i]
            g = i == 0 and gras_premiere
            self.el.append(f'<text x="{cx}" y="{y - 3}" text-anchor="{ancre}" font-size="{taille + 2 if g else taille}" '
                           f'font-weight="{700 if g else 400}" fill="{coul if g else "#374151"}">{escape(l)}</text>')
            y += 3

    def boite(self, x, y, w, h, lignes, coul="#111", fond="#fff", taille=12.5):
        self.el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fond}" stroke="{coul}" stroke-width="1.6"/>')
        self.texte(x + w / 2, y + h / 2, lignes, taille, coul=coul)

    def note(self, x, y, w, h, lignes, coul, taille=12):
        self.el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{coul}" fill-opacity="0.06" '
                       f'stroke="{coul}" stroke-opacity="0.5" stroke-width="1"/>')
        self.texte(x + w / 2, y + h / 2, lignes, taille, coul=coul)

    def losange(self, cx, cy, w, h, lignes, coul="#111"):
        p = f"{cx - w / 2},{cy} {cx},{cy - h / 2} {cx + w / 2},{cy} {cx},{cy + h / 2}"
        self.el.append(f'<polygon points="{p}" fill="#fff" stroke="{coul}" stroke-width="1.6"/>')
        self.texte(cx, cy, lignes, 13, coul=coul)

    def fleche(self, pts, coul="#1f2937", label=None, lpos=None, ancre="middle", tirets=False, larg=1.6, taille=11.5):
        d = " ".join(f"{x},{y}" for x, y in pts)
        m = coul.replace("#", "")
        da = ' stroke-dasharray="6 4"' if tirets else ""
        self.el.append(f'<polyline points="{d}" fill="none" stroke="{coul}" stroke-width="{larg}"{da} marker-end="url(#f{m})"/>')
        self._coul.add(coul)
        if label:
            x, y = lpos
            self.el.append(f'<text x="{x}" y="{y}" text-anchor="{ancre}" font-size="{taille}" font-style="italic" fill="{coul}">{escape(label)}</text>')

    def ligne(self, pts, coul, larg=1.6):
        d = " ".join(f"{x},{y}" for x, y in pts)
        self.el.append(f'<polyline points="{d}" fill="none" stroke="{coul}" stroke-width="{larg}"/>')

    _coul = set()

    def svg(self):
        mk = "".join(f'<marker id="f{c.replace("#", "")}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                     f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for c in self._coul)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" '
                f'font-family="{FONT}"><defs>{mk}</defs><rect width="100%" height="100%" fill="#fff"/>' + "".join(self.el) + "</svg>")


GRIS, BLEU, VIOLET, VERT, ORANGE, ROUGE, NOIR = "#4b5563", "#1d4ed8", "#7c3aed", "#15803d", "#c2410c", "#b91c1c", "#1f2937"


def architecture():
    s = Svg(1500, 836)
    # ---------------- rangée du haut : capteurs -> front-end -> VIO ----------------
    s.zone(22, 50, 210, 350, GRIS, "Capteurs")
    s.boite(40, 105, 175, 78, ["Caméras stéréo", "865 × 650 px, B = 18 cm", "6 images / s"], GRIS)
    s.boite(40, 287, 175, 78, ["IMU", "gyromètre + accéléromètre", "100 Hz, bruit 5 %"], GRIS)

    s.zone(255, 50, 470, 350, BLEU, "Prétraitement (front-end)")
    s.boite(272, 90, 205, 66, ["SGBM ½ résolution", "256 disparités, 3 directions"], BLEU)
    s.boite(500, 90, 205, 66, ["Filtre de bords", "saut > 10 % sur 12 px → retiré"], BLEU)
    s.boite(272, 182, 205, 66, ["Flot dense DIS", "image t−1 recalée par le gyro"], BLEU)
    s.boite(500, 182, 205, 66, ["Filtres du suivi", "aller-retour < 1 px, RANSAC F"], BLEU)
    s.boite(500, 268, 205, 54, ["Points à fort gradient", "renouvellement, 700 au plus"], BLEU, taille=12)
    s.boite(272, 318, 205, 66, ["Préintégration IMU", "ΔR, Δv, Δp et covariance"], BLEU)
    s.fleche([(215, 130), (243, 130), (243, 123), (272, 123)])
    s.fleche([(215, 160), (250, 160), (250, 215), (272, 215)])
    s.fleche([(215, 340), (272, 340)])
    s.fleche([(374, 318), (374, 248)], label="rotation", lpos=(380, 290), ancre="start")
    s.fleche([(477, 123), (500, 123)])
    s.fleche([(477, 215), (500, 215)])
    s.fleche([(602, 248), (602, 268)])

    s.zone(748, 50, 730, 350, VIOLET, "Odométrie visuelle-inertielle (vision/vslam.py)")
    # fenêtre glissante dessinée
    x0, y0, w0, h0 = 768, 88, 320, 84
    s.el.append(f'<rect x="{x0}" y="{y0}" width="{w0}" height="{h0}" rx="7" fill="#fff" stroke="{VIOLET}" stroke-width="1.6"/>')
    s.texte(x0 + w0 / 2, y0 + 17, ["Fenêtre glissante : 15 images clés + courante"], 12.5, coul=VIOLET)
    for i, xx in enumerate([785, 815, 845, 875, 965, 995, 1025, 1055]):
        fill = "#ede9fe" if i < 7 else "#fff"
        s.el.append(f'<rect x="{xx}" y="{y0 + 34}" width="20" height="26" rx="3" fill="{fill}" stroke="{VIOLET}" stroke-width="1.2"'
                    f'{" stroke-dasharray=\"3 2\"" if i == 7 else ""}/>')
    s.el.append(f'<text x="{x0 + w0 / 2}" y="{y0 + 53}" text-anchor="middle" font-size="16" fill="{VIOLET}">· · ·</text>')
    s.el.append(f'<text x="785" y="{y0 + 76}" font-size="11" fill="#374151">plus ancienne (fixée)</text>')
    s.el.append(f'<text x="1075" y="{y0 + 76}" text-anchor="end" font-size="11" fill="#374151">courante</text>')
    s.boite(768, 200, 320, 84, ["Optimisation : Levenberg-Marquardt", "reprojection (Huber 2 px, 2 caméras)",
                               "+ résidus IMU ; points éliminés par Schur", "10 itérations, rejet > 3 px"], VIOLET, taille=11.8)
    s.losange(1235, 242, 210, 70, ["Image clé ?"], VIOLET)
    s.el.append(f'<text x="1235" y="298" text-anchor="middle" font-size="11" fill="#374151">parallaxe > 50 px, &lt; 20 points communs</text>')
    s.el.append(f'<text x="1235" y="312" text-anchor="middle" font-size="11" fill="#374151">ou 1 s depuis la dernière clé</text>')
    s.el.append(f'<text x="1350" y="226" font-size="11" fill="#374151">non : remplacée par</text>')
    s.el.append(f'<text x="1350" y="240" font-size="11" fill="#374151">la suivante, mesures</text>')
    s.el.append(f'<text x="1350" y="254" font-size="11" fill="#374151">IMU fusionnées</text>')
    s.fleche([(928, 172), (928, 200)])
    s.fleche([(1088, 242), (1130, 242)])
    s.fleche([(1235, 207), (1235, 130), (1088, 130)], coul=VIOLET, label="oui", lpos=(1243, 170), ancre="start")
    s.boite(768, 325, 320, 58, ["Pose estimée de l'image (6 Hz)", "R, p, v de l'état le plus récent"], VIOLET, taille=12)
    s.boite(1130, 325, 330, 58, ["Propagation par l'IMU", "pose à 100 Hz entre deux images"], VIOLET, taille=12)
    s.fleche([(928, 284), (928, 325)])
    s.fleche([(1088, 354), (1130, 354)])
    # entrées de la VIO
    s.fleche([(705, 123), (768, 123)])
    s.fleche([(705, 215), (768, 215)])
    s.fleche([(477, 365), (740, 365), (740, 262), (768, 262)])
    s.el.append(f'<text x="608" y="358" text-anchor="middle" font-size="11.5" font-style="italic" fill="{NOIR}">préintégrations</text>')

    # disparité vers la carte : ligne au-dessus des zones
    s.fleche([(602, 90), (602, 30), (1490, 30), (1490, 562), (1462, 562)], coul=VERT, label="carte de disparité D", lpos=(1050, 24))
    # bus de pose estimée
    s.ligne([(1295, 383), (1295, 432)], VIOLET, 2.2)
    s.ligne([(410, 432), (1355, 432)], VIOLET, 2.2)
    s.el.append(f'<text x="905" y="425" text-anchor="middle" font-size="12" font-weight="700" fill="{VIOLET}">pose estimée (VIO) : jamais la pose vraie</text>')
    s.fleche([(1355, 432), (1355, 518)], coul=VIOLET, label="placement des points", lpos=(1362, 478), ancre="start")
    s.fleche([(880, 432), (880, 518)], coul=VIOLET, label="voxel de départ", lpos=(887, 478), ancre="start")
    s.fleche([(410, 432), (410, 518)], coul=VIOLET, label="position, lacet", lpos=(417, 478), ancre="start")

    # ---------------- rangée du bas : carte <- planification <- contrôle ----------------
    s.zone(1040, 460, 440, 340, VERT, "Cartographie")
    s.boite(1250, 520, 212, 84, ["Points denses", "≤ 18 m, 1 pixel sur 2", "1 point moyen par voxel (≥ 3 px)"], VERT, taille=12)
    s.boite(1058, 520, 165, 84, ["Grille de voxels", "20 cm, score L", "lancer de rayons"], VERT, taille=12)
    s.fleche([(1250, 562), (1223, 562)])
    s.note(1058, 640, 404, 120, ["Mise à jour de L", "rayon libre −0,4 ; impact +0,85 ; L ∈ [−2 ; 3,5]",
                                "au plus une mise à jour par voxel et par image",
                                "un voxel touché (L > 0) n'est plus effacé"], VERT, 12)

    s.zone(565, 460, 450, 340, ORANGE, "Planification (vision/planner.py)")
    s.boite(800, 520, 196, 84, ["Classification", "occupé L > 1,2 ; libre L < −0,6", "gonflement 0,24 m ; r-unk 0,5 m"], ORANGE, taille=11.8)
    s.boite(585, 520, 190, 84, ["A* pondéré (w = 3)", "26 voisins, recalculé", "à chaque image"], ORANGE, taille=12)
    s.fleche([(1058, 562), (996, 562)])
    s.fleche([(800, 562), (775, 562)])
    s.losange(680, 668, 150, 60, ["Chemin ?"], ORANGE)
    s.fleche([(680, 604), (680, 638)])
    s.boite(800, 630, 196, 100, ["Replis", "1. sans la marge r-unk", "2. cible → voxel libre ≤ 1 m", "3. sinon : sur place,", "lacet 30 °/s"], ORANGE, taille=11.5)
    s.fleche([(755, 668), (800, 668)], label="non", lpos=(777, 660))
    s.fleche([(898, 630), (898, 615), (740, 615), (740, 604)])
    s.note(585, 745, 411, 44, ["coût d'un pas : longueur × (1 + 2·inconnu + 8·proximité²)", "+ 10 / m vers l'inconnu en vertical (≤ 3 m) + hystérésis"], ORANGE, 11)

    s.zone(22, 460, 520, 340, ROUGE, "Contrôle (vision/follow.py, dynamique/)")
    s.boite(300, 520, 222, 84, ["Suivi du chemin (100 Hz)", "point visé à 1,3 m le long du chemin", "v ≤ 5 m/s, lacet vers le point visé"], ROUGE, taille=11.5)
    s.fleche([(605, 668), (560, 668), (560, 562), (522, 562)], label="oui", lpos=(568, 690), ancre="start")
    s.boite(40, 520, 222, 84, ["Contrôleur en cascade (500 Hz)", "PI vitesse → attitude sur SO(3)", "→ couples → mélangeur"], ROUGE, taille=11.5)
    s.fleche([(300, 562), (262, 562)])
    s.el.append(f'<text x="281" y="554" text-anchor="middle" font-size="11" font-style="italic" fill="{NOIR}">v, ψ̇</text>')
    s.boite(40, 660, 222, 84, ["Dynamique MuJoCo", "quadrotor 377 g, 4 moteurs", "chocs, pas de 2 ms"], ROUGE, taille=11.5)
    s.fleche([(151, 604), (151, 660)], label="4 poussées", lpos=(158, 636), ancre="start")
    s.fleche([(230, 660), (230, 604)], label="état", lpos=(237, 636), ancre="start", tirets=True)
    s.note(300, 640, 222, 120, ["Limites de vitesse", "freinage avant le 1er voxel", "non libre, proximité,", "courbure, rayon devant,", "tourner avant d'avancer"], ROUGE, 11.5)
    # boucle physique -> capteurs
    s.fleche([(110, 744), (110, 816), (10, 816), (10, 145), (40, 145)], coul=GRIS, tirets=True)
    s.fleche([(10, 326), (40, 326)], coul=GRIS, tirets=True)
    s.el.append(f'<text x="125" y="822" font-size="11.5" font-style="italic" fill="{GRIS}">état vrai → rendu des deux images et mesures IMU</text>')
    return s.svg()


def controle():
    s = Svg(1500, 560)
    s.zone(20, 40, 640, 490, ROUGE, "Suivi du chemin : follow(), 100 Hz (vision/follow.py)")
    s.boite(40, 85, 270, 76, ["Entrées", "chemin A* (6 Hz), libre[k], dist[k]", "position et lacet estimés (VIO)"], NOIR, taille=11.8)
    s.boite(370, 85, 270, 76, ["1. Point visé", "point du chemin le plus proche,", "puis 1,3 m plus loin"], ROUGE, taille=11.8)
    s.boite(40, 195, 270, 140, ["2. Norme de la vitesse", "v = min(v_max, v_sûr, v_prox, v_courbe)",
                               "v_sûr = √(2a (d_libre − 0,8))", "v_prox selon la distance aux obstacles",
                               "v_courbe = √(4 / κ_max) sur 3 m"], ROUGE, taille=11.5)
    s.boite(370, 195, 270, 140, ["3. Direction et lacet", "v dirigée vers le point visé (3D)",
                                "ψ̇ = 5 × erreur de lacet, ≤ 180 °/s", "≤ 45 °/s à l'arrêt",
                                "v × cos(e)^(1 + 8 f) : tourner d'abord"], ROUGE, taille=11.5)
    s.boite(40, 370, 600, 76, ["4. Repère du drone et rayon devant", "(v_avant, v_droite, v_haut) ; v_avant bornée par la distance libre",
                              "le long de l'axe avant dans la grille gonflée (portée v_max²/2a + 1 m)"], ROUGE, taille=11.5)
    s.fleche([(310, 123), (370, 123)])
    s.fleche([(505, 161), (505, 178), (175, 178), (175, 195)])
    s.fleche([(310, 265), (370, 265)])
    s.fleche([(505, 335), (505, 370)])
    s.el.append(f'<text x="340" y="485" text-anchor="middle" font-size="12" fill="#374151">sans chemin : vitesse nulle, rotation sur place à 30 °/s</text>')
    s.el.append(f'<text x="340" y="503" text-anchor="middle" font-size="12" fill="#374151">a = 3 m/s², v_max = 5 m/s, v_min = 0,2 m/s</text>')

    s.zone(700, 40, 780, 490, BLEU, "Contrôleur de vol en cascade, 500 Hz (dynamique/mujoco_flight.py)")
    s.boite(720, 85, 230, 76, ["Repère monde", "(v_avant, v_droite, v_haut) → v_d", "ψ̇ intégré → lacet voulu ψ_d"], BLEU, taille=11.8)
    s.boite(990, 85, 230, 76, ["Boucle de vitesse (PI)", "a = 8 (v_d − v) + 0,8 ∫(v_d − v)", "|a_horiz| ≤ 15 m/s²"], BLEU, taille=11.5)
    s.boite(1250, 85, 210, 76, ["Force voulue", "f = m (a + g)", "inclinaison ≤ 40°"], BLEU, taille=11.8)
    s.boite(1250, 205, 210, 76, ["Attitude voulue R_d", "axe b₃ = f / |f|", "cap ψ_d"], BLEU, taille=11.8)
    s.boite(990, 205, 230, 76, ["Couples (SO(3))", "τ = −K_R J e_R − K_ω J ω + ω × Jω", "poussée T = f · b₃"], BLEU, taille=11.5)
    s.boite(720, 205, 230, 76, ["Mélangeur (--mix-prio)", "T, τ_x, τ_y d'abord ;", "τ_z réduit pour tenir dans [0, f_max]"], BLEU, taille=11.3)
    s.boite(720, 340, 230, 76, ["MuJoCo (pas de 2 ms)", "4 poussées ∈ [0 ; 2,8 N]", "+ couple de lacet des hélices"], BLEU, taille=11.5)
    s.boite(990, 340, 230, 76, ["État du drone", "v, R, ω (vrais) → contrôleur", "rendu + IMU → vision"], BLEU, taille=11.5)
    s.fleche([(950, 123), (990, 123)])
    s.fleche([(1220, 123), (1250, 123)])
    s.fleche([(1355, 161), (1355, 205)])
    s.fleche([(1250, 243), (1220, 243)])
    s.fleche([(990, 243), (950, 243)])
    s.fleche([(835, 281), (835, 340)])
    s.fleche([(950, 378), (990, 378)])
    s.fleche([(1105, 340), (1105, 281)], tirets=True)
    s.fleche([(1220, 378), (1380, 378), (1380, 281)], tirets=True)
    s.el.append(f'<text x="1090" y="470" text-anchor="middle" font-size="12" fill="#374151">f_max = 3 m g / 4 (poussée max = 3 × poids) ; intégrale bornée à 2 m/s², remise à 0 au contact</text>')
    s.el.append(f'<text x="1090" y="488" text-anchor="middle" font-size="12" fill="#374151">ψ_d gardé à moins de 60° du lacet réel ; K_R = 300, K_ω = 30 (multipliés par l\'inertie J)</text>')
    s.fleche([(640, 408), (680, 408), (680, 123), (720, 123)])
    return s.svg()


def structure():
    """Schéma simplifié du système (début de II.1)."""
    s = Svg(1500, 184)
    y, h = 80, 84
    cy = y + h / 2
    boites = [(30, 190, GRIS, ["Caméras stéréo", "images gauche et droite"]),
              (270, 210, BLEU, ["Vision stéréo", "points 3D", "dans le repère caméra"]),
              (530, 210, VERT, ["Carte de voxels", "libre, occupé, inconnu"]),
              (790, 210, ORANGE, ["Planification", "A* vers la cible"]),
              (1050, 210, ROUGE, ["Contrôle", "vitesse voulue,", "puis poussée des moteurs"]),
              (1310, 160, NOIR, ["Drone", "simulé (MuJoCo)"])]
    for x, w, c, l in boites:
        s.boite(x, y, w, h, l, c, taille=13)
    for (x1, w1, _, _), (x2, _, _, _) in zip(boites, boites[1:]):
        s.fleche([(x1 + w1, cy), (x2, cy)])
    s.fleche([(1390, y), (1390, 30), (125, 30), (125, y)], coul=GRIS, label="le drone se déplace : nouvelle image",
             lpos=(757, 22))
    return s.svg()


def png(svg_path):
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(device_scale_factor=2)
        pg.goto(svg_path.as_uri())
        el = pg.query_selector("svg")
        el.screenshot(path=str(svg_path.with_suffix(".png")))
        b.close()


if __name__ == "__main__":
    ICI.mkdir(exist_ok=True)
    for nom, f in (("architecture", architecture), ("controle", controle), ("structure", structure)):
        chemin = ICI / f"{nom}.svg"
        chemin.write_text(f(), encoding="utf8")
        png(chemin)
        print("->", chemin)
