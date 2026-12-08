"""Scène de test moderngl : un drone (DJI Avata 2) muni de deux caméras frontales
(gauche / droite) dans une scène avec un sol, une sphère et un mur percé.

Un panneau latéral permet de cocher les vues affichées : caméra 1 (gauche),
caméra 2 (droite), caméra fixe placée dans le monde, caméra de suivi. Les vues
cochées se partagent le reste de la fenêtre. Les collisions drone / obstacles
sont gérées (voir dynamique/collision.py).

Ce module est la bibliothèque (scène, drone, caméras). Le pilotage manuel est dans
scripts/pilotage_manuel.py, le vol autonome dans scripts/voler.py.

Contrôles :
  Z/Q/S/D ou W/A/S/D : avancer / gauche / reculer / droite (repère du drone)
  Espace / Ctrl      : monter / descendre
  Shift              : aller plus vite
  Souris             : X = lacet du drone, Y = inclinaison des caméras
                       (clic gauche dans une vue pour capturer, Échap pour libérer)
  Tab                : afficher / masquer la caméra de suivi
  Échap (non capturé): quitter
"""

import argparse
import math
import os
import random
import sys

import glfw
import moderngl
import numpy as np

from environments.batiment.building import ProceduralBuilding
from dynamique.collision import Box, Ground, Sphere
from graphics.gltf_loader import bounds, load_glb
from environments.foret.forest_env import FOREST_DENSITY_DEFAULT, ForestAssets, ForestEnv
from environments.ville.city_env import CityAssets, CityEnv
from graphics.ui_panel import PANEL_WIDTH, SidePanel
from dynamique import mujoco_flight
from dynamique.mujoco_flight import MujocoFlight
from environments.murs.walls_env import WallMaze
from environments.batiment.building import _building_program
from graphics import realisme
from graphics.realisme import Realisme, inject_shadow

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # racine du dépôt
DRONE_MODEL = os.path.join(ROOT, "assets", "models", "DJI_Avata2_Sketchfab.glb")

STEREO_BASELINE = 0.18     # distance entre les deux caméras (m)
CAMERA_FOVY = 60.0         # champ vertical des caméras du drone (degrés)
CAMERA_SETBACK = 0.03      # retrait des caméras derrière la face avant du drone (m)
SPLIT = "side_by_side"     # vues en colonnes ("side_by_side") ou en lignes ("stacked")
WINDOW_SIZE = (1860, 600)  # panneau de 270 px + vues
WORLD_CAMERA_POSITION = (12.0, 9.0, 6.0)   # caméra fixe du monde
WORLD_CAMERA_TARGET = (0.0, 3.0, -10.0)

# Environnements : valeur de settings["building_mode"]
ENV_BUILDING, ENV_WALLS, ENV_EMPTY, ENV_FOREST, ENV_CITY = 0, 1, 2, 3, 4
ENV_NAMES = {"batiment": ENV_BUILDING, "murs": ENV_WALLS, "vide": ENV_EMPTY, "foret": ENV_FOREST, "ville": ENV_CITY}
BUILDING_SPAWN = ((-2.7, 1.4, 2.0), -90.0)
LIGHT_DIR = (-0.4, -1.0, -0.3)   # direction du soleil (vers le bas)


# ---------------------------------------------------------------------------
# Maths caméra
# ---------------------------------------------------------------------------

def perspective(fovy_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2.0)
    m = np.zeros((4, 4), dtype="f4")
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye, target, up):
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.identity(4, dtype="f4")
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def translation(x, y, z):
    m = np.identity(4, dtype="f4")
    m[:3, 3] = (x, y, z)
    return m


class Camera:
    """Caméra yaw/pitch. Repère monde : Y vers le haut.

    Si `rotation` est donnée (colonnes droite, haut, avant en repère monde), elle remplace
    yaw/pitch : caméra fixée à un châssis qui s'incline (tangage et roulis).
    """

    def __init__(self, position, yaw=-90.0, pitch=0.0, fovy=60.0, near=0.1):
        self.position = np.array(position, dtype="f4")
        self.yaw = yaw
        self.pitch = pitch
        self.fovy = fovy
        self.near = near
        self.rotation = None

    @property
    def forward(self):
        if self.rotation is not None:
            return self.rotation[:, 2].astype("f4")
        y, p = math.radians(self.yaw), math.radians(self.pitch)
        return np.array([math.cos(p) * math.cos(y), math.sin(p), math.cos(p) * math.sin(y)], dtype="f4")

    @property
    def right(self):
        if self.rotation is not None:
            return self.rotation[:, 0].astype("f4")
        r = np.cross(self.forward, np.array([0, 1, 0], dtype="f4"))
        return r / np.linalg.norm(r)

    @property
    def up(self):
        if self.rotation is not None:
            return self.rotation[:, 1].astype("f4")
        return np.cross(self.right, self.forward)

    def view(self):
        up = self.rotation[:, 1] if self.rotation is not None else (0.0, 1.0, 0.0)
        return look_at(self.position, self.position + self.forward, np.array(up, dtype="f4"))

    def projection(self, aspect):
        return perspective(self.fovy, aspect, self.near, 500.0)

    def intrinsics(self, width, height):
        """Matrice K (convention vision) pour une image width x height, pixels indicés depuis 0.
        Le centre du pixel (i, j) est en (i + 0.5, j + 0.5) pour OpenGL : l'axe optique tombe en ((W-1)/2, (H-1)/2)."""
        f = (height / 2.0) / math.tan(math.radians(self.fovy) / 2.0)
        return np.array([[f, 0, (width - 1) / 2.0], [0, f, (height - 1) / 2.0], [0, 0, 1]])


class ChaseCamera:
    """Caméra extérieure qui suit le drone (derrière et au-dessus), orientable en inclinaison."""

    def __init__(self, drone, distance=1.1, height=0.35, fovy=60.0):
        self.drone, self.distance, self.height, self.fovy = drone, distance, height, fovy

    @property
    def position(self):
        p = math.radians(self.drone.camera_pitch)
        # Orbite verticale autour du drone selon l'inclinaison de caméra
        fwd_dist = self.distance * math.cos(p * 0.7)
        h = self.height - math.sin(p) * self.distance * 0.6
        return (self.drone.position - self.drone.forward * fwd_dist
                + np.array([0, max(0.1, h), 0])).astype("f4")

    def view(self):
        p = math.radians(self.drone.camera_pitch)
        # La cible s'élève ou s'abaisse pour orienter le regard dans la direction visée
        target = (self.drone.position + np.array([0, 0.15 + math.sin(p) * 2.0, 0])
                  + self.drone.forward * max(0.0, math.cos(p)) * 2.5).astype("f4")
        return look_at(self.position, target, np.array([0, 1, 0], dtype="f4"))

    def projection(self, aspect):
        return perspective(self.fovy, aspect, 0.05, 500.0)


class LookAtCamera:
    """Caméra fixe placée dans le monde, qui regarde un point donné."""

    def __init__(self, position, target, fovy=60.0):
        self.position = np.array(position, dtype="f4")
        self.target = np.array(target, dtype="f4")
        self.fovy = fovy

    def view(self):
        return look_at(self.position, self.target, np.array([0, 1, 0], dtype="f4"))

    def projection(self, aspect):
        return perspective(self.fovy, aspect, 0.05, 500.0)


# ---------------------------------------------------------------------------
# Géométrie
# ---------------------------------------------------------------------------

def make_sphere(radius=1.0, stacks=32, slices=64):
    """Retourne (vertices[pos(3), normal(3), uv(2)], indices)."""
    verts = []
    for i in range(stacks + 1):
        phi = math.pi * i / stacks
        v = i / stacks
        for j in range(slices + 1):
            theta = 2.0 * math.pi * j / slices
            u = j / slices
            n = (math.sin(phi) * math.cos(theta), math.cos(phi), math.sin(phi) * math.sin(theta))
            verts.extend((radius * n[0], radius * n[1], radius * n[2], *n, u, v))
    idx = []
    for i in range(stacks):
        for j in range(slices):
            a = i * (slices + 1) + j
            b = a + slices + 1
            idx.extend((a, b, a + 1, a + 1, b, b + 1))
    return np.array(verts, dtype="f4"), np.array(idx, dtype="i4")


def make_ground(size=300.0):
    s = size / 2.0
    verts = [
        -s, 0, -s,  0, 1, 0,  0, 0,
         s, 0, -s,  0, 1, 0,  s, 0,
         s, 0,  s,  0, 1, 0,  s, s,
        -s, 0,  s,  0, 1, 0,  0, s,
    ]
    idx = [0, 2, 1, 0, 3, 2]
    return np.array(verts, dtype="f4"), np.array(idx, dtype="i4")


def make_box(half):
    """Boîte centrée à l'origine, demi-dimensions half = (hx, hy, hz)."""
    verts, idx = [], []
    for axis in range(3):
        u_ax, v_ax = [(1, 2), (2, 0), (0, 1)][axis]
        for sign in (-1.0, 1.0):
            n = [0.0, 0.0, 0.0]
            n[axis] = sign
            base = len(verts) // 8
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = [0.0, 0.0, 0.0]
                p[axis], p[u_ax], p[v_ax] = sign, a, b
                uv = ((a + 1.0) * 0.5, (b + 1.0) * 0.5)
                verts.extend((p[0] * half[0], p[1] * half[1], p[2] * half[2], *n, *uv))
            idx.extend((base, base + 1, base + 2, base, base + 2, base + 3))
    return np.array(verts, dtype="f4"), np.array(idx, dtype="i4")


VERTEX_SHADER = """
#version 330
uniform mat4 u_proj;
uniform mat4 u_view;
uniform mat4 u_model;
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
void main() {
    vec4 w = u_model * vec4(in_pos, 1.0);
    v_world = w.xyz;
    v_normal = mat3(u_model) * in_normal;
    v_uv = in_uv;
    gl_Position = u_proj * u_view * w;
}
"""

FRAGMENT_SHADER = """
#version 330
uniform vec3 u_color;
uniform vec3 u_light_dir;
uniform vec3 u_eye;
uniform bool u_grid;
uniform bool u_use_texture;
uniform sampler2D u_texture;
in vec3 v_world;
in vec3 v_normal;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 n = normalize(v_normal);
    vec3 l = normalize(-u_light_dir);
    float sh = shadow_factor(v_world, n, l);
    float diff = max(dot(n, l), 0.0) * sh;
    vec3 v = normalize(u_eye - v_world);
    float spec = pow(max(dot(reflect(-l, n), v), 0.0), 32.0) * 0.25;
    vec3 base = u_color;
    if (u_use_texture) {
        base = texture(u_texture, v_uv).rgb;
    }
    if (u_grid) {
        vec2 g = abs(fract(v_world.xz) - 0.5);
        float line = step(0.48, max(g.x, g.y));
        base = mix(base, vec3(0.15), line);
    }
    vec3 c = base * (0.25 + 0.75 * diff) + vec3(spec * sh);
    // brouillard léger pour la profondeur
    float d = length(u_eye - v_world);
    c = mix(c, vec3(0.55, 0.7, 0.9), clamp((d - 45.0) / 100.0, 0.0, 1.0));
    f_color = vec4(c, 1.0);
}
"""
FRAGMENT_SHADER = inject_shadow(FRAGMENT_SHADER)


class Scene:
    """Contient les objets (et leurs collisionneurs) et sait se dessiner depuis une caméra."""

    def __init__(self, ctx, maze_seed=0):
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
        self.objects = []  # objets de base (sol, sphère, etc.)
        self.base_colliders = [Ground(0.0)]
        self.texture_cache = {}

        # Sol quadrillé par défaut
        v, i = make_ground(300.0)
        self.add(v, i, np.identity(4, dtype="f4"), (0.75, 0.75, 0.75), grid=True)

        # Bâtiment industriel procédural (vol intérieur + shader architectural)
        self.procedural_building = ProceduralBuilding(self.ctx, origin=(0.0, 0.0, -12.0))

        # Environnement « murs troués » (placé à l'écart, en x = 60)
        self.wall_maze = WallMaze(self.ctx, seed=maze_seed)
        # Forêt (placée en x = -80) : chargée à la première sélection (modèles et textures)
        self.forest_assets = None
        self.forest = None
        self.forest_seed = maze_seed
        self.forest_density = FOREST_DENSITY_DEFAULT
        # Ville (placée en z = 120) : chargée à la première sélection (GLB, textures, boîtes de collision)
        self.city_assets = None
        self.city = None
        self.city_seed = maze_seed
        v, i = make_sphere(0.25)
        self.target_vao = self.make_vao(v, i)

        # Sphère et mur de test conservés dans la scène
        v, i = make_sphere(1.0)
        self.add(v, i, translation(14.0, 1.0, -5.0), (0.85, 0.25, 0.2), collider=Sphere((14.0, 1.0, -5.0), 1.0))
        self.add_wall_with_hole(z=-28.0)

        # Environnement actif : ENV_BUILDING, ENV_WALLS ou ENV_EMPTY
        self.building_mode = ENV_BUILDING

        # Rendu réaliste optionnel (ombres, SSAO, effets caméra) : tout désactivé par défaut
        self.fx = Realisme(ctx)

    @property
    def colliders(self):
        """Collisionneurs dynamiques selon le modèle de bâtiment actif.
        La liste est mise en cache tant que l'environnement et ses collisionneurs ne changent pas :
        MujocoFlight.sync_scene la reconnaît alors par identité, sans comparer ses éléments."""
        env = None
        if self.building_mode == ENV_BUILDING and self.procedural_building is not None:
            env = self.procedural_building
        elif self.building_mode == ENV_WALLS:
            env = self.wall_maze
        elif self.building_mode == ENV_FOREST and self.forest is not None:
            env = self.forest
        elif self.building_mode == ENV_CITY and self.city is not None:
            env = self.city
        if env is None:
            return self.base_colliders
        key = (env, len(self.base_colliders), len(env.colliders))
        cache = getattr(self, "_colliders_cache", None)
        if cache is None or cache[0][0] is not key[0] or cache[0][1:] != key[1:]:
            self._colliders_cache = cache = (key, [*self.base_colliders, *env.colliders])
        return cache[1]

    def ensure_forest(self):
        if self.forest is None:
            self.forest_assets = ForestAssets(self.ctx)
            self.forest = ForestEnv(self.ctx, self.forest_assets, seed=self.forest_seed,
                                    tree_density=self.forest_density)
        return self.forest

    def ensure_city(self):
        if self.city is None:
            self.city_assets = CityAssets(self.ctx)
            self.city = CityEnv(self.ctx, self.city_assets, seed=self.city_seed)
        return self.city

    def regenerate_city(self, seed):
        """Même ville, nouveau tirage du départ et de la cible."""
        self.ensure_city().release()
        self.city_seed = seed
        self.city = CityEnv(self.ctx, self.city_assets, seed=seed)

    def regenerate_forest(self, seed, density=None):
        self.ensure_forest().release()
        self.forest_seed = seed
        if density is not None:
            self.forest_density = density
        self.forest = ForestEnv(self.ctx, self.forest_assets, seed=seed, tree_density=self.forest_density)

    def regenerate_maze(self, seed):
        self.wall_maze.release()
        self.wall_maze = WallMaze(self.ctx, seed=seed)

    def spawn(self, mode):
        if mode == ENV_WALLS:
            return self.wall_maze.spawn
        if mode == ENV_FOREST:
            return self.ensure_forest().spawn
        if mode == ENV_CITY:
            return self.ensure_city().spawn
        return BUILDING_SPAWN

    def overview_camera(self, mode):
        if mode == ENV_WALLS:
            return self.wall_maze.overview_camera
        if mode == ENV_FOREST:
            return self.ensure_forest().overview_camera
        if mode == ENV_CITY:
            return self.ensure_city().overview_camera
        return WORLD_CAMERA_POSITION, WORLD_CAMERA_TARGET

    def target(self):
        """Cible de l'environnement actif, ou None."""
        if self.building_mode == ENV_WALLS:
            return self.wall_maze.target
        if self.building_mode == ENV_FOREST and self.forest is not None:
            return self.forest.target
        if self.building_mode == ENV_CITY and self.city is not None:
            return self.city.target
        return None

    def target_items(self):
        """Repère vert de la cible (murs, forêt), pour les vues extérieures."""
        target = self.target()
        if target is None:
            return []
        return [(self.target_vao, translation(*target), (0.1, 0.9, 0.2), False)]

    def make_texture(self, img):
        """Convertit une image PIL en texture ModernGL avec mipmapping."""
        if img is None:
            return None
        key = id(img)
        if key in self.texture_cache:
            return self.texture_cache[key]
        tex = self.ctx.texture(img.size, 3, img.convert("RGB").tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.texture_cache[key] = tex
        return tex

    def make_vao(self, vertices, indices):
        vbo = self.ctx.buffer(vertices.tobytes())
        ibo = self.ctx.buffer(indices.tobytes())
        return self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 2f", "in_pos", "in_normal", "in_uv")], ibo)

    def add(self, vertices, indices, model, color, grid=False, texture=None, collider=None):
        self.objects.append((self.make_vao(vertices, indices), model, color, grid, texture))
        if collider is not None:
            self.base_colliders.append(collider)

    def add_box(self, center, half, color):
        v, i = make_box(half)
        self.add(v, i, translation(*center), color, collider=Box(center, half))

    def add_wall_with_hole(self, z, width=6.0, height=3.0, thickness=0.2,
                           hole=(0.6, 0.6), hole_center=(0.0, 1.5), color=(0.6, 0.55, 0.5)):
        """Mur de test perpendiculaire à Z, percé d'un trou rectangulaire (4 boîtes)."""
        hw, hh = hole[0] / 2.0, hole[1] / 2.0
        cx, cy = hole_center
        t = thickness / 2.0
        left, right = -width / 2.0, width / 2.0
        self.add_box(((left + cx - hw) / 2.0, height / 2.0, z), ((cx - hw - left) / 2.0, height / 2.0, t), color)
        self.add_box(((right + cx + hw) / 2.0, height / 2.0, z), ((right - cx - hw) / 2.0, height / 2.0, t), color)
        self.add_box((cx, (cy - hh) / 2.0, z), (hw, (cy - hh) / 2.0, t), color)
        self.add_box((cx, (cy + hh + height) / 2.0, z), (hw, (height - cy - hh) / 2.0, t), color)

    def render(self, camera, aspect, extra=(), building_mode=0):
        """Dessine la scène dans le viewport courant (avec les options de rendu réaliste de self.fx)."""
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.building_mode = building_mode
        fx = self.fx
        for prog in (self.prog, _building_program(self.ctx),
                     self.forest_assets.prog if self.forest_assets is not None else None,
                     self.city_assets.prog if self.city_assets is not None else None):
            fx.register(prog)
        env = {ENV_BUILDING: self.procedural_building, ENV_WALLS: self.wall_maze,
               ENV_FOREST: self.forest, ENV_CITY: self.city}.get(building_mode)
        fx.prepare_shadows((building_mode, id(env)), camera, LIGHT_DIR,
                           lambda cam: self._draw(cam, 1.0, ()))
        is_drone_cam = isinstance(camera, Camera)
        if fx.wants_post(camera, is_drone_cam):
            fx.render_post(camera, is_drone_cam, aspect, lambda cam, a: self._draw(cam, a, extra))
        else:
            self._draw(camera, aspect, extra)

    def _draw(self, camera, aspect, extra):
        # 1. Rendu du bâtiment procédural avec son shader architectural dédié
        if self.building_mode == ENV_BUILDING and self.procedural_building is not None:
            self.procedural_building.render(camera, aspect, light_dir=LIGHT_DIR)
        elif self.building_mode == ENV_WALLS:
            self.wall_maze.render(camera, aspect, light_dir=LIGHT_DIR)
        elif self.building_mode == ENV_FOREST and self.forest is not None:
            self.forest.render(camera, aspect, light_dir=LIGHT_DIR)
        elif self.building_mode == ENV_CITY and self.city is not None:
            self.city.render(camera, aspect, light_dir=LIGHT_DIR)

        # 2. Rendu des objets standard (sol, sphère, drone)
        self.prog["u_proj"].write(camera.projection(aspect).T.copy().tobytes())
        self.prog["u_view"].write(camera.view().T.copy().tobytes())
        self.prog["u_light_dir"].value = LIGHT_DIR
        self.prog["u_eye"].value = tuple(float(c) for c in camera.position)

        items_to_render = [*self.objects, *extra]

        for item in items_to_render:
            vao, model, color, grid = item[:4]
            tex = item[4] if len(item) > 4 else None
            self.prog["u_model"].write(model.T.copy().tobytes())
            self.prog["u_color"].value = color
            self.prog["u_grid"].value = grid
            if tex is not None:
                tex.use(location=0)
                self.prog["u_use_texture"].value = True
            else:
                self.prog["u_use_texture"].value = False
            vao.render()


# ---------------------------------------------------------------------------
# Drone
# ---------------------------------------------------------------------------

class Drone:
    """Drone commandé en vitesse (m/s, repère drone) et en vitesse de lacet.

    La dynamique et les chocs sont calculés par MuJoCo (mujoco_flight.py : quadrotor à 4 moteurs,
    contrôleur en cascade). Les caméras sont fixées au châssis (elles suivent tangage et roulis)
    ou stabilisées (lacet seul).
    """

    def __init__(self, scene, position, yaw=-90.0):
        self.scene = scene
        self.position = np.array(position, dtype="f8")
        self.velocity = np.zeros(3, dtype="f8")   # vitesse en repère monde (m/s)
        self.yaw = float(yaw)                     # lacet (degrés)
        self.pitch = 0.0                          # tangage châssis (degrés)
        self.roll = 0.0                           # roulis châssis (degrés)
        self.camera_pitch = 0.0                   # inclinaison caméra (degrés)
        self.contact = False

        parts = load_glb(DRONE_MODEL)
        lo, hi = bounds(parts)
        self.center_offset = (lo + hi) / 2.0           # centre de la boîte dans le repère modèle
        size = hi - lo                                 # (gauche-droite, hauteur, longueur)
        self.half = size / 2.0                         # demi-dimensions (droite, haut, avant)
        self.parts = [
            (scene.make_vao(v, i), tuple(max(c, 0.03) for c in color), scene.make_texture(tex_img) if tex_img else None)
            for v, i, color, tex_img in parts
        ]

        self.cameras = [Camera(position, fovy=CAMERA_FOVY, near=0.02) for _ in range(2)]
        self.cams_on_chassis = True   # False : caméras stabilisées (lacet seul)
        self.flight = MujocoFlight(self.half, scene.colliders, self.position, self.yaw)
        self.flight_pos = self.position.copy()   # dernière position donnée par MuJoCo (détecte les téléportations)
        self.update_cameras()

    def body_axes(self):
        """Axes du châssis en repère monde : (avant, gauche, haut)."""
        R = self.flight.rotation
        return R[:, 0], R[:, 1], R[:, 2]

    @property
    def forward(self):
        """Vecteur avant horizontal unitaire."""
        y = math.radians(self.yaw)
        return np.array([math.cos(y), 0.0, math.sin(y)])

    @property
    def right(self):
        """Vecteur droite horizontal unitaire."""
        return np.cross(self.forward, (0.0, 1.0, 0.0))

    def model_matrix(self):
        """Repère modèle (+X gauche, +Y haut, +Z avant) -> monde, orientation complète du châssis."""
        fwd, left, up = self.body_axes()
        rot4 = np.identity(4, dtype="f4")
        rot4[:3, :3] = np.column_stack([left, up, fwd])
        m = translation(*self.position) @ rot4 @ translation(*(-self.center_offset))
        return m.astype("f4")

    def update_cameras(self):
        """Les caméras sont juste derrière la face avant, à ±baseline/2 du centre.

        En retrait de CAMERA_SETBACK pour rester dans la coque quand le drone touche un obstacle.
        """
        if self.cams_on_chassis:
            # Caméras solidaires du châssis : la paire reste rectifiée, mais suit tangage et roulis
            fwd, left, up = self.body_axes()
            right = -left
        else:
            fwd, right, up = self.forward, self.right, np.array([0.0, 1.0, 0.0])
        p = math.radians(self.camera_pitch)
        cam_fwd = math.cos(p) * fwd + math.sin(p) * up
        cam_up = -math.sin(p) * fwd + math.cos(p) * up
        front = self.position + fwd * (self.half[2] - CAMERA_SETBACK)
        for cam, side in zip(self.cameras, (-0.5, 0.5)):  # gauche, droite
            cam.position = (front + right * side * STEREO_BASELINE).astype("f4")
            cam.rotation = np.column_stack([right, cam_up, cam_fwd])
            cam.yaw, cam.pitch = self.yaw, self.camera_pitch

    def update(self, dt, cmd_velocity=None, cmd_yaw_rate=0.0):
        """Avance la simulation de dt secondes.

        cmd_velocity : vecteur [v_fwd, v_right, v_up] en m/s dans le repère drone (lacet seul).
        cmd_yaw_rate : vitesse angulaire en lacet (deg/s).
        Retourne True si le drone touche un obstacle.
        """
        v_fwd_cmd, v_right_cmd, v_up_cmd = np.zeros(3) if cmd_velocity is None else cmd_velocity
        # Vitesse désirée en repère monde
        v_target = (self.forward * v_fwd_cmd +
                    self.right * v_right_cmd +
                    np.array([0.0, v_up_cmd, 0.0]))

        flight = self.flight
        flight.sync_scene(self.scene.colliders)
        if not np.allclose(self.position, self.flight_pos):
            # Position changée de l'extérieur (téléportation, changement d'environnement)
            flight.reset(self.position, self.yaw, self.velocity)
        hit = flight.step(dt, v_target, cmd_yaw_rate)
        self.position = flight.position
        self.flight_pos = self.position.copy()
        self.velocity = flight.velocity
        self.yaw = flight.yaw_deg
        fwd, left, _ = self.body_axes()
        self.pitch = math.degrees(-math.asin(np.clip(fwd[1], -1.0, 1.0)))   # > 0 : nez vers le bas
        self.roll = math.degrees(math.asin(np.clip(left[1], -1.0, 1.0)))    # > 0 : penché à droite
        self.contact = hit
        self.update_cameras()
        return hit

    def render_items(self):
        m = self.model_matrix()
        return [(vao, m, color, False, tex) for vao, color, tex in self.parts]
