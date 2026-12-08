"""Affichage de la vidéo de vol : vue de dessus de la carte de voxels, panneau caméra, texte."""

import math

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle

import inspect

from vision.follow import follow
from vision.planner import classify

PANEL_W, PANEL_H = 640, 480          # vue caméra et vue de suivi
TOP_W, TOP_H = 720, 2 * PANEL_H      # vue de dessus

# Valeurs par défaut lues directement dans vision/follow.py et vision/planner.py
_defaults = lambda f: {k: p.default for k, p in inspect.signature(f).parameters.items()
                       if p.default is not inspect.Parameter.empty}
FOLLOW_DEF = _defaults(follow)
CLASSIFY_DEF = _defaults(classify)


class TopView:
    """Vue de dessus matplotlib, figure créée une fois et mise à jour à chaque image."""

    def __init__(self, vm, args, scene, goal_w, p0):
        self.vm, self.args = vm, args
        self.j0 = int(np.ceil((args.ymin - vm.origin[1]) / args.voxel))
        self.j1 = int(np.floor((args.ymax - vm.origin[1]) / args.voxel))
        sx, sz = vm.shape[0] * args.voxel, vm.shape[2] * args.voxel
        ext = [vm.origin[0], vm.origin[0] + sx, vm.origin[2], vm.origin[2] + sz]
        dpi = 100
        self.fig, self.ax = plt.subplots(figsize=(TOP_W / dpi, TOP_H / dpi), dpi=dpi)
        ax = self.ax
        cmap = ListedColormap(["#d9d9d9", "#8fd18f", "#d62728"])
        self.im = ax.imshow(np.zeros((vm.shape[2], vm.shape[0]), np.int8), origin="lower",
                            cmap=cmap, vmin=0, vmax=2, extent=ext, alpha=0.85, interpolation="nearest")
        if scene.forest is not None:
            for o in scene.forest.obstacles:
                ax.add_patch(Circle((o["center"][0], o["center"][2]), o["radius"], fill=False, ec="k", lw=0.6))
        self.path_line, = ax.plot([], [], "-", c="tab:blue", lw=1.5, label="chemin A* courant")
        self.traj_line, = ax.plot([], [], "-", c="tab:orange", lw=2, label="trajectoire")
        self.drone_pt, = ax.plot([], [], "o", c="tab:orange", mec="k", ms=7)
        self.fov_line, = ax.plot([], [], "-", c="k", lw=0.8)
        ax.plot(*goal_w[[0, 2]], "g*", ms=14, label="cible")
        ax.plot(*p0[[0, 2]], "b^", ms=8, label="départ")
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
        ax.legend(loc="upper right", fontsize=7)
        self.title = ax.set_title("Vue de dessus, t = 00.00 s\n(gris inconnu, vert libre, rouge occupé ; cercles = troncs réels)",
                                  fontsize=10)
        self.fig.tight_layout()

    def draw(self, traj, path_w, pos, yaw_deg, t_sim, half_fov_deg, rng):
        L = self.vm.map[:, self.j0:self.j1 + 1, :]
        state = np.zeros(L.shape, np.int8); state[L < 0] = 1; state[L > 0] = 2
        self.im.set_data(state.max(axis=1).T)
        tr = np.asarray(traj)
        self.traj_line.set_data(tr[:, 0], tr[:, 2])
        if path_w is not None:
            self.path_line.set_data(path_w[:, 0], path_w[:, 2])
        else:
            self.path_line.set_data([], [])
        self.drone_pt.set_data([pos[0]], [pos[2]])
        y = math.radians(yaw_deg); h = math.radians(half_fov_deg)
        a = (pos[0] + rng * math.cos(y - h), pos[2] + rng * math.sin(y - h))
        b = (pos[0] + rng * math.cos(y + h), pos[2] + rng * math.sin(y + h))
        self.fov_line.set_data([a[0], pos[0], b[0]], [a[1], pos[2], b[1]])
        self.title.set_text(f"Vue de dessus, t = {t_sim:5.2f} s\n(gris inconnu, vert libre, rouge occupé ; cercles = troncs réels)")
        self.fig.canvas.draw()
        img = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3]
        return cv2.resize(img, (TOP_W, TOP_H))


def camera_panel(img, ptsL, Z, z_max):
    """Image gauche réduite + points appariés colorés par profondeur (proche rouge, loin bleu)."""
    H, W = img.shape[:2]
    out = cv2.resize(img, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
    if len(ptsL):
        s = PANEL_W / W
        q = np.clip(Z / z_max, 0, 1)
        cols = (plt.cm.jet_r(q)[:, :3] * 255).astype(np.uint8)
        for (u, v), c in zip(ptsL * s, cols):
            cv2.circle(out, (int(u), int(v)), 2, tuple(int(x) for x in c), -1)
    return out


def put_lines(img, lines, org=(8, 20), scale=0.5, col2=None, contour=False):
    """Texte blanc (cerclé de noir si contour=True). Une ligne peut être (gauche, droite) : la droite est alignée à col2."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    for k, line in enumerate(lines):
        y = org[1] + int(22 * scale / 0.5) * k
        parts = [(line, org[0])] if isinstance(line, str) else []
        if not isinstance(line, str):
            (w, _), _ = cv2.getTextSize(line[1], font, scale, 1)
            parts = [(line[0], org[0]), (line[1], org[0] + col2 - w)]
        for txt, x in parts:
            if contour:
                cv2.putText(img, txt, (x, y), font, scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, txt, (x, y), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


class TopViewAltitude(TopView):
    """Vue de dessus = couche de voxels à l'altitude du drone, avec les seuils de classify
    (la vue de test_full prend le max sur toute la tranche : un linteau au-dessus d'une ouverture la cache)."""

    def draw(self, traj, path_w, pos, yaw_deg, t_sim, half_fov_deg, rng):
        vm = self.vm
        j = int(np.clip(vm.world_to_idx(np.asarray(pos, float))[1], 0, vm.shape[1] - 1))
        L = vm.map[:, j, :]
        state = np.zeros(L.shape, np.int8)
        state[L < -CLASSIFY_DEF["seuil_free"]] = 1
        state[L > CLASSIFY_DEF["seuil_occ"]] = 2
        self.im.set_data(state.T)
        tr = np.asarray(traj)
        self.traj_line.set_data(tr[:, 0], tr[:, 2])
        self.path_line.set_data(*((path_w[:, 0], path_w[:, 2]) if path_w is not None else ([], [])))
        self.drone_pt.set_data([pos[0]], [pos[2]])
        y, h = math.radians(yaw_deg), math.radians(half_fov_deg)
        a = (pos[0] + rng * math.cos(y - h), pos[2] + rng * math.sin(y - h))
        b = (pos[0] + rng * math.cos(y + h), pos[2] + rng * math.sin(y + h))
        self.fov_line.set_data([a[0], pos[0], b[0]], [a[1], pos[2], b[1]])
        self.title.set_text(f"Vue de dessus, t = {t_sim:5.2f} s, couche y = {pos[1]:.2f} m (altitude du drone)\n"
                            "(gris inconnu, vert libre, rouge occupé, seuils de classify)")
        self.fig.canvas.draw()
        img = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3]
        return cv2.resize(img, (TOP_W, TOP_H))
