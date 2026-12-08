"""Pilotage manuel du drone (clavier, souris, manette) dans la scène 3D.

Lancement (depuis la racine du dépôt) :
    python scripts/pilotage_manuel.py
    python scripts/pilotage_manuel.py --env foret --seed 3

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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # racine du dépôt

import glfw
import moderngl
import numpy as np

from dynamique import mujoco_flight
from environments.foret.forest_env import FOREST_DENSITY_DEFAULT
from graphics import realisme
from graphics.scene import (ENV_CITY, ENV_FOREST, ENV_NAMES, SPLIT, STEREO_BASELINE, WINDOW_SIZE,
                            ChaseCamera, Drone, LookAtCamera, Scene)
from graphics.ui_panel import PANEL_WIDTH, SidePanel


# ---------------------------------------------------------------------------
# Contrôleur manette
# ---------------------------------------------------------------------------

def deadzone(val, threshold=0.15):
    if abs(val) < threshold:
        return 0.0
    return math.copysign((abs(val) - threshold) / (1.0 - threshold), val)


def read_gamepad():
    """Lit les entrées analogiques de la manette (si présente et reconnue)."""
    if not glfw.joystick_present(glfw.JOYSTICK_1):
        return None

    if glfw.joystick_is_gamepad(glfw.JOYSTICK_1):
        state = glfw.get_gamepad_state(glfw.JOYSTICK_1)
        axes = state.axes
        buttons = state.buttons

        # Stick gauche : translation horizontale (X = droite/gauche, Y = avant/arrière)
        fwd = -deadzone(axes[glfw.GAMEPAD_AXIS_LEFT_Y])
        right = deadzone(axes[glfw.GAMEPAD_AXIS_LEFT_X])

        # Stick droit : rotation lacet (X) et regard vertical haut/bas (Y)
        yaw_cmd = deadzone(axes[glfw.GAMEPAD_AXIS_RIGHT_X])
        cam_pitch_cmd = -deadzone(axes[glfw.GAMEPAD_AXIS_RIGHT_Y])

        # Altitude : Gâchettes RT (monter) / LT (descendre) + Bumpers RB/LB + Boutons A/B
        up = 0.0
        rt = axes[glfw.GAMEPAD_AXIS_RIGHT_TRIGGER]
        lt = axes[glfw.GAMEPAD_AXIS_LEFT_TRIGGER]
        if rt > 0.1:
            up += rt
        if lt > 0.1:
            up -= lt
        if buttons[glfw.GAMEPAD_BUTTON_RIGHT_BUMPER] or buttons[glfw.GAMEPAD_BUTTON_A]:
            up += 1.0
        if buttons[glfw.GAMEPAD_BUTTON_LEFT_BUMPER] or buttons[glfw.GAMEPAD_BUTTON_B]:
            up -= 1.0
        up = float(np.clip(up, -1.0, 1.0))

        boost = bool(buttons[glfw.GAMEPAD_BUTTON_LEFT_THUMB] or buttons[glfw.GAMEPAD_BUTTON_RIGHT_BUMPER])
        reset_cam = bool(buttons[glfw.GAMEPAD_BUTTON_Y])
    else:
        # Fallback pour manettes USB génériques
        raw_axes = glfw.get_joystick_axes(glfw.JOYSTICK_1)[0]
        raw_buttons = glfw.get_joystick_buttons(glfw.JOYSTICK_1)[0]
        fwd = -deadzone(raw_axes[1]) if len(raw_axes) > 1 else 0.0
        right = deadzone(raw_axes[0]) if len(raw_axes) > 0 else 0.0
        yaw_cmd = deadzone(raw_axes[2]) if len(raw_axes) > 2 else 0.0
        cam_pitch_cmd = -deadzone(raw_axes[3]) if len(raw_axes) > 3 else 0.0
        up = 0.0
        if len(raw_buttons) > 0 and raw_buttons[0]:
            up += 1.0
        if len(raw_buttons) > 1 and raw_buttons[1]:
            up -= 1.0
        boost = bool(len(raw_buttons) > 5 and raw_buttons[5])
        reset_cam = bool(len(raw_buttons) > 3 and raw_buttons[3])

    return {
        "fwd": fwd,
        "right": right,
        "up": up,
        "yaw": yaw_cmd,
        "cam_pitch": cam_pitch_cmd,
        "boost": boost,
        "reset_cam": reset_cam,
    }


# ---------------------------------------------------------------------------
# Fenêtre et boucle principale
# ---------------------------------------------------------------------------

def tile_viewports(x0, w, h, n):
    """Découpe la zone [x0, x0 + w] x [0, h] en n vues (colonnes ou lignes selon SPLIT)."""
    if n == 0:
        return []
    if SPLIT == "stacked":
        edges = [round(h * k / n) for k in range(n + 1)]
        return [(x0, h - edges[k + 1], w, edges[k + 1] - edges[k]) for k in range(n)]
    edges = [round(w * k / n) for k in range(n + 1)]
    return [(x0 + edges[k], 0, edges[k + 1] - edges[k], h) for k in range(n)]


def main():
    parser = argparse.ArgumentParser(description="Simulation de drone stéréo")
    parser.add_argument("--env", choices=sorted(ENV_NAMES), default="murs", help="environnement de départ")
    parser.add_argument("--seed", type=int, default=0, help="graine des environnements « murs » et « foret »")
    parser.add_argument("--realisme", default=None,
                        help="rendu réaliste : liste parmi " + ",".join(realisme.OPTIONS) + ", ou « tout », « aucun » (défaut : tout sauf distorsion)")
    args = parser.parse_args()
    start_mode = ENV_NAMES[args.env]

    if not glfw.init():
        sys.exit("Impossible d'initialiser GLFW")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
    window = glfw.create_window(*WINDOW_SIZE, "Simulation drone", None, None)
    if not window:
        glfw.terminate()
        sys.exit("Impossible de créer la fenêtre")
    glfw.make_context_current(window)
    glfw.swap_interval(1)

    ctx = moderngl.create_context()
    scene = Scene(ctx, maze_seed=args.seed)
    scene.building_mode = start_mode
    if args.realisme is not None:
        on = realisme.parse_options(args.realisme)
        for k in realisme.OPTIONS:
            scene.fx.options[k] = k in on
    spawn_pos, spawn_yaw = scene.spawn(start_mode)
    drone = Drone(scene, position=spawn_pos, yaw=spawn_yaw)
    panel = SidePanel()

    # Paramètres de l'interface et du contrôle
    settings = {
        "max_speed": 8.0,          # vitesse max par défaut (m/s) -> ~29 km/h
        "ctrl_kv": mujoco_flight.KV,   # gain proportionnel du contrôleur de vitesse (1/s)
        "ctrl_ki": mujoco_flight.KI,   # gain intégral
        "ctrl_tilt": math.degrees(mujoco_flight.TILT_MAX),  # inclinaison max (°), limite le freinage
        "yaw_sens": 1.0,           # sensibilité rotation lacet
        "cam_sens": 1.0,           # sensibilité caméra
        "gamepad_enabled": True,
        "gamepad_connected": False,
        "gamepad_name": "",
        "show_grid": True,         # sol requadrillé par défaut
        "building_mode": start_mode,  # ENV_BUILDING, ENV_WALLS ou ENV_EMPTY
        "teleport": None,          # tuple (pos, yaw) si téléportation demandée
        "maze_seed": args.seed,
        "regen_maze": False,       # bouton « Nouveaux murs »
        "maze_spawn": scene.wall_maze.spawn,
        "maze_info": [],
        "regen_forest": False,     # bouton « Nouvelle forêt »
        "forest_density": FOREST_DENSITY_DEFAULT * 100.0,  # arbres / 100 m²
        "regen_forest_density": False,
        "forest_spawn": None,
        "forest_info": [],
        "regen_city": False,       # bouton « Nouveau départ / cible » de la ville
        "city_spawn": None,
        "city_info": [],
        "cams_on_chassis": drone.cams_on_chassis,  # False : caméras stabilisées
        "fx": scene.fx,            # rendu réaliste (options et réglages modifiés par le panneau)
    }
    last_mode = start_mode

    # [libellé, actif, caméra] : l'ordre est celui d'affichage, de gauche à droite.
    world_cam = LookAtCamera(*scene.overview_camera(start_mode))
    views = [
        ["Caméra 1 (gauche)", True, drone.cameras[0]],
        ["Caméra 2 (droite)", True, drone.cameras[1]],
        ["Caméra fixe (monde)", True, world_cam],
        ["Caméra de suivi", False, ChaseCamera(drone)],
    ]

    def update_env_info():
        maze = scene.wall_maze
        counts = maze.summary()
        settings["maze_spawn"] = maze.spawn
        settings["maze_info"] = [
            f"Graine : {maze.seed}",
            f"{maze.n_walls} murs, {len(maze.openings)} ouvertures",
            f"{counts['passage']} passages, {counts['cul_de_sac']} culs-de-sac",
            f"{counts['trop_petit']} trop petites",
        ]

    def update_forest_info():
        forest = scene.forest
        if forest is None:
            return
        counts = forest.summary()
        settings["forest_spawn"] = forest.spawn
        settings["forest_info"] = [
            f"Graine : {forest.seed}",
            f"{counts['arbre']} pins",
        ]

    def update_city_info():
        city = scene.city
        if city is None:
            return
        settings["city_spawn"] = city.spawn
        settings["city_info"] = [
            f"Graine : {city.seed}",
            f"Départ -> cible : {city.geodesic:.0f} m par les rues",
            f"{len(city.assets.boxes)} boîtes de collision",
        ]

    update_env_info()
    update_forest_info()
    update_city_info()

    state = {"captured": False, "last": None, "mouse_yaw_delta": 0.0}

    def set_capture(on):
        state["captured"] = on
        state["last"] = None
        glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_DISABLED if on else glfw.CURSOR_NORMAL)
        panel.set_mouse_enabled(not on)

    def on_mouse_button(win, button, action, mods):
        panel.mouse_button(button, action == glfw.PRESS)
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS and not state["captured"]:
            x, _ = glfw.get_cursor_pos(win)
            if x > PANEL_WIDTH and not panel.wants_mouse():
                set_capture(True)

    def on_key(win, key, scancode, action, mods):
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            if state["captured"]:
                set_capture(False)
            else:
                glfw.set_window_should_close(win, True)
        if key == glfw.KEY_TAB and action == glfw.PRESS:
            views[3][1] = not views[3][1]

    def on_cursor(win, x, y):
        panel.mouse_pos(x, y)
        if not state["captured"]:
            return
        if state["last"] is not None:
            dx, dy = x - state["last"][0], y - state["last"][1]
            yaw_sens = float(settings.get("yaw_sens", 1.0))
            cam_sens = float(settings.get("cam_sens", 1.0))
            state["mouse_yaw_delta"] += dx * 0.1 * yaw_sens
            drone.camera_pitch = float(np.clip(drone.camera_pitch - dy * 0.1 * cam_sens, -60.0, 60.0))
        state["last"] = (x, y)

    glfw.set_mouse_button_callback(window, on_mouse_button)
    glfw.set_key_callback(window, on_key)
    glfw.set_cursor_pos_callback(window, on_cursor)

    def pressed(*keys):
        return any(glfw.get_key(window, k) == glfw.PRESS for k in keys)

    last_t = glfw.get_time()
    sim_t = 0.0
    while not glfw.window_should_close(window):
        t = glfw.get_time()
        dt, last_t = min(t - last_t, 0.1), t
        sim_t += dt
        scene.fx.time = sim_t   # intervalle entre images pour le flou de mouvement
        glfw.poll_events()

        # Détection de l'état de la manette
        if glfw.joystick_present(glfw.JOYSTICK_1):
            name = glfw.get_joystick_name(glfw.JOYSTICK_1)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            settings["gamepad_connected"] = True
            settings["gamepad_name"] = name or "Manette"
        else:
            settings["gamepad_connected"] = False
            settings["gamepad_name"] = ""

        # Paramètres de vol issus des sliders
        base_h = float(settings.get("max_speed", 8.0))
        yaw_sens = float(settings.get("yaw_sens", 1.0))
        cam_sens = float(settings.get("cam_sens", 1.0))

        drone.flight.kv = float(settings["ctrl_kv"])
        drone.flight.ki = float(settings["ctrl_ki"])
        drone.flight.tilt_max = math.radians(float(settings["ctrl_tilt"]))

        # Détermination des vitesses maximales
        boost = pressed(glfw.KEY_LEFT_SHIFT)
        boost_mult = 1.75 if boost else 1.0
        max_h = base_h * boost_mult
        max_v = (base_h * 0.6) * boost_mult
        max_yaw = (80.0 * yaw_sens) * (1.3 if boost else 1.0)

        # Consignes de déplacement
        cmd_fwd, cmd_right, cmd_up = 0.0, 0.0, 0.0
        cmd_yaw_rate = 0.0

        # Clavier (AZERTY compatible via codes physiques GLFW)
        if pressed(glfw.KEY_W, glfw.KEY_UP):
            cmd_fwd += 1.0
        if pressed(glfw.KEY_S, glfw.KEY_DOWN):
            cmd_fwd -= 1.0
        if pressed(glfw.KEY_A, glfw.KEY_LEFT):
            cmd_right -= 1.0
        if pressed(glfw.KEY_D, glfw.KEY_RIGHT):
            cmd_right += 1.0
        if pressed(glfw.KEY_SPACE):
            cmd_up += 1.0
        if pressed(glfw.KEY_LEFT_CONTROL):
            cmd_up -= 1.0

        # Normalisation diagonale clavier
        kh_norm = math.hypot(cmd_fwd, cmd_right)
        if kh_norm > 1.0:
            cmd_fwd /= kh_norm
            cmd_right /= kh_norm

        # Entrées manette si activée
        if settings["gamepad_enabled"] and settings["gamepad_connected"]:
            gp = read_gamepad()
            if gp is not None:
                if gp["boost"]:
                    max_h *= 1.75
                    max_v *= 1.75
                    max_yaw *= 1.3
                if abs(gp["fwd"]) > 0.01 or abs(gp["right"]) > 0.01:
                    cmd_fwd = gp["fwd"]
                    cmd_right = gp["right"]
                if abs(gp["up"]) > 0.01:
                    cmd_up = gp["up"]
                if abs(gp["yaw"]) > 0.01:
                    cmd_yaw_rate += gp["yaw"] * max_yaw
                if abs(gp["cam_pitch"]) > 0.01:
                    drone.camera_pitch = float(np.clip(
                        drone.camera_pitch + gp["cam_pitch"] * 90.0 * dt * cam_sens, -60.0, 60.0))
                if gp["reset_cam"]:
                    drone.camera_pitch = 0.0

        # Application de la souris (quand capturée) sur le lacet
        if state["mouse_yaw_delta"] != 0.0:
            cmd_yaw_rate += state["mouse_yaw_delta"] / dt
            state["mouse_yaw_delta"] = 0.0

        # Téléportation immédiate si demandée via un bouton de l'interface
        if settings.get("teleport") is not None:
            t_pos, t_yaw = settings["teleport"]
            drone.position = np.array(t_pos, dtype="f8")
            drone.velocity = np.zeros(3, dtype="f8")
            drone.yaw = float(t_yaw)
            drone.pitch = 0.0
            drone.roll = 0.0
            drone.camera_pitch = 0.0
            drone.update_cameras()
            settings["teleport"] = None

        # Synchronisation de l'environnement sélectionné
        b_mode = int(settings.get("building_mode", 0))
        scene.building_mode = b_mode
        if settings.get("regen_maze"):
            settings["regen_maze"] = False
            settings["maze_seed"] = random.randrange(100000)
            scene.regenerate_maze(settings["maze_seed"])
            update_env_info()
            last_mode = None  # force le retour au départ ci-dessous
        if settings.get("regen_forest"):
            settings["regen_forest"] = False
            scene.regenerate_forest(random.randrange(100000), settings["forest_density"] / 100.0)
            last_mode = None
        if settings.get("regen_forest_density"):  # même graine, nouvelle densité
            settings["regen_forest_density"] = False
            scene.regenerate_forest(scene.forest_seed, settings["forest_density"] / 100.0)
            update_forest_info()
            last_mode = None
        if settings.get("regen_city"):
            settings["regen_city"] = False
            scene.regenerate_city(random.randrange(100000))
            update_city_info()
            last_mode = None
        if b_mode != last_mode:
            last_mode = b_mode
            if b_mode == ENV_FOREST:
                scene.ensure_forest()
                update_forest_info()
            if b_mode == ENV_CITY:
                scene.ensure_city()
                update_city_info()
            world_cam.position, world_cam.target = (np.array(p, dtype="f4") for p in scene.overview_camera(b_mode))
            t_pos, t_yaw = scene.spawn(b_mode)
            drone.position = np.array(t_pos, dtype="f8")
            drone.velocity = np.zeros(3, dtype="f8")
            drone.yaw, drone.pitch, drone.roll = float(t_yaw), 0.0, 0.0
            drone.update_cameras()

        drone.cams_on_chassis = bool(settings["cams_on_chassis"])

        # Vecteur de consigne de vitesse [m/s]
        v_cmd = np.array([cmd_fwd * max_h, cmd_right * max_h, cmd_up * max_v])

        # Mise à jour dynamique du drone
        drone.update(dt, cmd_velocity=v_cmd, cmd_yaw_rate=cmd_yaw_rate)

        w, h = glfw.get_framebuffer_size(window)
        ww, wh = glfw.get_window_size(window)
        if w > 0 and h > 0:
            # Mise à jour dynamique de l'état du quadrillage du sol
            if len(scene.objects) > 0:
                show_g = bool(settings.get("show_grid", True))
                o0 = scene.objects[0]
                scene.objects[0] = (o0[0], o0[1], o0[2], show_g, o0[4])

            ctx.viewport = (0, 0, w, h)
            ctx.clear(0.12, 0.12, 0.12)
            panel_px = round(PANEL_WIDTH * w / max(ww, 1))
            active = [v for v in views if v[1]]
            target_items = scene.target_items()
            drone_items = drone.render_items() + target_items
            tiles = tile_viewports(panel_px, w - panel_px, h, len(active))
            for (_, _, cam), vp in zip(active, tiles):
                ctx.viewport = vp
                ctx.clear(0.55, 0.7, 0.9, viewport=vp)
                # Le drone n'apparaît pas dans ses propres caméras (elles sont dans sa coque)
                extra = target_items if cam in drone.cameras else drone_items
                scene.render(cam, vp[2] / vp[3], extra=extra, building_mode=b_mode)
            # traits de séparation entre les vues
            ctx.viewport = (0, 0, w, h)
            for vp in tiles[1:]:
                sep = (vp[0] - 1, 0, 2, h) if SPLIT != "stacked" else (panel_px, vp[1] + vp[3] - 1, w - panel_px, 2)
                ctx.clear(0.05, 0.05, 0.05, viewport=sep)

            x, y, z = drone.position
            speed_kmh = float(np.linalg.norm(drone.velocity)) * 3.6
            info = [
                f"Position : {x:6.2f} {y:6.2f} {z:6.2f}",
                f"Vitesse  : {speed_kmh:5.1f} km/h",
                f"Lacet    : {drone.yaw % 360:6.1f} deg",
                f"Tangage  : {drone.pitch:5.1f} deg",
                f"Roulis   : {drone.roll:5.1f} deg",
                f"Cam. inc.: {drone.camera_pitch:5.1f} deg",
                f"Base st. : {STEREO_BASELINE * 100:.0f} cm",
                "Contact  : OUI" if drone.contact else "Contact  : non",
            ]
            if scene.target() is not None:
                d_target = float(np.linalg.norm(scene.target() - drone.position))
                info.append(f"Cible    : {d_target:5.1f} m")
            info += [
                "",
                "Clic vue : capturer souris",
                "Échap    : libérer souris",
                "Tab      : caméra de suivi",
            ]
            panel.draw((ww, wh), (w, h), dt, views, info, settings=settings)
            glfw.swap_buffers(window)

    panel.shutdown()
    glfw.terminate()


if __name__ == "__main__":
    main()
