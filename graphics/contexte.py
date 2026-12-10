"""Contexte OpenGL hors écran pour le rendu sans fenêtre visible (vol autonome)."""

import glfw
import moderngl


def make_hidden_context():
    """Contexte OpenGL 3.3 dans une fenêtre glfw cachée (comme la fenêtre de scripts/pilotage_manuel.py, mais invisible)."""
    if not glfw.init():
        raise SystemExit("Impossible d'initialiser GLFW")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
    glfw.window_hint(glfw.VISIBLE, False)
    window = glfw.create_window(64, 64, "hors_ecran", None, None)
    if not window:
        glfw.terminate()
        raise SystemExit("Impossible de créer la fenêtre cachée")
    glfw.make_context_current(window)
    return moderngl.create_context(), window
