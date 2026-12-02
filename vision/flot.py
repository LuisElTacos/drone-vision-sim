"""vision/flot.py : front-end VIO par flot optique dense (DIS), sans coins de Harris ni appariement ZNCC.

Chaîne par image (voir FrontEndFlot.process) :
  1. suivi t-1 -> t des points par DIS FAST (OpenCV) : l'image t-1 est d'abord recalée sur t par l'homographie de
     rotation du gyro (K R_cc K^-1), puis flot dense, lu aux points ; contrôles : aller-retour < fb_max px (2e flot
     dense t -> t-1) et résidu photométrique (patch 7x7) < max_res ; puis RANSAC F (FrontEnd.track) ;
  2. renouvellement : pixels à fort gradient (un max par cellule, espacés de min_dist) au lieu des coins de Harris ;
  3. stéréo : disparité lue dans la carte de disparité dense (SGBM, déjà calculée pour la carte de voxels),
     au lieu de la ZNCC le long des lignes.

Mesures (2026-12-02, séquences de vol réalistes, vérité z-buffer) : DIS FAST garde ~72 % des points visibles
(EPE médiane 0,35 px) contre ~45 % (0,81 px) pour le KLT OpenCV ; 9,5 ms par image (2 flots) sur un i7 à vide.
Sans le recalage gyro, DIS ne garde que ~53 %. Le KLT décroche surtout à cause du flou + bruit + JPEG du réalisme.
"""
import time

import cv2
import numpy as np

from vision.vslam import FrontEnd

PRESETS = {"ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
           "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
           "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM}


def _u8(gray):
    g = np.asarray(gray)
    if g.dtype == np.uint8:
        return g
    return np.clip(g.astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def lire_flot(F, p):
    """Flot F (H, W, 2) float32 lu aux positions p (N, 2) par interpolation bilinéaire -> (N, 2)."""
    if len(p) == 0:
        return np.empty((0, 2))
    m = np.ascontiguousarray(p, np.float32).reshape(-1, 1, 2)
    v = cv2.remap(F, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return v.reshape(-1, 2).astype(np.float64)


class SuiviDIS:
    """Même interface que vision.klt.KLTCV (pyramid, track, track_fb) : utilisable comme `klt` de FrontEnd."""

    def __init__(self, preset="fast", fb_max=1.0, max_res=0.15, win=15, patch=7):
        self.fb_max, self.max_res = fb_max, max_res
        self.win = win                                  # bordure utilisée par le renouvellement
        self.dis = cv2.DISOpticalFlow_create(PRESETS[preset])
        h = patch // 2
        oy, ox = np.mgrid[-h:h + 1, -h:h + 1]
        self.ox, self.oy = ox.ravel().astype(np.float32), oy.ravel().astype(np.float32)
        self.t_flot = 0.0                               # temps cumulé des flots DIS (s)

    def pyramid(self, gray):
        return (_u8(gray),)                             # DIS travaille sur l'image uint8 entière

    def _flot(self, I, J):
        t0 = time.perf_counter()
        F = self.dis.calc(I, J, None)
        self.t_flot += time.perf_counter() - t0
        return F

    def _residu(self, I, J, p0, p1):
        If, Jf = I.astype(np.float32) / 255.0, J.astype(np.float32) / 255.0
        X0, Y0 = p0[:, 0:1] + self.ox[None], p0[:, 1:2] + self.oy[None]
        X1, Y1 = p1[:, 0:1] + self.ox[None], p1[:, 1:2] + self.oy[None]
        a = cv2.remap(If, X0.astype(np.float32), Y0.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b = cv2.remap(Jf, X1.astype(np.float32), Y1.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return np.abs(a - b).mean(1)

    def track(self, pyrI, pyrJ, p0, p_init=None):
        return self.track_fb(pyrI, pyrJ, p0, p_init, fb=False)

    def track_fb(self, pyrI, pyrJ, p0, p_init=None, fb_max=None, fb=True):
        """p0 (N, 2) dans I -> (p1, ok). p_init = prédiction gyro de FrontEnd.predict : elle donne l'homographie
        de rotation (exacte, 4 points suffisent) qui recale I sur J avant le flot."""
        fb_max = self.fb_max if fb_max is None else fb_max
        n = len(p0)
        if n == 0:
            return np.empty((0, 2)), np.zeros(0, bool)
        I, J = pyrI[0], pyrJ[0]
        H, W = J.shape
        p0 = np.asarray(p0, np.float64)
        Hm = None
        if p_init is not None and n >= 4:
            Hm, _ = cv2.findHomography(np.float32(p0), np.float32(p_init), 0)
        if Hm is not None:
            Iw = cv2.warpPerspective(I, Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            q0 = cv2.perspectiveTransform(p0.reshape(-1, 1, 2), Hm).reshape(-1, 2)
        else:
            Iw, q0 = I, p0
        p1 = q0 + lire_flot(self._flot(Iw, J), q0)
        ok = np.isfinite(p1).all(1)
        ok &= (p1[:, 0] >= 0) & (p1[:, 0] <= W - 1) & (p1[:, 1] >= 0) & (p1[:, 1] <= H - 1)
        if self.max_res:
            ok &= self._residu(I, J, p0, p1) < self.max_res
        if fb:
            qb = p1 + lire_flot(self._flot(J, Iw), p1)
            pb = qb if Hm is None else cv2.perspectiveTransform(qb.reshape(-1, 1, 2), np.linalg.inv(Hm)).reshape(-1, 2)
            ok &= np.linalg.norm(pb - p0, axis=1) < fb_max
        return p1, ok


def points_gradient(gray, n_max, min_dist, border, exist=None, cell=None):
    """Pixels à fort gradient (|Sobel|) : un candidat par cellule (max local), triés par gradient décroissant,
    acceptés s'ils sont à > min_dist des points existants et des points déjà acceptés. -> (n, 2)."""
    g = np.asarray(gray, np.float32)
    M = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    H, W = M.shape
    c = cell or max(4, min_dist // 2)
    M[:border] = M[-border:] = 0
    M[:, :border] = M[:, -border:] = 0
    Hc, Wc = H // c, W // c
    Bk = M[:Hc * c, :Wc * c].reshape(Hc, c, Wc, c).transpose(0, 2, 1, 3).reshape(Hc, Wc, c * c)
    k = Bk.argmax(2)
    v = Bk.max(2).ravel()
    yy = (np.arange(Hc)[:, None] * c + k // c).ravel()
    xx = (np.arange(Wc)[None] * c + k % c).ravel()
    mask = np.full((H, W), 255, np.uint8)
    if exist is not None:
        for x, y in exist:
            cv2.circle(mask, (int(round(x)), int(round(y))), min_dist, 0, -1)
    seuil = 0.02 * v.max() if v.size else 0
    out = []
    for i in np.argsort(-v):
        if len(out) >= n_max or v[i] <= seuil:
            break
        x, y = int(xx[i]), int(yy[i])
        if mask[y, x]:
            out.append((float(x), float(y)))
            cv2.circle(mask, (x, y), min_dist, 0, -1)
    return np.array(out, float).reshape(-1, 2)


class FrontEndFlot(FrontEnd):
    """FrontEnd de vision/vslam.py avec suivi DIS, points à fort gradient et stéréo lue dans une disparité dense.
    Avant chaque add_frame, l'appelant donne la disparité de l'image gauche courante : front.disp = D (H, W),
    en pixels pleine résolution, NaN = inconnue (stereo_dense.disparite_sgbm). self.tt : temps de la dernière image."""

    def __init__(self, K, preset="fast", fb_max=1.0, **kw):
        kw.setdefault("klt", SuiviDIS(preset=preset, fb_max=fb_max))
        super().__init__(K, **kw)
        self.disp = None
        self.tt = {}

    def process(self, grayL, grayR, R_cc=None, harris=None):
        self.tt = dict(suivi=0.0, dis=0.0, renouvellement=0.0, stereo=0.0)
        t0 = time.perf_counter()
        out = super().process(grayL, grayR, R_cc, harris)
        self.tt["front"] = time.perf_counter() - t0
        return out

    def track(self, pyr, R_cc):
        t0, f0 = time.perf_counter(), self.klt.t_flot
        super().track(pyr, R_cc)                           # suivi + aller-retour + résidu + RANSAC F
        self.tt["suivi"] = time.perf_counter() - t0
        self.tt["dis"] = self.klt.t_flot - f0

    def renew(self, grayL, harris=None):
        t0 = time.perf_counter()
        if len(self.pts) <= self.n_max:
            new = points_gradient(grayL, self.n_max - len(self.pts), self.min_dist, self.klt.win, exist=self.pts)
            if len(new):
                self.pts = np.vstack([self.pts, new])
                self.ids = np.concatenate([self.ids, np.arange(self.next_id, self.next_id + len(new))])
                self.next_id += len(new)
        self.tt["renouvellement"] = time.perf_counter() - t0

    def stereo(self, grayL, grayR):
        """uvR = (u - D[v, u], v) au pixel le plus proche ; NaN si la disparité est inconnue."""
        t0 = time.perf_counter()
        self.norms = None
        uvR = np.full_like(self.pts, np.nan)
        D = self.disp
        if len(self.pts) and D is not None:
            xi = np.clip(np.round(self.pts[:, 0]).astype(int), 0, D.shape[1] - 1)
            yi = np.clip(np.round(self.pts[:, 1]).astype(int), 0, D.shape[0] - 1)
            d = D[yi, xi]
            ok = np.isfinite(d) & (d > 0.5)
            uvR[ok, 0] = self.pts[ok, 0] - d[ok]
            uvR[ok, 1] = self.pts[ok, 1]
        self.tt["stereo"] = time.perf_counter() - t0
        return uvR
