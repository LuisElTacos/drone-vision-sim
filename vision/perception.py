"""Perception par image pour scripts/voler.py : stéréo, VIO et points de la carte.

perceive_flot : front-end par flot DIS (défaut, --front flot) ; perceive_vio : ancien front-end coins + KLT + ZNCC.
"""

import time

import numpy as np

from vision.corners import harris_function, detect_corners
from vision.klt import KLTCV
from vision.matching import match_along_rows, to_gray
from vision.stereo_dense import disparite_sgbm, filtre_bords, points_denses
from vision.triangulation import triangulate


def perceive_vio(frame, args, t, vio, use_true, vm=None):
    """Coins -> VIO -> appariement -> triangulation avec la pose VIO. Remplit t[1:5].
    --stereo sgbm / sgbm_demi : ajoute les points de la stéréo dense (jusqu'à --portee-dense, un par voxel) aux
    points des coins pour la carte (t[8]) ; ptsL / Z restent ceux des coins (affichage)."""
    imgL, imgR = frame.images[0], frame.images[1]
    K = frame.K
    B = float(np.linalg.norm(frame.Cs[1] - frame.Cs[0]))
    t0 = time.perf_counter()
    gL, gR = to_gray(imgL), to_gray(imgR)
    RhL = harris_function(gL, version=args.harris)          # réponse de Harris calculée une seule fois, réutilisée par le front-end VIO
    cL = detect_corners(RhL, rel_thresh=args.seuil, max_n=args.max_coins, grid_cells=tuple(args.grille))
    t1 = time.perf_counter()
    vio.add_frame(frame.t, gL, gR, corners=cL, harris=RhL)
    R, C = (frame.Rs[0], frame.Cs[0]) if use_true else vio.cam_pose()
    t2 = time.perf_counter()
    ptsL, ptsR, _ = match_along_rows(imgL, imgR, cL, min_zncc=args.zncc, ratio=args.ratio, grayL=gL, grayR=gR,
                                     norms=vio.front.norms if args.normes == "partage" else None)
    t3 = time.perf_counter()
    P_w, ok = triangulate(ptsL[:, 0], ptsL[:, 1], ptsR[:, 0], ptsR[:, 1], K, B, R, C)
    t4 = time.perf_counter()
    t[1], t[2], t[3], t[4] = t1 - t0, t2 - t1, t3 - t2, t4 - t3
    ptsL = ptsL[ok]
    disp = ptsL[:, 0] - ptsR[ok][:, 0]
    Z = K[0, 0] * B / np.maximum(disp, 1e-6)
    P_w = P_w[ok]
    if args.stereo != "coins" and vm is not None:
        t0 = time.perf_counter()
        D = filtre_bords(disparite_sgbm(imgL, imgR, demi=args.stereo == "sgbm_demi", ndisp=args.sgbm_ndisp, pad_gauche=args.sgbm_pad),
                         args.sgbm_bord, args.sgbm_saut)
        Pd = points_denses(D, K, B, R, C, min(args.portee_dense, args.portee), vm.origin, vm.voxel_size,
                           min_pts=args.min_pts_dense)
        P_w = np.vstack([P_w, Pd]) if len(Pd) else P_w
        t[8] = time.perf_counter() - t0
    return P_w, C, ptsL, Z, len(cL)


def perceive_flot(frame, args, t, vio, use_true, vm=None):
    """--front flot : gris -> SGBM -> VIO (DIS + gradient + disparité SGBM) -> points SGBM pour la carte.
    t[1] = conversion en gris, t[2] = VIO, t[3] = t[4] = 0 (plus d'appariement ni de triangulation de coins),
    t[8] = SGBM + points denses. ptsL / Z = points VIO avec disparité (affichage)."""
    imgL, imgR = frame.images[0], frame.images[1]
    K = frame.K
    B = float(np.linalg.norm(frame.Cs[1] - frame.Cs[0]))
    t0 = time.perf_counter()
    gL, gR = to_gray(imgL), to_gray(imgR)
    t1 = time.perf_counter()
    D = filtre_bords(disparite_sgbm(imgL, imgR, demi=args.stereo != "sgbm", ndisp=args.sgbm_ndisp, pad_gauche=args.sgbm_pad),
                     args.sgbm_bord, args.sgbm_saut)
    t2 = time.perf_counter()
    vio.front.disp = D
    vio.add_frame(frame.t, gL, gR)
    R, C = (frame.Rs[0], frame.Cs[0]) if use_true else vio.cam_pose()
    t3 = time.perf_counter()
    P_w = np.empty((0, 3))
    if vm is not None:
        P_w = points_denses(D, K, B, R, C, min(args.portee_dense, args.portee), vm.origin, vm.voxel_size,
                            min_pts=args.min_pts_dense)
    t4 = time.perf_counter()
    t[1], t[2], t[3], t[4], t[8] = t1 - t0, t3 - t2, 0.0, 0.0, (t2 - t1) + (t4 - t3)
    pts = vio.front.pts
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, D.shape[1] - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, D.shape[0] - 1)
    d = D[yi, xi] if len(pts) else np.empty(0)
    ok = np.isfinite(d) & (d > 0.5)
    return P_w.reshape(-1, 3), C, pts[ok], K[0, 0] * B / d[ok], len(pts)


def make_klt(args):
    return KLTCV(max_res=args.klt_res)
