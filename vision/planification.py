"""Planification pour scripts/voler.py : classify (voxels bloqués, coûts) puis A* vers la cible, avec les replis."""

import time

import numpy as np
from scipy.ndimage import label

from vision.planner import classify, classify_fenetre, astar, biais_chemin, inconnu_bloque_et_vertical


class Planificateur:
    """Garde d'un appel à l'autre le chemin précédent (--hysteresis) et la trace du premier repli de cible."""

    def __init__(self, args):
        self.args = args          # options de voler.py
        self.prec = None          # chemin précédent (indices de grille)
        self.repli_trace = False  # --cible-repli : premier repli déjà tracé
        self._cl = None           # classify du dernier appel de plan (remis à None au début de chaque plan)

    def plan(self, vm, C, goal_w):
        """plan_marge, puis (--r-unk-repli) nouvel essai sans --r-unk si aucun chemin, puis (--cible-repli) repli de cible."""
        args = self.args
        self._cl = None           # classify ne dépend pas de --r-unk : calculé une fois par appel de plan, replis compris
        path, info = self.plan_marge(vm, C, goal_w)
        if path is None and args.r_unk_repli and args.r_unk > 0:
            r0 = args.r_unk
            args.r_unk = 0.0
            try:
                path, info2 = self.plan_marge(vm, C, goal_w)
            finally:
                args.r_unk = r0
            info2["t_classify"] += info["t_classify"]
            info2["t_astar"] += info["t_astar"]
            info = info2
        if path is None and args.cible_repli:   # repli de cible : voxel libre atteignable le plus proche
            r0 = args.r_unk
            if args.r_unk_repli:
                args.r_unk = 0.0
            try:
                path, info2 = self.plan_marge(vm, C, goal_w, relax=True)
            finally:
                args.r_unk = r0
            info2["t_classify"] += info["t_classify"]
            info2["t_astar"] += info["t_astar"]
            info = info2
        return path, info


    def plan_marge(self, vm, C, goal_w, relax=False):
        """classify (--classify-classique, défaut : distances sur toute la carte) ou classify_fenetre (distances dans une
        fenêtre de rayon --rayon-fenetre autour de la position estimée C ; 0 = toute la carte), puis A* vers la cible.
        À appeler par plan() : la classification est gardée dans self._cl pour les replis du même appel."""
        args = self.args
        t0 = time.perf_counter()
        seuils = {k: vars(args)[k] for k in ("d_secu", "seuil_free", "seuil_occ") if vars(args)[k] is not None}
        if self._cl is not None:   # repli : même classify que l'essai précédent (blocked est modifié plus bas)
            blocked, cost_extra, j_min, libre, dist = self._cl
            blocked = blocked.copy()
        elif args.classify_classique:
            blocked, cost_extra, j_min, libre, dist = classify(
                vm, args.ymin, args.ymax, args.rayon + args.marge,
                k_unk=args.k_unk, k_prox=args.k_prox, details=True, **seuils)
        else:
            rayon_f = args.rayon_fenetre if args.rayon_fenetre > 0 else 1e6
            blocked, cost_extra, j_min, libre, dist = classify_fenetre(
                vm, np.asarray(C, float), args.ymin, args.ymax, args.rayon + args.marge, rayon=rayon_f,
                k_unk=args.k_unk, k_prox=args.k_prox, details=True, **seuils)
        if self._cl is None:
            self._cl = (blocked.copy(), cost_extra, j_min, libre, dist)
        t1 = time.perf_counter()
        nx, nj, nz = blocked.shape

        def to_grid(p):
            i, j, k = vm.world_to_idx(np.asarray(p, float))
            j -= j_min
            return (int(np.clip(i, 0, nx - 1)), int(np.clip(j, 0, nj - 1)), int(np.clip(k, 0, nz - 1)))

        # inconnu collé à un obstacle (derrière un bord de fenêtre, dans une poche) : bloqué (--r-unk > 0) ;
        # --r-unk-portee > 0 : seulement près du drone (loin, l'inconnu le long des murs reste franchissable).
        # Monter / descendre vers un voxel pas franchement libre (inconnu ou peu vu) : coût en plus par m (--k-unk-v),
        # seulement à moins de --k-unk-v-portee (horizontal) du drone si > 0 (la cible et les zones lointaines restent atteignables).
        Lu = vm.map[:, j_min:j_min + nj, :]
        lo, hi = np.zeros(3, int), np.array(blocked.shape)
        if args.r_unk > 0 and args.r_unk_portee > 0:
            vs = vm.voxel_size
            ci = np.array(vm.world_to_idx(np.asarray(C, float)), float)
            ci[1] -= j_min
            n = int(np.ceil(args.r_unk_portee / vs))
            lo = np.maximum(ci.astype(int) - n, 0)
            hi = np.minimum(ci.astype(int) + n + 1, np.array(blocked.shape))
        s, g = to_grid(C), to_grid(goal_w)
        use_v = args.k_unk_v is not None
        nv = int(np.ceil(args.k_unk_v_portee / vm.voxel_size)) if (use_v and args.k_unk_v_portee > 0) else -1
        cost_vert = inconnu_bloque_et_vertical(np.ascontiguousarray(Lu), float(args.seuil_occ), float(args.seuil_free), dist,
                                               float(args.r_unk), blocked, *(int(v) for v in lo), *(int(v) for v in hi),
                                               float(args.k_unk_v) if use_v else 0.0, use_v, s[0], s[2], nv)
        if not use_v:
            cost_vert = None
        grid_follow = (blocked.copy(), j_min, vm)
        nb = (slice(max(s[0] - 1, 0), s[0] + 2), slice(max(s[1] - 1, 0), s[1] + 2), slice(max(s[2] - 1, 0), s[2] + 2))
        blocked[nb] &= (dist[nb] == 0)
        cand = None
        if args.cible_repli and (relax or blocked[g]):
            # repli de cible : voxels non bloqués, à <= --cible-rayon de la cible, dans la composante connexe (26-voisins)
            # du départ, triés par distance à la cible ; l'A* est tenté vers les 5 premiers
            lab, _ = label(~blocked, structure=np.ones((3, 3, 3), bool))
            cand = []
            if lab[s] > 0:
                n = int(np.ceil(args.cible_rayon / vm.voxel_size))
                lo = [max(g[a] - n, 0) for a in range(3)]
                hi = [min(g[a] + n + 1, blocked.shape[a]) for a in range(3)]
                sub = lab[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == lab[s]
                ii = np.argwhere(sub) + np.array(lo)
                if len(ii):
                    dd = np.linalg.norm((ii - np.array(g)) * vm.voxel_size, axis=1)
                    ii, dd = ii[dd <= args.cible_rayon], dd[dd <= args.cible_rayon]
                    cand = [tuple(int(v) for v in x) for x in ii[np.argsort(dd)][:5]]
        else:
            blocked[g] = False
        # chemin précédent gardé seulement si tous ses indices sont dans la grille (composante par composante)
        prec = self.prec if (self.prec is not None and bool((self.prec.max(axis=0) < np.array(blocked.shape)).all())) else None
        cout = biais_chemin(cost_extra, prec, args.hysteresis)
        if cand is None:
            path = astar(blocked, cout, s, g, vm.voxel_size, w=args.w, cost_vert=cost_vert)
        else:
            path = None
            for g2 in cand:
                path = astar(blocked, cout, s, g2, vm.voxel_size, w=args.w, cost_vert=cost_vert)
                if path is not None:
                    if g2 != tuple(g) and not self.repli_trace:   # trace (une fois par vol) du premier repli de cible
                        self.repli_trace = True
                        print(f"  [cible-repli] voxel cible remplacé, à {vm.voxel_size * np.linalg.norm(np.subtract(g2, g)):.2f} m de la cible", flush=True)
                    g = g2
                    break
        self.prec = None if path is None else np.array(path)
        t2 = time.perf_counter()
        info = dict(t_classify=t1 - t0, t_astar=t2 - t1, n_blocked=int(blocked.sum()), start=s, goal=g,
                    shape=blocked.shape, grid=grid_follow)
        if path is None:
            return None, info
        idx = np.array(path)
        ii = tuple(idx.T)
        info["libre"] = libre[ii]
        info["dist"] = dist[ii]
        idx[:, 1] += j_min
        return vm.idx_to_world(idx), info
