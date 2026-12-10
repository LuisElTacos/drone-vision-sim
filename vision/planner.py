import numpy as np
import heapq as h
import math
from scipy.ndimage import distance_transform_edt, maximum_filter1d
from numba import njit, prange

@njit(cache=True, parallel=True)
def _classify_nb(L, dist, so, sf, r_total, k_unk, k_prox, d_secu, xi0, xi1, zi0, zi1):
    """blocked, cost_extra, libre de classify_fenetre en une passe (mêmes calculs en float32 que numpy)."""
    nx, ny, nz = L.shape
    blocked = np.empty(L.shape, np.bool_)
    cost = np.empty(L.shape, np.float32)
    libre = np.empty(L.shape, np.bool_)
    msf = -sf
    one = np.float32(1.0)
    zero = np.float32(0.0)
    for x in prange(nx):
        inx = xi0 <= x < xi1
        for y in range(ny):
            for z in range(nz):
                v = L[x, y, z]
                d = dist[x, y, z]
                occ = v > so
                blocked[x, y, z] = occ or d < r_total
                c = k_unk if ((not occ) and v >= msf) else zero
                if inx and zi0 <= z < zi1:
                    p = (d_secu - d) / d_secu
                    p = min(max(p, zero), one)
                    c = c + k_prox * (p * p)
                cost[x, y, z] = c
                libre[x, y, z] = v < msf
    return blocked, cost, libre


def classify_fenetre(vmap, pos, y_min, y_max, r_total, rayon=8.0, k_unk=0.35, k_prox=3.0,
                     seuil_occ=0.0, seuil_free=0.0, d_secu=0.8, details=False):
    vs = vmap.voxel_size
    j_min = max(0, int(np.ceil((y_min - vmap.origin[1]) / vs)))
    j_max = min(vmap.shape[1] - 1, int(np.floor((y_max - vmap.origin[1]) / vs)))
    L = vmap.map[:, j_min:j_max + 1, :]
    nx, _, nz = L.shape

    # fenêtre horizontale autour du drone (indices x et z), plus une marge pour ne pas perdre
    # les obstacles juste hors fenêtre dans le calcul des distances
    ix = int(np.clip((pos[0] - vmap.origin[0]) / vs, 0, nx - 1))
    iz = int(np.clip((pos[2] - vmap.origin[2]) / vs, 0, nz - 1))
    h = int(np.ceil(rayon / vs))
    pad = int(np.ceil(max(r_total, d_secu) / vs)) + 1
    xi0, xi1 = max(0, ix - h), min(nx, ix + h + 1)          # fenêtre utile
    zi0, zi1 = max(0, iz - h), min(nz, iz + h + 1)
    x0, x1 = max(0, xi0 - pad), min(nx, xi1 + pad)          # fenêtre de calcul (avec marge)
    z0, z1 = max(0, zi0 - pad), min(nz, zi1 + pad)

    # distances : seulement dans la fenêtre de calcul
    occ_w = L[x0:x1, :, z0:z1] > seuil_occ
    if occ_w.any():
        dist_w = distance_transform_edt(~occ_w) * vs
    else:
        dist_w = np.full(occ_w.shape, np.inf)
    sx = slice(xi0 - x0, xi1 - x0)
    sz = slice(zi0 - z0, zi1 - z0)
    dist = np.full(L.shape, np.inf, np.float32)             # hors fenêtre : distance inconnue = infinie
    dist[xi0:xi1, :, zi0:zi1] = dist_w[sx, :, sz]

    # occupé : L > seuil_occ ; inconnu : ni occupé ni libre (L >= -seuil_free) ; hors fenêtre : obstacles
    # non gonflés et pas de coût de proximité
    f32 = np.float32
    blocked, cost_extra, libre = _classify_nb(np.ascontiguousarray(L), dist, f32(seuil_occ), f32(seuil_free), f32(r_total),
                                              f32(k_unk), f32(k_prox), f32(d_secu), xi0, xi1, zi0, zi1)
    if details:
        return blocked, cost_extra, j_min, libre, dist
    return blocked, cost_extra, j_min


@njit(cache=True, inline="always")
def _env1d(f, n, out, v, zb):
    """Felzenszwalb-Huttenlocher : out[q] = min_p (q - p)^2 + f[p] (f = inf : pas de parabole)."""
    k = -1
    for q in range(n):
        fq = f[q]
        if fq == np.inf:
            continue
        while k >= 0:
            p = v[k]
            s = ((fq + q * q) - (f[p] + p * p)) / (2.0 * (q - p))
            if s <= zb[k]:
                k -= 1
            else:
                break
        k += 1
        v[k] = q
        if k == 0:
            zb[k] = -np.inf
        else:
            p = v[k - 1]
            zb[k] = ((fq + q * q) - (f[p] + p * p)) / (2.0 * (q - p))
    if k < 0:
        for q in range(n):
            out[q] = np.inf
        return
    j = 0
    for q in range(n):
        while j < k and zb[j + 1] < q:
            j += 1
        p = v[j]
        out[q] = (q - p) * (q - p) + f[p]

@njit(cache=True, parallel=True)
def _edt2_nb(occ):
    """Carré de la distance euclidienne (en voxels) au voxel occupé le plus proche (exacte, comme scipy)."""
    nx, ny, nz = occ.shape
    D = np.empty((nx, ny, nz), np.float64)
    # axe x : balayage aller-retour, vectorisé sur z (mémoire contiguë)
    for y in prange(ny):
        last = np.full(nz, -1, np.int64)
        for x in range(nx):
            for z in range(nz):
                if occ[x, y, z]:
                    last[z] = x
                l = last[z]
                D[x, y, z] = np.inf if l < 0 else float((x - l) * (x - l))
        last[:] = -1
        for x in range(nx - 1, -1, -1):
            for z in range(nz):
                if occ[x, y, z]:
                    last[z] = x
                l = last[z]
                if l >= 0:
                    d = float((l - x) * (l - x))
                    if d < D[x, y, z]:
                        D[x, y, z] = d
    # axes z puis y : enveloppe inférieure de paraboles (Felzenszwalb-Huttenlocher)
    for x in prange(nx):
        n = max(ny, nz)
        f = np.empty(n); o = np.empty(n); v = np.empty(n, np.int64); zb = np.empty(n + 1)
        for y in range(ny):
            _env1d(D[x, y, :], nz, o, v, zb)
            D[x, y, :] = o[:nz]
        for z in range(nz):
            for y in range(ny):
                f[y] = D[x, y, z]
            _env1d(f, ny, o, v, zb)
            for y in range(ny):
                D[x, y, z] = o[y]
    return D

@njit(cache=True, parallel=True)
def _classify_full_nb(L, so, sf, r_total, k_unk, k_prox, d_secu, vs):
    """blocked, cost_extra, libre, dist de classify en une passe (mêmes calculs et mêmes types que la version numpy/scipy)."""
    nx, ny, nz = L.shape
    so32 = np.float32(so)
    msf32 = np.float32(-sf)
    occ = np.empty(L.shape, np.bool_)
    n_occ = 0
    for x in prange(nx):
        c = 0
        for y in range(ny):
            for z in range(nz):
                o = L[x, y, z] > so32
                occ[x, y, z] = o
                c += o
        n_occ += c
    if n_occ > 0:
        dist = _edt2_nb(occ)
    else:
        dist = np.full(L.shape, np.inf)
    blocked = np.empty(L.shape, np.bool_)
    cost = np.empty(L.shape, np.float32)
    libre = np.empty(L.shape, np.bool_)
    for x in prange(nx):
        for y in range(ny):
            for z in range(nz):
                d = np.sqrt(dist[x, y, z]) * vs
                dist[x, y, z] = d
                blocked[x, y, z] = d < r_total
                p = (d_secu - d) / d_secu
                p = min(max(p, 0.0), 1.0)
                v = L[x, y, z]
                u = 1.0 if ((not occ[x, y, z]) and v >= msf32) else 0.0
                cost[x, y, z] = np.float32(k_unk * u + k_prox * (p * p))
                libre[x, y, z] = v < msf32
    return blocked, cost, libre, dist


def classify(vmap, y_min, y_max, r_total, k_unk=0.35, k_prox=3.0, seuil_occ=0.0, seuil_free=0.0, d_secu=0.8, details=False):
    """Voxels bloqués et coûts en plus sur la tranche d'altitude [y_min, y_max] de toute la carte.
    occupé : L > seuil_occ ; inconnu : ni occupé ni libre (L >= -seuil_free) ; libre : L < -seuil_free.
    dist (m) : distance euclidienne exacte de chaque voxel au voxel occupé le plus proche (inf sans voxel occupé),
    calculée en numba sur plusieurs threads (_edt2_nb) ; résultats identiques à scipy distance_transform_edt.
    blocked = dist < r_total (obstacle gonflé) ; cost_extra = k_unk * inconnu + k_prox * clip((d_secu - dist) / d_secu, 0, 1)^2."""
    vs = vmap.voxel_size
    j_min = max(0, int(np.ceil((y_min - vmap.origin[1]) / vs)))
    j_max = min(vmap.shape[1] - 1, int(np.floor((y_max - vmap.origin[1]) / vs)))
    L = np.ascontiguousarray(vmap.map[:, j_min:j_max + 1, :])
    blocked, cost_extra, libre, dist = _classify_full_nb(L, float(seuil_occ), float(seuil_free), float(r_total),
                                                        float(k_unk), float(k_prox), float(d_secu), float(vs))
    if details:                                  # pour follow : état franchement libre et distance aux obstacles
        return blocked, cost_extra, j_min, libre, dist
    return blocked, cost_extra, j_min


def neighbours(n, shape):
    nx, ny, nz = shape
    i, j, k = n
    m = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                if (di, dj, dk) == (0, 0, 0):
                    continue
                a, b, c = i + di, j + dj, k + dk
                if 0 <= a < nx and 0 <= b < ny and 0 <= c < nz:
                    m.append((a, b, c))
    return m

def cout_arc(n, m, cost_extra, voxel_size):
    longueur = voxel_size * math.dist(n, m)      
    return longueur * (1 + cost_extra[m])       #facteur près des murs/sols et si pas sur qu'il soit libre

def heuristic(n, voxel_size, goal_idx):
    return voxel_size * math.dist(n, goal_idx)

def astar(blocked, cost_extra, start_idx, goal_idx, voxel_size, w=2.0, version="numba", cost_vert=None):
    """version="numba" : même algorithme (même ordre du tas (f, h, indice), mêmes arrondis), compilé ;
    version="python" : version d'origine.
    cost_vert : None (défaut, inchangé) ou tableau de la forme de blocked : coût ajouté, par mètre, aux arcs qui
    montent ou descendent (dj != 0) vers ce voxel (ex. k_unk_v * inconnu) ; inf = arc vertical interdit."""
    if version == "numba":
        return _astar_numba(blocked, cost_extra, start_idx, goal_idx, voxel_size, w, cost_vert)
    shape = blocked.shape
    open_heap = []
    hs=heuristic(start_idx, voxel_size, goal_idx)
    h.heappush(open_heap, (w *hs , hs, start_idx))
    g = np.full(blocked.shape, np.inf) 
    g[start_idx]=0
    closed = {}
    parent = {}
    while open_heap != []:
        n = h.heappop(open_heap)[2]                     # plus petit f
        if n in closed:              
            continue
        if n == goal_idx : 
            path = [n]
            while n in parent:  
                n = parent[n]
                path.append(n)
            path.reverse()          # start -> ... -> goal
            return path
        closed[n]=0
        for m in neighbours(n, shape) :
            if blocked[m] or m in closed: continue
            c = cout_arc(n, m, cost_extra, voxel_size)
            if cost_vert is not None and m[1] != n[1]:
                c = c + voxel_size * math.dist(n, m) * float(cost_vert[m])
            if g[n] + c < g[m] :
                g[m] = g[n] + c
                parent[m] = n
                hm = heuristic(m, voxel_size, goal_idx)
                h.heappush(open_heap, (g[m] + w*hm, hm, m))
    return None

# ---- A* compilé (numba) : mêmes clés de tas (f, h, i, j, k) que la version Python, donc même ordre de sortie ----
from numba import njit as _njit, prange


_BUF = {}   # tableaux de travail de l'A* compilé, gardés d'un appel à l'autre


@_njit(cache=True, inline="always")
def _lt2(F, H, N, a, b):
    """Clé a < clé b, ordre (f, h, indice linéaire) = ordre (f, h, i, j, k) des tuples Python."""
    if F[a] != F[b]:
        return F[a] < F[b]
    if H[a] != H[b]:
        return H[a] < H[b]
    return N[a] < N[b]


@_njit(cache=True)
def _astar_nb(blocked, cost_extra, s0, s1, s2, g0, g1, g2, vs, w, c32, cost_vert, use_v, g, par, vu, fe, gen):
    """A* 26-voisins ; tableaux plats ; g, par, vu (g valide si
    vu == gen) et fe (fermé si fe == gen) réutilisés d'un appel à l'autre au lieu d'être alloués et remplis."""
    nx, ny, nz = blocked.shape
    B = blocked.ravel(); CE = cost_extra.ravel()
    CV = cost_vert.ravel()
    sy = nz; sx = ny * nz
    # 26 voisins, dans l'ordre (di, dj, dk) de neighbours
    DI = np.empty(26, np.int64); DJ = np.empty(26, np.int64); DK = np.empty(26, np.int64)
    LO = np.empty(26); LO32 = np.empty(26, np.float32); OFF = np.empty(26, np.int64)
    t = 0
    for di in range(-1, 2):
        for dj in range(-1, 2):
            for dk in range(-1, 2):
                if di == 0 and dj == 0 and dk == 0:
                    continue
                DI[t] = di; DJ[t] = dj; DK[t] = dk
                LO[t] = vs * np.sqrt(float(di * di + dj * dj + dk * dk))
                LO32[t] = np.float32(LO[t])
                OFF[t] = di * sx + dj * sy + dk
                t += 1
    cap = 1024
    F = np.empty(cap); H = np.empty(cap); N = np.empty(cap, np.int64)
    hs = vs * np.sqrt(float((s0 - g0) ** 2 + (s1 - g1) ** 2 + (s2 - g2) ** 2))
    ls = s0 * sx + s1 * sy + s2
    lg = g0 * sx + g1 * sy + g2
    F[0] = w * hs; H[0] = hs; N[0] = ls
    size = 1
    g[ls] = 0.0; vu[ls] = gen; par[ls] = -1
    one32 = np.float32(1.0)
    found = False
    while size > 0:
        n = N[0]
        size -= 1
        if size > 0:
            F[0] = F[size]; H[0] = H[size]; N[0] = N[size]
            p = 0
            while True:
                l = 2 * p + 1
                if l >= size:
                    break
                m = p
                if _lt2(F, H, N, l, m):
                    m = l
                r = l + 1
                if r < size and _lt2(F, H, N, r, m):
                    m = r
                if m == p:
                    break
                F[p], F[m] = F[m], F[p]; H[p], H[m] = H[m], H[p]; N[p], N[m] = N[m], N[p]
                p = m
        if fe[n] == gen:
            continue
        if n == lg:
            found = True
            break
        fe[n] = gen
        a = n // sx; b = (n // sy) % ny; c = n % nz
        gn = g[n]
        bord = a == 0 or a == nx - 1 or b == 0 or b == ny - 1 or c == 0 or c == nz - 1
        for t in range(26):
            if bord:
                x = a + DI[t]; y = b + DJ[t]; z = c + DK[t]
                if x < 0 or x >= nx or y < 0 or y >= ny or z < 0 or z >= nz:
                    continue
            m = n + OFF[t]
            if B[m] or fe[m] == gen:
                continue
            if c32:   # float Python * float32 -> float32 (règles numpy 2), comme cout_arc
                cc = float(LO32[t] * (one32 + np.float32(CE[m])))
            else:
                cc = LO[t] * (1.0 + float(CE[m]))
            if use_v and DJ[t] != 0:
                cc = cc + LO[t] * float(CV[m])
            gm = gn + cc
            gv = g[m] if vu[m] == gen else np.inf   # jamais vu : g = inf (un arc de coût inf reste écarté)
            if gm < gv:
                g[m] = gm; vu[m] = gen
                par[m] = n
                x = a + DI[t]; y = b + DJ[t]; z = c + DK[t]
                hm = vs * np.sqrt(float((x - g0) ** 2 + (y - g1) ** 2 + (z - g2) ** 2))
                if size == cap:
                    cap *= 2
                    F2 = np.empty(cap); H2 = np.empty(cap); N2 = np.empty(cap, np.int64)
                    F2[:size] = F[:size]; H2[:size] = H[:size]; N2[:size] = N[:size]
                    F, H, N = F2, H2, N2
                F[size] = gm + w * hm; H[size] = hm; N[size] = m
                q = size
                size += 1
                while q > 0:
                    pq = (q - 1) // 2
                    if _lt2(F, H, N, q, pq):
                        F[q], F[pq] = F[pq], F[q]; H[q], H[pq] = H[pq], H[q]; N[q], N[pq] = N[pq], N[q]
                        q = pq
                    else:
                        break
    if not found:
        return np.empty((0, 3), np.int64)
    k = 1
    v = lg
    while par[v] >= 0:
        v = par[v]
        k += 1
    out = np.empty((k, 3), np.int64)
    v = lg
    for t in range(k - 1, -1, -1):
        out[t, 0] = v // sx; out[t, 1] = (v // sy) % ny; out[t, 2] = v % nz
        if t > 0:
            v = par[v]
    return out


def _astar_numba(blocked, cost_extra, start_idx, goal_idx, voxel_size, w, cost_vert=None):
    c32 = isinstance(voxel_size * 1.0 * (1 + cost_extra.flat[0]), np.float32)
    n = blocked.size
    buf = _BUF.get("a")
    if buf is None or buf[0].size < n or buf[4] >= 2**31 - 2:
        buf = [np.empty(n), np.empty(n, np.int64), np.zeros(n, np.int32), np.zeros(n, np.int32), 0]
        _BUF["a"] = buf
    buf[4] += 1
    s = [int(v) for v in start_idx]; t = [int(v) for v in goal_idx]
    out = _astar_nb(np.ascontiguousarray(blocked), np.ascontiguousarray(cost_extra), s[0], s[1], s[2], t[0], t[1], t[2],
                     float(voxel_size), float(w), c32,
                     np.zeros((1, 1, 1)) if cost_vert is None else np.ascontiguousarray(cost_vert, np.float64),
                     cost_vert is not None, buf[0], buf[1], buf[2], buf[3], np.int32(buf[4]))
    if len(out) == 0:
        return None
    return [tuple(int(v) for v in r) for r in out]


# ---- hystérésis entre deux replanifications ----

def biais_chemin(cost_extra, prec, k_hyst=0.15, rayon=4):
    """+ k_hyst sur les voxels à plus de `rayon` voxels (Tchebychev) du chemin précédent `prec` (indices (N, 3)).
    L'A* ne change de route que si l'autre est nettement moins chère. k_hyst <= 0 ou prec None : inchangé."""
    if prec is None or k_hyst <= 0:
        return cost_extra
    prec = np.asarray(prec)
    lo = np.maximum(prec.min(axis=0) - rayon, 0)
    hi = np.minimum(prec.max(axis=0) + rayon + 1, cost_extra.shape)
    m = np.zeros(tuple(hi - lo), np.uint8)
    m[tuple((prec - lo).T)] = 1
    for ax in range(3):
        m = maximum_filter1d(m, size=2 * rayon + 1, axis=ax)
    if cost_extra.dtype != np.float32:
        out = cost_extra + np.float32(k_hyst)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        out[box] -= np.float32(k_hyst) * m
        return out
    return _biais_nb(np.ascontiguousarray(cost_extra), m, np.float32(k_hyst), lo[0], lo[1], lo[2])


@_njit(cache=True, parallel=True)
def _biais_nb(cost_extra, m, k, l0, l1, l2):
    """cost_extra + k, puis - k * m dans la boîte du chemin précédent (mêmes opérations float32 que numpy)."""
    nx, ny, nz = cost_extra.shape
    mx, my, mz = m.shape
    out = np.empty_like(cost_extra)
    for x in prange(nx):
        for y in range(ny):
            for z in range(nz):
                v = cost_extra[x, y, z] + k
                a, b, c = x - l0, y - l1, z - l2
                if 0 <= a < mx and 0 <= b < my and 0 <= c < mz:
                    v = v - k * np.float32(m[a, b, c])
                out[x, y, z] = v
    return out


@_njit(cache=True, parallel=True)
def inconnu_bloque_et_vertical(L, so, sf, dist, r_unk, blocked, u0, u1, u2, v0, v1, v2, k_unk_v, use_v, s0, s2, nv):
    """Une passe pour planification.plan_marge (mêmes résultats que les expressions numpy) :
    - r_unk > 0 : blocked |= inconnu (seuil_occ >= L >= -seuil_free) à dist < r_unk, dans la boîte [u0:v0, u1:v1, u2:v2] ;
    - use_v : cost_vert = k_unk_v sur l'inconnu, 0 ailleurs, et 0 hors de |x - s0| <= nv, |z - s2| <= nv si nv >= 0."""
    nx, ny, nz = L.shape
    so32 = np.float32(so)
    msf32 = np.float32(-sf)
    cv = np.zeros((nx, ny, nz) if use_v else (1, 1, 1))
    for x in prange(nx):
        for y in range(ny):
            for z in range(nz):
                v = L[x, y, z]
                unk = v <= so32 and v >= msf32
                if unk and r_unk > 0 and dist[x, y, z] < r_unk and u0 <= x < v0 and u1 <= y < v1 and u2 <= z < v2:
                    blocked[x, y, z] = True
                if use_v and unk and (nv < 0 or (abs(x - s0) <= nv and abs(z - s2) <= nv)):
                    cv[x, y, z] = k_unk_v
    return cv
