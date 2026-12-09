"""Éléments communs aux environnements : matériaux et shader procédural (bâtiment, murs troués, enceinte de la ville),
géométrie de boîte et programme GLSL partagé."""

from graphics.realisme import inject_shadow

# ---------------------------------------------------------------------------
# Identifiants de matériaux pour le shader procédural
# ---------------------------------------------------------------------------
MAT_CONCRETE = 0.0       # Parpaings de béton industriels avec joints de mortier
MAT_STEEL_DARK = 1.0     # Acier industriel foncé (poutres en I, linteaux, cadres)
MAT_STEEL_YELLOW = 2.0   # Zébrures de sécurité jaunes et noires (portail principal)
MAT_FLOOR = 3.0          # Dalle béton lissée avec joints de dilatation
MAT_ROOF = 4.0           # Toiture industrielle étanche / bac acier
MAT_INTERIOR_WALL = 5.0  # Parpaings peints clairs pour murs intérieurs
# Matériaux de l'environnement « murs troués » (un par mur, voir murs/walls_env.py)
MAT_PLASTER = 6.0        # Enduit clair avec nuances
MAT_WOOD = 7.0           # Bardage en planches de bois
MAT_METAL_SHEET = 8.0    # Tôle ondulée peinte
MAT_STONE = 9.0          # Dalles de grès

# ---------------------------------------------------------------------------
# Shaders GLSL 330
# ---------------------------------------------------------------------------
BUILDING_VERTEX_SHADER = """
#version 330
uniform mat4 u_proj;
uniform mat4 u_view;
uniform mat4 u_model;

in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
in float in_mat;

out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
out float v_mat;

void main() {
    vec4 w = u_model * vec4(in_pos, 1.0);
    v_world = w.xyz;
    v_normal = normalize(mat3(u_model) * in_normal);
    v_uv = in_uv;
    v_mat = in_mat;
    gl_Position = u_proj * u_view * w;
}
"""

BUILDING_FRAGMENT_SHADER = """
#version 330
uniform vec3 u_light_dir;
uniform vec3 u_eye;

in vec3 v_world;
in vec3 v_normal;
in vec2 v_uv;
in float v_mat;

out vec4 f_color;

// Générateur pseudo-aléatoire rapide
float hash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);   // sans sin() : pas de blocs d'artefact aux grandes coordonnées
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Bruit procédural pour la texture du béton
float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
               mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}


// Bruit fractal (4 octaves)
float fbm(vec2 p) {
    float a = 0.5, s = 0.0;
    for (int i = 0; i < 4; i++) {
        s += a * noise(p);
        p = p * 2.03 + vec2(17.3, 9.1);
        a *= 0.5;
    }
    return s;
}

// Distance au bord de cellule de Voronoi (F2 - F1) : réseau de fissures irrégulier
float voronoi_edge(vec2 p) {
    vec2 ip = floor(p);
    vec2 fp = fract(p);
    float d1 = 8.0, d2 = 8.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = vec2(hash(ip + g), hash(ip + g + vec2(31.7, 12.3)));
            float d = length(g + o - fp);
            if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
        }
    }
    return d2 - d1;
}

// Vieillissement procédural d'un mur : teintes, coulures, salissures, fissures, éclats.
// kind : 0 béton, 1 enduit, 2 bois, 3 tôle, 4 grès ; chaque mur a ses propres décalages et intensités.
vec3 weather(vec3 col, vec2 coord, vec3 wpos, vec3 n, float kind) {
    float wid = (abs(n.x) > 0.5) ? floor(wpos.x + 0.5) : floor(wpos.z + 0.5);
    vec2 off = vec2(hash(vec2(wid, 1.7)), hash(vec2(wid, 8.3))) * 20.0;
    float k_crack = 0.3 + 0.7 * hash(vec2(wid, 3.1));   // densité de fissures
    float k_stain = 0.4 + 0.6 * hash(vec2(wid, 5.9));   // coulures / humidité
    float k_dirt  = 0.4 + 0.6 * hash(vec2(wid, 9.4));   // saleté au pied du mur
    vec2 p = coord + off;
    float y = wpos.y;

    // Variation de teinte à grande échelle, avec dérive chromatique
    float tone = fbm(p * 0.22);
    col *= 0.82 + 0.34 * tone;
    col *= vec3(1.0 + 0.10 * (fbm(p * 0.35 + 40.0) - 0.5), 1.0, 1.0 - 0.10 * (fbm(p * 0.35 + 40.0) - 0.5));

    // Zones d'humidité : taches sombres aux bords irréguliers
    float damp = smoothstep(0.58, 0.74, fbm(p * 0.7 + 11.0));
    col = mix(col, col * vec3(0.70, 0.67, 0.65), damp * 0.5 * k_stain);

    // Coulures verticales sous la ligne de toit
    float streak_n = noise(vec2(p.x * 4.0, p.y * 0.25)) * 0.6 + noise(vec2(p.x * 11.0, p.y * 0.6)) * 0.4;
    float streak = smoothstep(0.58, 0.78, streak_n) * smoothstep(0.5, 4.5, y);
    col = mix(col, col * vec3(0.66, 0.62, 0.58), streak * 0.6 * k_stain);

    // Saleté et éclaboussures au pied du mur
    float splash = smoothstep(1.0, 0.0, y + (fbm(p * 3.0) - 0.5) * 0.9);
    col = mix(col, col * vec3(0.55, 0.50, 0.45), splash * k_dirt * 0.8);

    // Fissures : réseau de Voronoi déformé, localisé en quelques zones
    if (kind != 3.0) {
        vec2 q = p * 0.9 + (vec2(fbm(p * 2.3), fbm(p * 2.3 + 7.0)) - 0.5) * 0.45;
        float e = voronoi_edge(q);
        float zone = smoothstep(0.54, 0.70, fbm(p * 0.35 + 90.0)) * k_crack;
        float crack = (1.0 - smoothstep(0.0, 0.035, e)) * zone;
        col = mix(col, col * 0.35, crack);
    }

    // Éclats / trous et taches claires (efflorescence)
    float chip = smoothstep(0.84, 0.88, noise(p * 9.0 + 3.0) * 0.6 + noise(p * 23.0) * 0.4);
    col = mix(col, col * 0.6, chip * 0.6);
    float bloom = smoothstep(0.72, 0.80, fbm(p * 2.2 + 55.0));
    col = mix(col, col * 0.4 + vec3(0.42), bloom * 0.35);

    // Rayures / grain fin haute fréquence
    col *= 0.93 + 0.14 * noise(p * 70.0);
    return clamp(col, 0.0, 1.0);
}

void main() {
    vec3 n = normalize(v_normal);
    vec3 l = normalize(-u_light_dir);
    vec3 v = normalize(u_eye - v_world);
    vec3 h = normalize(l + v);

    float sh = shadow_factor(v_world, n, l);
    float diff = max(dot(n, l), 0.0) * sh;
    float spec = 0.0;
    vec3 base = vec3(0.55);

    // Coordonnées de projection planaire selon la normale dominante
    vec2 coord;
    if (abs(n.x) > 0.5) {
        coord = v_world.zy;
    } else if (abs(n.z) > 0.5) {
        coord = v_world.xy;
    } else {
        coord = v_world.xz;
    }

    if (v_mat < 0.5) {
        // MAT 0: Béton / Parpaings industriels extérieurs
        float bw = 0.50; // largeur d'un parpaing (m)
        float bh = 0.25; // hauteur d'un parpaing (m)
        float row = floor(coord.y / bh);
        float x_off = mod(row, 2.0) * (bw * 0.5);
        vec2 bcoord = vec2(coord.x + x_off, coord.y);
        vec2 bid = floor(bcoord / vec2(bw, bh));
        vec2 f = fract(bcoord / vec2(bw, bh));

        float mortar_w = 0.035;
        float is_mortar = step(f.x, mortar_w) + step(1.0 - mortar_w, f.x)
                        + step(f.y, mortar_w * 1.5) + step(1.0 - mortar_w * 1.5, f.y);
        is_mortar = clamp(is_mortar, 0.0, 1.0);

        float block_rnd = hash(bid) * 0.14 - 0.07;
        float grain = (noise(coord * 50.0) - 0.5) * 0.08;

        vec3 block_col = vec3(0.58 + block_rnd + grain, 0.57 + block_rnd + grain, 0.55 + block_rnd + grain);
        vec3 mortar_col = vec3(0.32, 0.32, 0.34);

        base = mix(block_col, mortar_col, is_mortar);
        spec = pow(max(dot(n, h), 0.0), 16.0) * 0.10;
        base = weather(base, coord, v_world, n, 0.0);
    } else if (v_mat < 1.5) {
        // MAT 1: Acier de structure / Cadres / Poutres
        base = vec3(0.18, 0.20, 0.22);
        // Simulation de rivets réguliers
        vec2 r_grid = fract(coord * 2.5) - 0.5;
        float r_dist = length(r_grid);
        if (r_dist < 0.14 && r_dist > 0.07) {
            base += vec3(0.18); // anneau métallique du rivet
        }
        spec = pow(max(dot(n, h), 0.0), 64.0) * 0.45;
    } else if (v_mat < 2.5) {
        // MAT 2: Zébrures d'avertissement de sécurité (jaune / noir)
        float stripe = fract((coord.x + coord.y) * 4.0);
        base = stripe > 0.5 ? vec3(0.94, 0.74, 0.08) : vec3(0.10, 0.10, 0.11);
        spec = pow(max(dot(n, h), 0.0), 32.0) * 0.30;
    } else if (v_mat < 3.5) {
        // MAT 3: Sol en dalle béton industrielle
        vec2 fg = abs(fract(v_world.xz * 0.5) - 0.5);
        float seam = step(0.488, max(fg.x, fg.y));
        float grain = (noise(v_world.xz * 30.0) - 0.5) * 0.05;
        vec3 slab = vec3(0.50 + grain, 0.51 + grain, 0.52 + grain);
        base = mix(slab, vec3(0.25), seam);
        spec = pow(max(dot(n, h), 0.0), 32.0) * 0.28;
    } else if (v_mat < 4.5) {
        // MAT 4: Toiture industrielle
        float rib = abs(fract(v_world.x * 2.0) - 0.5);
        base = mix(vec3(0.24, 0.25, 0.27), vec3(0.16, 0.17, 0.19), step(0.4, rib));
        spec = pow(max(dot(n, h), 0.0), 24.0) * 0.20;
    } else if (v_mat < 5.5) {
        // MAT 5: Murs intérieurs (parpaings peints clairs pour visibilité intérieure)
        float bw = 0.50;
        float bh = 0.25;
        float row = floor(coord.y / bh);
        float x_off = mod(row, 2.0) * (bw * 0.5);
        vec2 bcoord = vec2(coord.x + x_off, coord.y);
        vec2 bid = floor(bcoord / vec2(bw, bh));
        vec2 f = fract(bcoord / vec2(bw, bh));
        float mortar_w = 0.03;
        float is_mortar = step(f.x, mortar_w) + step(1.0 - mortar_w, f.x)
                        + step(f.y, mortar_w * 1.5) + step(1.0 - mortar_w * 1.5, f.y);
        is_mortar = clamp(is_mortar, 0.0, 1.0);
        float rnd = hash(bid) * 0.08 - 0.04;
        vec3 wall_col = vec3(0.72 + rnd, 0.73 + rnd, 0.70 + rnd);
        base = mix(wall_col, vec3(0.48, 0.48, 0.46), is_mortar);
        spec = pow(max(dot(n, h), 0.0), 16.0) * 0.10;
    } else if (v_mat < 6.5) {
        // MAT 6: Enduit clair avec nuances douces
        float blot = noise(coord * 1.3) * 0.6 + noise(coord * 4.0) * 0.4;
        float grain = (noise(coord * 45.0) - 0.5) * 0.05;
        base = vec3(0.82, 0.77, 0.68) * (0.88 + 0.18 * blot) + vec3(grain);
        spec = pow(max(dot(n, h), 0.0), 12.0) * 0.05;
        base = weather(base, coord, v_world, n, 1.0);
    } else if (v_mat < 7.5) {
        // MAT 7: Planches de bois horizontales (18 cm)
        float ph = 0.18;
        float plank = floor(coord.y / ph);
        float fy = fract(coord.y / ph);
        float shift = hash(vec2(plank, 7.0)) * 3.0;
        float rings = sin((coord.x + shift) * 6.0 + noise(vec2(coord.x * 1.5, coord.y * 25.0)) * 6.0);
        vec3 wood = vec3(0.52, 0.35, 0.20) * (0.80 + 0.30 * hash(vec2(plank, 1.0)));
        wood *= 0.92 + 0.08 * rings;
        float gap = step(fy, 0.05);
        base = mix(wood, vec3(0.16, 0.10, 0.06), gap);
        spec = pow(max(dot(n, h), 0.0), 20.0) * 0.08;
        base = weather(base, coord, v_world, n, 2.0);
    } else if (v_mat < 8.5) {
        // MAT 8: Tôle ondulée peinte, panneaux de 1 m, quelques traces de rouille
        float rib = abs(fract(coord.x * 5.0) - 0.5) * 2.0;
        float shade = 0.80 + 0.20 * rib;
        float seam = step(0.985, fract(coord.y * 1.0));
        float rust = smoothstep(0.62, 0.80, noise(coord * 3.0) * 0.7 + noise(coord * 12.0) * 0.3);
        vec3 paint = vec3(0.30, 0.43, 0.55) * shade;
        base = mix(paint, vec3(0.45, 0.25, 0.12), rust * 0.7);
        base = mix(base, vec3(0.12), seam);
        spec = pow(max(dot(n, h), 0.0), 40.0) * 0.30;
        base = weather(base, coord, v_world, n, 3.0);
    } else {
        // MAT 9: Dalles de grès 60 x 40 cm en quinconce
        float tw = 0.60;
        float th = 0.40;
        float row = floor(coord.y / th);
        vec2 tcoord = vec2(coord.x + mod(row, 2.0) * tw * 0.5, coord.y);
        vec2 tid = floor(tcoord / vec2(tw, th));
        vec2 f = fract(tcoord / vec2(tw, th));
        float joint = clamp(step(f.x, 0.02) + step(f.y, 0.03), 0.0, 1.0);
        float r = hash(tid);
        float grain = (noise(coord * 25.0) - 0.5) * 0.10 + (noise(coord * 6.0) - 0.5) * 0.08;
        vec3 stone = vec3(0.72 + 0.10 * r, 0.62 + 0.08 * r, 0.45 + 0.06 * r) + vec3(grain);  // grès
        base = mix(stone, vec3(0.28, 0.27, 0.25), joint);
        spec = pow(max(dot(n, h), 0.0), 16.0) * 0.08;
        base = weather(base, coord, v_world, n, 4.0);
    }

    // Éclairage hémisphérique ciel/sol + illumination intérieure de rebond
    vec3 sky_amb = vec3(0.38, 0.40, 0.44) * max(n.y * 0.5 + 0.5, 0.0);
    vec3 gnd_amb = vec3(0.24, 0.22, 0.20) * max(-n.y * 0.5 + 0.5, 0.0);
    vec3 ambient = sky_amb + gnd_amb + vec3(0.32); // base claire pour l'intérieur

    vec3 color = base * (ambient + vec3(diff * 0.75)) + vec3(spec * sh);

    // Atténuation atmosphérique avec la distance (fondue vers le ciel bleu-gris)
    float d = length(u_eye - v_world);
    color = mix(color, vec3(0.55, 0.7, 0.9), clamp((d - 45.0) / 100.0, 0.0, 1.0));

    // Préservation active de v_uv pour le layout des sommets
    color += vec3(v_uv.x * 1e-7, v_uv.y * 1e-7, 0.0);

    f_color = vec4(color, 1.0);
}
"""
BUILDING_FRAGMENT_SHADER = inject_shadow(BUILDING_FRAGMENT_SHADER)

# Textures tirées pour les murs successifs (deux murs voisins n'ont jamais la même) ; reprises par l'enceinte de la ville
WALL_MATERIALS = (MAT_PLASTER, MAT_WOOD, MAT_METAL_SHEET, MAT_STONE, MAT_CONCRETE)


def add_box_geometry(verts, idx, center, half, mat_id=MAT_CONCRETE):
    """Ajoute une boîte alignée sur les axes à la liste de sommets et d'indices."""
    cx, cy, cz = center
    hx, hy, hz = half
    axes = [(1, 2), (2, 0), (0, 1)]  # paires d'axes u, v pour chaque normale d'axe

    for axis in range(3):
        u_ax, v_ax = axes[axis]
        for sign in (-1.0, 1.0):
            n = [0.0, 0.0, 0.0]
            n[axis] = sign
            base_idx = len(verts) // 9  # 9 floats par sommet : pos(3), normal(3), uv(2), mat(1)

            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = [0.0, 0.0, 0.0]
                p[axis] = sign
                p[u_ax] = a
                p[v_ax] = b

                wx = cx + p[0] * hx
                wy = cy + p[1] * hy
                wz = cz + p[2] * hz

                # UV dérivés des dimensions du panneau
                u = (a + 1.0) * 0.5
                v = (b + 1.0) * 0.5

                verts.extend((wx, wy, wz, *n, u, v, mat_id))

            idx.extend((base_idx, base_idx + 1, base_idx + 2,
                        base_idx, base_idx + 2, base_idx + 3))


_PROGRAMS = {}


def _building_program(ctx):
    """Programme GLSL compilé une seule fois par contexte (partagé par bâtiment et murs)."""
    if ctx not in _PROGRAMS:
        _PROGRAMS[ctx] = ctx.program(vertex_shader=BUILDING_VERTEX_SHADER,
                                     fragment_shader=BUILDING_FRAGMENT_SHADER)
    return _PROGRAMS[ctx]
