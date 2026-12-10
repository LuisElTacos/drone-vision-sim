"""Graphiques du rapport à partir des campagnes de vols (sorties de eval_planif/agrege.py).

Entrées : un ou plusieurs resultats.csv (séparateur ';', colonnes env;seed;cause;statut;t;dist;parcouru;contacts;ate;...)
où env vaut "VERSION_env" (ex. G_murs) ; et, en option, les dossiers de vols (VERSION_env_sS/ avec vslam.csv et temps.csv).

    python rapport/graphiques_campagne.py --resultats campagne9/resultats.csv --runs campagne9/runs9 --sortie rapport/figures
    python rapport/graphiques_campagne.py --resultats c4.csv c7.csv --ordre base A C F G     # plusieurs fichiers : concaténés

Figures écrites (celles dont les données existent) :
  reussite_versions.png  taux de réussite par version et environnement, intervalle de Wilson à 95 %
  causes_echec.png       causes d'échec par version (barres empilées, en nombre de vols)
  erreur_vio.png         RMSE et erreur finale de la VIO / distance parcourue, par environnement (boîtes)
  temps_calcul.png       temps médian par étape de la chaîne (ms par image, hors rendu) ; étiquette : médiane, et point :
                         90e centile, du temps total par image, toutes les images des vols de l'environnement réunies
  resume.md              tableau des mêmes chiffres
Rien n'est lancé : le script lit seulement des fichiers.
"""
import argparse
import csv
import math
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ENVS = ("murs", "foret", "ville")
BUDGET_IMG_S = 8.0   # images traitées par seconde visées (budget de temps réel)
NOM_ENV = {"murs": "Murs troués", "foret": "Forêt", "ville": "Ville"}
COUL_ENV = {"murs": "#c2410c", "foret": "#15803d", "ville": "#1d4ed8"}
CAUSES = ("immobile", "durée max", "sans chemin", "contacts", "fausse arrivée (VIO)")
COUL_CAUSE = ("#9ca3af", "#f59e0b", "#7c3aed", "#b91c1c", "#0ea5e9")
ETAPES = (("dense_ms", "SGBM + points"), ("VIO_ms", "VIO"), ("voxels_ms", "voxels"), ("classify_ms", "classification"),
          ("A*_ms", "A*"), ("coins_ms", "gris"))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def lire(fichiers):
    vols = []
    for f in fichiers:
        with open(f, encoding="utf8") as fh:
            for r in csv.DictReader(fh, delimiter=";"):
                v, _, e = r["env"].rpartition("_")
                r["version"], r["env"] = v or "?", e
                vols.append(r)
    return vols


def cause_courte(c):
    for k in CAUSES:
        if c.startswith(k):
            return k
    return "contacts" if "contact" in c else c


def fig_reussite(vols, ordre, sortie):
    envs = [e for e in ENVS if any(v["env"] == e for v in vols)]
    fig, ax = plt.subplots(figsize=(1.6 + 1.1 * len(ordre), 3.6))
    larg = 0.8 / len(envs)
    lignes = []
    for j, e in enumerate(envs):
        for i, ver in enumerate(ordre):
            vv = [v for v in vols if v["version"] == ver and v["env"] == e]
            if not vv:
                continue
            k = sum(v["cause"] == "succès" for v in vv)
            p, lo, hi = wilson(k, len(vv))
            x = i + (j - (len(envs) - 1) / 2) * larg
            ax.bar(x, 100 * p, larg * 0.92, color=COUL_ENV[e], label=NOM_ENV[e] if i == 0 else None)
            ax.errorbar(x, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color="#111", lw=1, capsize=2)
            ax.text(x, 2, f"{k}/{len(vv)}", ha="center", va="bottom", fontsize=7.5, color="white", rotation=90)
            lignes.append((ver, e, k, len(vv), lo, hi))
    ax.set_xticks(range(len(ordre)), ordre)
    ax.set_ylabel("vols réussis (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, ncol=len(envs), loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=9)
    ax.set_title("Taux de réussite", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "reussite_versions.png"), dpi=200)
    plt.close(fig)
    return lignes


def fig_causes(vols, ordre, sortie, env="murs"):
    vv = [v for v in vols if v["env"] == env]
    if not vv:
        return
    fig, ax = plt.subplots(figsize=(1.6 + 0.9 * len(ordre), 3.2))
    bas = np.zeros(len(ordre))
    for c, coul in zip(CAUSES, COUL_CAUSE):
        n = np.array([sum(v["version"] == ver and v["cause"] != "succès" and cause_courte(v["cause"]) == c for v in vv)
                      for ver in ordre], float)
        if n.sum():
            ax.bar(range(len(ordre)), n, 0.6, bottom=bas, color=coul, label=c)
            bas += n
    ax.set_xticks(range(len(ordre)), ordre)
    ax.set_ylabel("vols en échec")
    ax.set_title(f"Causes d'échec, {NOM_ENV[env].lower()}", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "causes_echec.png"), dpi=200)
    plt.close(fig)


def stats_vio(runs, version):
    out = defaultdict(list)
    if not runs or not os.path.isdir(runs):
        return out
    for d in sorted(os.listdir(runs)):
        ver, _, reste = d.partition("_")
        env = reste.split("_s")[0]
        f = os.path.join(runs, d, "vslam.csv")
        if ver != version or env not in ENVS or not os.path.exists(f):
            continue
        with open(f, encoding="utf8") as fh:
            r = list(csv.DictReader(fh, delimiter=";"))
        if len(r) < 3:
            continue
        P = np.array([[float(x[k]) for k in ("x", "y", "z")] for x in r])
        e = np.array([float(x["err_pos_m"]) for x in r])
        L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        T, tot = {}, []
        ft = os.path.join(runs, d, "temps.csv")
        if os.path.exists(ft):
            with open(ft, encoding="utf8") as fh:
                t = list(csv.DictReader(fh, delimiter=";"))[1:]
            T = {k: float(np.median([float(x[k]) for x in t])) for k, _ in ETAPES + (("total_ms", ""),) if t and k in t[0]}
            tot = [float(x["total_ms"]) for x in t] if t and "total_ms" in t[0] else []
        out[env].append(dict(nom=d, rmse=100 * math.sqrt((e ** 2).mean()), derive=100 * e[-1] / max(L, 1e-6), L=L, T=T,
                             tot=tot))
    return out


def fig_vio(st, sortie, exclure_rmse=()):
    envs = [e for e in ENVS if st.get(e)]
    if not envs:
        return
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, k, tit in ((axs[0], "rmse", "RMSE de position (cm)"), (axs[1], "derive", "erreur finale / distance parcourue (%)")):
        data = [[x[k] for x in st[e] if not (k == "rmse" and x["nom"] in exclure_rmse)] for e in envs]
        b = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=True)
        for p, e in zip(b["boxes"], envs):
            p.set_facecolor(COUL_ENV[e]); p.set_alpha(0.35)
        ax.set_xticks(range(1, len(envs) + 1), [f"{NOM_ENV[e]}\n({len(dd)} vols)" for e, dd in zip(envs, data)])
        n_ex = sum(x["nom"] in exclure_rmse for e in envs for x in st[e]) if k == "rmse" else 0
        ax.set_title(tit + (f"\n({n_ex} vols aberrants retirés)" if n_ex else ""), fontsize=10)
    axs[1].set_yscale("log")
    axs[1].yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
    axs[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "erreur_vio.png"), dpi=200)
    plt.close(fig)


def fig_temps(st, sortie):
    envs = [e for e in ENVS if st.get(e) and st[e][0]["T"]]
    if not envs:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for i, e in enumerate(envs):
        g = 0.0
        for (k, nom), c in zip(ETAPES, ("#1d4ed8", "#db2777", "#15803d", "#f59e0b", "#c2410c", "#9ca3af")):
            v = float(np.median([x["T"].get(k, 0.0) for x in st[e]]))
            ax.barh(i, v, left=g, color=c, label=nom if i == 0 else None)
            g += v
        tot = [v for x in st[e] for v in x["tot"]]       # temps total de chaque image (hors rendu), tous vols réunis
        med = float(np.median(tot)) if tot else g         # étiquette : médiane du temps total (pas la somme des médianes)
        ax.text(g + 1, i, f"{med:.0f} ms", va="center", fontsize=8)
        if tot:
            p90 = float(np.percentile(tot, 90))
            ax.plot(p90, i, "o", color="#111", ms=4, zorder=3)   # expliqué dans la légende de la figure
            ax.text(p90, i + 0.3, f"{p90:.0f}", ha="center", fontsize=8)
    ax.axvline(1000 / BUDGET_IMG_S, color="#111", ls="--", lw=1)
    ax.text(1000 / BUDGET_IMG_S, len(envs) - 0.45, f" budget {BUDGET_IMG_S:g} img/s", fontsize=8)
    ax.set_yticks(range(len(envs)), [NOM_ENV[e] for e in envs])
    ax.set_xlabel("temps par image (ms, hors rendu)")
    ax.legend(frameon=False, fontsize=7.5, ncol=6, loc="upper center", bbox_to_anchor=(0.45, -0.28))
    fig.tight_layout()
    fig.savefig(os.path.join(sortie, "temps_calcul.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultats", nargs="+", required=True)
    ap.add_argument("--runs", default=None, help="dossier des vols (VERSION_env_sS/) pour la VIO et les temps")
    ap.add_argument("--ordre", nargs="+", default=None, help="versions dans l'ordre d'affichage (défaut : ordre de lecture)")
    ap.add_argument("--version-vio", default="G", help="version dont on trace l'erreur VIO et les temps")
    ap.add_argument("--sortie", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
    ap.add_argument("--exclure-rmse", nargs="*", default=[], help="dossiers de vols retirés du graphique de RMSE VIO (aberrants)")
    a = ap.parse_args()
    os.makedirs(a.sortie, exist_ok=True)
    vols = lire(a.resultats)
    ordre = a.ordre or list(dict.fromkeys(v["version"] for v in vols))
    lignes = fig_reussite(vols, ordre, a.sortie)
    fig_causes(vols, ordre, a.sortie)
    st = stats_vio(a.runs, a.version_vio)
    fig_vio(st, a.sortie, set(a.exclure_rmse))
    fig_temps(st, a.sortie)
    with open(os.path.join(a.sortie, "resume.md"), "w", encoding="utf8") as f:
        f.write("| version | env | réussis | IC 95 % |\n|---|---|---|---|\n")
        for ver, e, k, n, lo, hi in lignes:
            f.write(f"| {ver} | {e} | {k}/{n} | {100 * lo:.0f}-{100 * hi:.0f} % |\n")
        for e, xs in st.items():
            f.write(f"\n{a.version_vio} {e} : {len(xs)} vols, RMSE médiane {np.median([x['rmse'] for x in xs]):.0f} cm, "
                    f"dérive médiane {np.median([x['derive'] for x in xs]):.2f} %, max {max(x['derive'] for x in xs):.1f} %\n")
    print("->", a.sortie)


if __name__ == "__main__":
    main()
