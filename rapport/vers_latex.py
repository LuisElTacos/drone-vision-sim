"""Convertit le rapport (cellules markdown de pres.py, identiques à Pres.ipynb) en LaTeX, sans changer le texte.

    python rapport/vers_latex.py rapport/pres.py rapport/rapport.tex     (pandoc requis)
    cd rapport ; pdflatex rapport.tex ; pdflatex rapport.tex

Attention : rapport.tex a depuis été retouché à la main (tableaux flottants, largeurs des figures, [H]) ;
le régénérer avec ce script perd ces retouches. Reporter plutôt les changements de texte à la main dans les deux.
"""
import re, subprocess, sys
src = open(sys.argv[1], encoding="utf8").read()
cells = re.findall(r'^# %% \[markdown\]\nr"""\n(.*?)\n"""', src, re.S | re.M)
md = "\n\n".join(cells)

# titre
m = re.search(r'<div class="titre" markdown="1">\s*# (.*?)\n\s*\n\s*\n?(.*?)\n\s*</div>', md, re.S)
titre, auteurs = m.group(1).strip(), m.group(2).strip()
md = md[:m.start()] + md[m.end():]

# références -> bibliographie
i = md.index("## Références")
refs_md, md = md[i:], md[:i]
items = re.findall(r'<p id="ref-(\d+)">\[\d+\] (.*?)</p>', refs_md)
def tex_inline(s):
    s = s.replace("<em>", "*").replace("</em>", "*")
    out = subprocess.run(["pandoc", "-f", "markdown", "-t", "latex"], input=s, capture_output=True, text=True).stdout.strip()
    return out
biblio = "\\begin{thebibliography}{9}\n" + "\n".join(f"\\bibitem{{ref{n}}} {tex_inline(t)}" for n, t in items) + "\n\\end{thebibliography}\n"

# citations
md = re.sub(r'\[\[(\d+)\]\]\(#ref-\d+\)', r'`\\cite{ref\1}`{=latex}', md)

# figures
def fig(m):
    path, style, cap = m.group(1), m.group(2), m.group(3)
    cap = re.sub(r'^Figure \d+\.\s*', '', cap)
    w = re.search(r'width:(\d+)%', style or "")
    width = f"{int(w.group(1)) / 100:g}\\linewidth" if w else "\\linewidth"
    return f'\n![{cap}]({path}){{width={width}}}\n'
md = re.sub(r'<figure><img src="([^"]+)"(?: style="([^"]*)")?><figcaption>(.*?)</figcaption></figure>', fig, md)

# tableaux
def tab(m):
    body, cap = m.group(1).strip(), m.group(2)
    cap = re.sub(r'^Tableau \d+\.\s*', '', cap)
    return f'\n{body}\n\n: {cap}\n'
md = re.sub(r'<div class="tab" markdown="1">\s*(.*?)\s*<p class="legende">(.*?)</p>\s*</div>', tab, md, flags=re.S)

# commentaires HTML -> commentaires LaTeX
def com(m):
    return "\n```{=latex}\n" + "\n".join("% " + l for l in m.group(1).strip().split("\n")) + "\n```\n"
md = re.sub(r'<!--(.*?)-->', com, md, flags=re.S)
assert "<" not in re.sub(r'\$[^$]*\$', '', md).replace("&lt;", ""), [l for l in md.split("\n") if "<" in l][:5]

# titres non numérotés (la numérotation I., II.1 est dans le texte)
md = re.sub(r'^(#{2,4} .*)$', r'\1 {-}', md, flags=re.M)

corps = subprocess.run(["pandoc", "-f", "markdown+tex_math_dollars+pipe_tables+implicit_figures", "-t", "latex",
                        "--shift-heading-level-by=-1", "--wrap=preserve"], input=md, capture_output=True, text=True, check=True).stdout

preambule = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[french]{babel}
\usepackage{lmodern}
\usepackage[a4paper,margin=2cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{longtable,booktabs,array,calc}
\usepackage{caption}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\usepackage{float}
\captionsetup{font=small,labelsep=period}
% pages de figures seules : figures en haut de page, espacement normal (sinon LaTeX les centre et les écarte)
\makeatletter\setlength{\@fptop}{0pt}\setlength{\@fpsep}{14pt plus 4pt}\setlength{\@fpbot}{0pt plus 1fil}\makeatother
% figures en haut des pages de texte plutôt que sur des pages de figures seules : le texte enchaîne dessous
\renewcommand{\topfraction}{0.92}\renewcommand{\textfraction}{0.05}\renewcommand{\floatpagefraction}{0.9}\setcounter{topnumber}{3}\setcounter{totalnumber}{4}
\addto\captionsfrench{\renewcommand{\tablename}{Tableau}\renewcommand{\figurename}{Figure}}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\makeatletter
\def\maxwidth{\ifdim\Gin@nat@width>\linewidth\linewidth\else\Gin@nat@width\fi}
\def\maxheight{\ifdim\Gin@nat@height>\textheight\textheight\else\Gin@nat@height\fi}
\makeatother
\setkeys{Gin}{width=\maxwidth,height=\maxheight,keepaspectratio}
\newcommand{\pandocbounded}[1]{#1}
% Généré à partir de rapport/pres.py (même texte que Pres.ipynb). Compiler : pdflatex rapport.tex (deux fois).
"""
doc = (preambule + f"\\title{{{tex_inline(titre)}}}\n\\author{{{tex_inline(auteurs)}}}\n\\date{{}}\n"
       + "\\begin{document}\n\\maketitle\n\n" + corps + "\n" + biblio.replace("\\begin{thebibliography}", "\\renewcommand{\\refname}{Références}\n\\begin{thebibliography}") + "\\end{document}\n")
open(sys.argv[2], "w", encoding="utf8").write(doc)
print("ok", len(doc))
