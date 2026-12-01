"""Convert main.tex (IEEEtran draft) into main_cvpr.tex using the instructor's CVPR 2017 author kit.

Only the preamble, author block, keywords and bibliography style change; the body text is copied unchanged.
    python to_cvpr.py
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "main.tex").read_text(encoding="utf-8")

body = src[src.index("\\begin{document}") + len("\\begin{document}"):src.index("\\end{document}")]

# Title / author block (IEEEtran -> CVPR article style)
title_end = body.index("\\maketitle")
title = re.search(r"\\title\{.*?\}\n\n", body, re.S).group(0)
author = ("\\author{Muhammad Husnain Rasool\\\\\nNazarbayev University\\\\\nID 202495987\\\\\n"
          "{\\tt\\small husnain.rasool@nu.edu.kz}\n"
          "\\and\nGalymzhan Zharas\\\\\nNazarbayev University\\\\\nID 201820562\\\\\n"
          "{\\tt\\small galymzhan.zharas@nu.edu.kz}\n"
          "\\and\nMahdi Habibi\\\\\nNazarbayev University\\\\\nID 202463034\\\\\n"
          "{\\tt\\small Mahdi.habibi@nu.edu.kz}\n"
          "\\and\n\\multicolumn{1}{c}{\\small CSCI 785 Advanced Computer Vision, Team 10}\n}\n\n")
body = title + author + body[title_end:]

# Keywords are not part of the CVPR format
body = re.sub(r"\\begin\{IEEEkeywords\}.*?\\end\{IEEEkeywords\}\n", "", body, flags=re.S)

# Bibliography: the kit's ieee.bst, small font as in egpaper_final.tex
body = body.replace("\\bibliographystyle{IEEEtran}\n\\bibliography{refs}",
                    "{\\small\n\\bibliographystyle{ieee}\n\\bibliography{refs}\n}")

# IEEEtran-only acknowledgment heading is fine in article; \section* works unchanged.
preamble = r"""% =====================================================================================================
% Final course report in the instructor's template (CVPR 2017 author kit: cvpr.sty, ieee.bst).
% GENERATED from main.tex by to_cvpr.py: edit main.tex, then run  python to_cvpr.py  and rebuild.
% Build:  pdflatex main_cvpr && bibtex main_cvpr && pdflatex main_cvpr && pdflatex main_cvpr
% =====================================================================================================
\documentclass[10pt,twocolumn,letterpaper]{article}

\usepackage{cvpr}
\usepackage{times}
\usepackage{epsfig}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{booktabs}
\usepackage{array}
\usepackage{xcolor}
\usepackage{xurl}
\usepackage[breaklinks=true,bookmarks=false]{hyperref}

\cvprfinalcopy

\def\cvprPaperID{****}
\def\httilde{\mbox{\tt\raisebox{-.5ex}{\symbol{126}}}}
\graphicspath{{../figures/}}
\newcommand{\todo}[1]{\textcolor{red}{\textbf{[TODO: #1]}}}

\begin{document}
"""
(HERE / "main_cvpr.tex").write_text(preamble + body + "\\end{document}\n", encoding="utf-8")
print("wrote main_cvpr.tex")
