import subprocess
def tab(cols,rows,cap=None,size=r"\footnotesize"):
    h,*b=rows
    s=r"\par\medskip\noindent{"+size+r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.18}\begin{tabularx}{\linewidth}{@{}"+cols+r"@{}}\toprule "+" & ".join(r"\textbf{%s}"%x for x in h)+r"\\ \midrule "
    for i,r in enumerate(b):
        assert len(r)==len(h),r
        s+=(r"\rowcolor{zebra}" if i%2 else "")+" & ".join(r)+r"\\ "
    s+=r"\bottomrule\end{tabularx}}\par"
    s+=(r"{\small\color{ink2}\textbf{Table \stepcounter{tb}\arabic{tb}.} "+cap+r"\par}") if cap else ""
    return s+r"\medskip "
def fig(f,w,cap): return r"\par\medskip\noindent\begin{minipage}{\linewidth}\centering\includegraphics[width=%s\linewidth]{fig/%s}\par\raggedright\small\color{ink2}\textbf{Figure \stepcounter{fg}\arabic{fg}.} %s\end{minipage}\par\medskip "%(w,f,cap)
def rows(t): return [[c.strip() for c in l.split("|")] for l in t.strip().splitlines()]
def T(cols,t,cap=None,**k): return tab(cols,rows(t),cap,**k)
import re
doc=open("body.tex").read()
import re
doc=re.sub(r"@FIG\{(.*?)\}\{(.*?)\}\{\{(.*?)\}\}",lambda m:fig(*m.groups()),doc,flags=re.S)
doc=re.sub(r"@TAB\{(.*?)\}\{\{(.*?)\}\}\n(.*?)\n@END",lambda m:T(m[1],m[3],m[2] or None),doc,flags=re.S)
PRE=r"""\documentclass[10pt,a4paper]{article}
\usepackage[a4paper,margin=20mm]{geometry}\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}
\usepackage[scaled]{helvet}\renewcommand{\familydefault}{\sfdefault}
\usepackage{graphicx,booktabs,array,tabularx,enumitem,fancyhdr,amsmath,xurl,titlesec}
\usepackage[table]{xcolor}\usepackage[hidelinks]{hyperref}
\definecolor{ink2}{HTML}{555555}\definecolor{zebra}{HTML}{F5F6F8}\definecolor{acc}{HTML}{1F4E8C}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}\newcolumntype{P}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcounter{tb}\newcounter{fg}\setcounter{tocdepth}{1}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}\setlist{leftmargin=14pt,itemsep=2pt,topsep=2pt}
\titleformat{\section}{\Large\bfseries\color{acc}}{\thesection}{8pt}{}\titleformat{\subsection}{\normalsize\bfseries}{\thesubsection}{6pt}{}
\titlespacing*{\section}{0pt}{14pt}{5pt}\titlespacing*{\subsection}{0pt}{9pt}{3pt}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}\setlength{\headheight}{13pt}
\fancyfoot[L]{\scriptsize\color{ink2}RL quadrotor project -- Group 6}\fancyfoot[R]{\scriptsize\color{ink2}\thepage}
\newcommand{\code}[1]{{\fontfamily{lmtt}\selectfont\small#1}}
\hypersetup{pdftitle={RL Quadrotor Project: Full Report},pdfauthor={RL course Group 6}}\emergencystretch=2em
\begin{document}
"""
doc=re.sub(r"\\code\{([^}]*)\}",lambda m:r"\code{"+re.sub(r"([_/.])",r"\1\\allowbreak{}",m[1].replace("~",r"\textasciitilde{}").replace("_",r"\_").replace("--",r"-{}-")).replace(r"-{}-",r"-{}-")+"}",doc)
open("report.tex","w").write(PRE+doc+"\n\\end{document}\n")
for _ in range(3):
    r=subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error","report.tex"],capture_output=True,text=True,errors="replace")
print(r.returncode,r.stdout[-700:]); print([l for l in r.stdout.splitlines() if "Overfull" in l])
