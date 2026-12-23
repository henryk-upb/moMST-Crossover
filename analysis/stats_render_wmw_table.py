#!/usr/bin/env python
'''
Render the LaTeX tables of stats_wilcoxon_per_instance.py (<prefix>-wmw-table.tex) to PNG, so they
look exactly like in the thesis (Palatino, A4 text width, booktabs) and can be read directly
in analysis_log/.

Needs pdflatex, pdfcrop and ghostscript (gs).

Usage:
  python analysis/stats_render_wmw_table.py <prefix>-wmw-table.tex [more.tex ...]
      -> writes <prefix>-wmw-table.png next to every .tex file
'''
import argparse
import os
import shutil
import subprocess
import tempfile

TEMPLATE = r'''\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage{palatino}
\usepackage{mathpazo}
\usepackage{amsmath}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{graphicx}
\usepackage[font=small,labelfont=bf,justification=justified]{caption}
\usepackage[paperwidth=21cm,paperheight=60cm,left=2.9cm,right=2.9cm,top=1cm,bottom=1cm]{geometry}
\pagestyle{empty}
\begin{document}
%s
\end{document}
'''


def render(tex_path, dpi = 250):
    with open(tex_path) as f:
        table = f.read().replace('\\begin{table}[p]', '\\begin{table}[h]')
    out_png = os.path.splitext(tex_path)[0] + '.png'
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, 't.tex'), 'w') as f:
            f.write(TEMPLATE % table)
        run = lambda *cmd: subprocess.run(cmd, cwd = tmp, check = True, capture_output = True)
        run('pdflatex', '-interaction=nonstopmode', 't.tex')
        run('pdfcrop', '--margins', '20', 't.pdf', 'c.pdf')
        run('gs', '-q', '-dSAFER', '-dBATCH', '-dNOPAUSE', '-sDEVICE=png16m', f'-r{dpi}',
            '-dTextAlphaBits=4', '-dGraphicsAlphaBits=4', '-sOutputFile=t.png', 'c.pdf')
        shutil.copy(os.path.join(tmp, 't.png'), out_png)
    return out_png


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tex', nargs = '+')
    ap.add_argument('--dpi', type = int, default = 250)
    args = ap.parse_args()
    for t in args.tex:
        print(render(t, args.dpi))
