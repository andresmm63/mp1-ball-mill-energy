"""Convert the MME main.tex (sn-jnl) into a pandoc-friendly LaTeX file for Word export.

Functional style: each step is a pure str -> str transformation.
Numbers for sections, equations, tables, figures and citations come from main.aux,
so the Word file carries exactly the numbering of the compiled PDF.
Usage: python3 tex2word.py <latex_dir> <out_dir>
"""
import re
import sys
from pathlib import Path


def find_group(s, i):
    """Return (content, end) of the brace group starting at s[i] == '{'."""
    assert s[i] == '{', s[i:i + 30]
    depth = 0
    for j in range(i, len(s)):
        if s[j] == '{' and s[j - 1] != '\\':
            depth += 1
        elif s[j] == '}' and s[j - 1] != '\\':
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise ValueError('unbalanced')


def sub_macro(s, name, fn, nargs=1):
    """Replace \\name{a}{b}... by fn(a, b, ...), handling nested braces."""
    out, pos = [], 0
    pat = re.compile(r'\\' + name + r'(?![A-Za-z])\s*(\[[^\]]*\])?\s*(?=\{)')
    while True:
        m = pat.search(s, pos)
        if not m:
            break
        args, k = [], m.end()
        for _ in range(nargs):
            while s[k].isspace():
                k += 1
            a, k = find_group(s, k)
            args.append(a)
        out.append(s[pos:m.start()])
        out.append(fn(*args))
        pos = k
    out.append(s[pos:])
    return ''.join(out)


def read_aux(aux):
    labels = dict(re.findall(r'\\newlabel\{([^}]*)\}\{\{([^}]*)\}', aux))
    cites = {k: int(n) for k, n in re.findall(r'\\bibcite\{([^}]*)\}\{\{(\d+)\}', aux)}
    return labels, cites


def compress(nums):
    nums = sorted(set(nums))
    runs, start, prev = [], nums[0], nums[0]
    for n in nums[1:] + [None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        runs.append(str(start) if start == prev else
                    (f'{start},{prev}' if prev == start + 1 else f'{start}--{prev}'))
        if n is not None:
            start = prev = n
    return '[' + ','.join(runs) + ']'


def do_cites(s, cites):
    return sub_macro(s, 'cite', lambda keys: compress([cites[k.strip()] for k in keys.split(',')]))


def do_refs(s, labels):
    return sub_macro(s, 'ref', lambda k: labels[k])


def do_equations(s, labels):
    s = re.sub(r'\\(begin|end)\{subequations\}\n?', '', s)

    def eq(m):
        body = m.group(1)
        lab = re.search(r'\\label\{([^}]*)\}', body)
        body = re.sub(r'\\label\{[^}]*\}', '', body).strip()
        tag = f'\n\nEQNUM ({labels[lab.group(1)]})\n\n' if lab else ''
        return f'\\begin{{equation*}}\n{body}\n\\end{{equation*}}{tag}'
    return re.sub(r'\\begin\{equation\}(.*?)\\end\{equation\}', eq, s, flags=re.S)


def do_figures(s, labels, figdir):
    def fig(m):
        body = m.group(0)
        path = re.search(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}', body).group(1)
        name = Path(path).name
        lab = re.search(r'\\label\{([^}]*)\}', body).group(1)
        cap, _ = find_group(body, body.index('\\caption') + len('\\caption'))
        return (f'\\begin{{figure}}\n\\includegraphics{{{figdir}/{name}.png}}\n'
                f'\\caption{{\\textbf{{Fig. {labels[lab]}}} {cap}}}\n\\end{{figure}}')
    return re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', fig, s, flags=re.S)


def count_cols(spec):
    spec = re.sub(r'@\{[^}]*\}', '', spec)
    spec = re.sub(r'>\{(?:[^{}]|\{[^{}]*\})*\}', '', spec)
    return len(re.findall(r'[lcrXp]', spec))


def do_tables(s, labels):
    def tab(m):
        body = m.group(0)
        lab = re.search(r'\\label\{([^}]*)\}', body).group(1)
        cap, _ = find_group(body, body.index('\\caption') + len('\\caption'))
        notes = []
        body = sub_macro(body, 'footnotetext', lambda t: notes.append(t) or '')
        body = re.sub(r'\\begin\{tabularx\}\{\\textwidth\}', r'\\begin{tabular}', body)
        body = body.replace('\\end{tabularx}', '\\end{tabular}')
        spec_m = re.search(r'\\begin\{tabular\}', body)
        spec, end = find_group(body, spec_m.end())
        body = body[:spec_m.end()] + '{' + 'l' * count_cols(spec) + '}' + body[end:]
        body = re.sub(r'\\(footnotesize|small|centering)\b', '', body)
        body = re.sub(r'\\setlength\{\\tabcolsep\}\{[^}]*\}', '', body)
        body = body.replace('\\botrule', '\\bottomrule')
        body = re.sub(r'\\caption\{', r'\\caption{\\textbf{Table ' + labels[lab] + '} ', body, count=1)
        body = re.sub(r'\\label\{[^}]*\}', '', body)
        body = re.sub(r'\\begin\{table\}\[[^\]]*\]', r'\\begin{table}', body)
        tail = ''.join(f'\n\nTABNOTE {n}\n' for n in notes)
        return body + tail
    return re.sub(r'\\begin\{table\}.*?\\end\{table\}', tab, s, flags=re.S)


def do_sections(s, labels):
    def sec(level):
        def f(m):
            title, lab = m.group(1), m.group(2)
            return f'\\{level}*{{{labels[lab]} {title}}}'
        return f
    s = re.sub(r'\\section\{([^}]*)\}\\label\{([^}]*)\}', sec('section'), s)
    s = re.sub(r'\\subsection\{([^}]*)\}\\label\{([^}]*)\}', sec('subsection'), s)
    s = sub_macro(s, 'bmhead', lambda t: f'\\subsection*{{{t}}}')
    return s


def cleanup(s):
    s = re.sub(r'\$_(\w)\$', r'\\textsubscript{\1}', s)
    s = re.sub(r'\$\^\{\\mathrm\{(\w)\}\}\$', r'\\textsuperscript{\1}', s)
    s = re.sub(r'\$\^(\w)\$', r'\\textsuperscript{\1}', s)
    s = s.replace('\\textmu{}', 'µ').replace('\\textmu', 'µ')
    s = s.replace('\\backmatter', '')
    s = sub_macro(s, 'authorfill', lambda t: f'AFILLS{t}AFILLE')
    s = re.sub(r'\\bibliography\{refs\}', 'BIBLIOGRAPHY_HERE', s)
    return s


def bib_items(bbl):
    items = re.split(r'\\bibitem', bbl)[1:]
    out = []
    for it in items:
        it = re.sub(r'^\[(?:[^\[\]]|\[[^\]]*\])*\]', '', it, count=1)  # optional natbib label
        _, k = find_group(it, it.index('{'))
        text = it[k:]
        text = text.replace('\\end{thebibliography}', '')
        text = sub_macro(text, 'doi', lambda d: f'https://doi.org/{d}')
        text = sub_macro(text, 'url', lambda u: u)
        text = text.replace('\\urlprefix', 'URL ')
        out.append(' '.join(text.split()))
    return out


def front_matter(tex):
    title = re.search(r'\\title\[[^\]]*\]\{([^}]*)\}', tex).group(1)
    abstract, _ = find_group(tex, tex.index('\\abstract') + len('\\abstract'))
    abstract = abstract.replace('\\unboldmath', '').strip()
    kw = re.search(r'\\keywords\{([^}]*)\}', tex).group(1)
    authors = ('AFILLS First name SurnameAFILLE\\textsuperscript{1*} (ORCID: AFILLS 0000-0000-0000-0000AFILLE), '
               'AFILLS First name SurnameAFILLE\\textsuperscript{2}, AFILLS First name SurnameAFILLE\\textsuperscript{3}')
    affils = '\n\n'.join(f'\\textsuperscript{{{i}}}AFILLS Department, Institution, City, CountryAFILLE' for i in (1, 2, 3))
    corr = '\\textsuperscript{*}Corresponding author. E-mail: AFILLS corresponding.author@institutionAFILLE'
    return (f'\\title{{{title}}}\n\\begin{{document}}\n\\maketitle\n\n{authors}\n\n{affils}\n\n{corr}\n\n'
            f'\\section*{{Abstract}}\n\n{abstract}\n\n\\textbf{{Keywords:}} {kw}\n\n')


def main(src, out):
    src, out = Path(src), Path(out)
    tex = (src / 'main.tex').read_text(encoding='utf-8')
    labels, cites = read_aux((src / 'main.aux').read_text(encoding='utf-8'))
    body = tex[tex.index('\\maketitle') + len('\\maketitle'):tex.index('\\end{document}')]
    steps = [lambda x: do_tables(x, labels), lambda x: do_figures(x, labels, 'figs'),
             lambda x: do_equations(x, labels), lambda x: do_sections(x, labels),
             lambda x: do_cites(x, cites), lambda x: do_refs(x, labels), cleanup]
    for f in steps:
        body = f(body)
    refs = bib_items((src / 'main.bbl').read_text(encoding='utf-8'))
    bib = '\\section*{References}\n\n' + '\n\n'.join(f'REFITEM{n}. {t}' for n, t in enumerate(refs, 1))
    body = body.replace('BIBLIOGRAPHY_HERE', bib)
    doc = ('\\documentclass{article}\n\\usepackage{amsmath}\n' + front_matter(tex) + body + '\n\\end{document}\n')
    (out / 'word_src.tex').write_text(doc, encoding='utf-8')
    print('labels', len(labels), 'cites', len(cites), 'refs', len(refs))


if __name__ == '__main__':
    main(*sys.argv[1:3])
