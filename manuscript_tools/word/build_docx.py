"""Markdown fix-ups, reference.docx with MME text formatting, pandoc -> docx, docx post-processing.

MME (Springer) text formatting: Word .docx, plain 10-pt Times, automatic page numbers,
Word tables, equation editor for equations, at most three heading levels.
Usage: python3 build_docx.py <workdir> <out.docx>
"""
import re
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Cm

FONT = 'Times New Roman'


def fix_markdown(md):
    md = md.replace('`<!-- -->`{=html}', '[]{}')
    md = re.sub(r'AFILLS\s*(.*?)\s*AFILLE', lambda m: f'[\\[{m.group(1)}\\]]{{custom-style="Author fill"}}', md, flags=re.S)
    md = re.sub(r'^TABNOTE (.*)$', r'::: {custom-style="Table note"}\n\1\n:::', md, flags=re.M)
    md = re.sub(r'^REFITEM(\d+)\. (.*)$', r'::: {custom-style="Reference"}\n\1\\. \2\n:::', md, flags=re.M)
    md = re.sub(r'!\[(.*?)\]\((figs/Fig(\d)\.png)\)(\{[^}]*\})?',
                lambda m: f'![{m.group(1)}]({m.group(2)}){{width={"9.6" if m.group(3) == "3" else "16"}cm}}', md, flags=re.S)
    return md


def set_font(style, size, bold=None, italic=None, color=RGBColor(0, 0, 0)):
    f = style.font
    f.name, f.size = FONT, Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    f.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn('w:rFonts'))
    if rfonts is None:
        rfonts = OxmlElement('w:rFonts')
        rpr.append(rfonts)
    for a in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'):
        rfonts.set(qn(a), FONT)
    for a in ('w:asciiTheme', 'w:hAnsiTheme', 'w:cstheme', 'w:eastAsiaTheme'):
        rfonts.attrib.pop(qn(a), None)


def add_page_number_footer(section):
    p = section.footer.paragraphs[0]
    p._p.get_or_add_pPr().append(OxmlElement('w:suppressLineNumbers'))
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, text in (('begin', None), (None, 'PAGE'), ('end', None)):
        if tag:
            el = OxmlElement('w:fldChar')
            el.set(qn('w:fldCharType'), tag)
        else:
            el = OxmlElement('w:instrText')
            el.set(qn('xml:space'), 'preserve')
            el.text = text
        run._r.append(el)


def make_reference(path):
    subprocess.run(['pandoc', '-o', str(path), '--print-default-data-file', 'reference.docx'], check=True)
    doc = Document(path)
    st = {s.name: s for s in doc.styles}
    styles = doc.styles
    for name in ('Normal', 'Body Text', 'First Paragraph', 'Compact', 'Abstract', 'Author', 'Date',
                 'Block Text', 'Footnote Text', 'Bibliography'):
        if name in st:
            set_font(st[name], 10)
    for name in ('Body Text', 'First Paragraph'):
        pf = st[name].paragraph_format
        pf.line_spacing, pf.space_before, pf.space_after = 1.5, Pt(0), Pt(6)
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    set_font(st['Title'], 14, bold=True)
    st['Title'].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for name, size, it in (('Heading 1', 12, False), ('Heading 2', 10, False), ('Heading 3', 10, True)):
        set_font(st[name], size, bold=True, italic=it)
        st[name].paragraph_format.space_before = Pt(12)
        st[name].paragraph_format.space_after = Pt(6)
    for name in ('Caption', 'Table Caption', 'Image Caption'):
        if name in st:
            set_font(st[name], 9, italic=False)
            st[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    from docx.enum.style import WD_STYLE_TYPE
    af = styles.add_style('Author fill', WD_STYLE_TYPE.CHARACTER)
    af.font.color.rgb = RGBColor(0xC0, 0, 0)
    af.font.highlight_color = 7  # yellow
    tn = styles.add_style('Table note', WD_STYLE_TYPE.PARAGRAPH)
    tn.base_style = st['Normal']
    set_font(tn, 8)
    tn.paragraph_format.space_after = Pt(10)
    rf = styles.add_style('Reference', WD_STYLE_TYPE.PARAGRAPH)
    rf.base_style = st['Normal']
    set_font(rf, 9)
    rf.paragraph_format.left_indent, rf.paragraph_format.first_line_indent = Cm(0.7), Cm(-0.7)
    rf.paragraph_format.space_after = Pt(3)
    rf.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
        setattr(sec, side, Cm(2.5))
    add_page_number_footer(sec)
    ln = OxmlElement('w:lnNumType')
    ln.set(qn('w:countBy'), '1')
    ln.set(qn('w:restart'), 'continuous')
    sec._sectPr.append(ln)
    doc.save(path)


def border(tag, sz):
    el = OxmlElement(f'w:{tag}')
    el.set(qn('w:val'), 'single')
    el.set(qn('w:sz'), str(sz))
    el.set(qn('w:space'), '0')
    el.set(qn('w:color'), '000000')
    return el


def booktabs(table):
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn('w:tblBorders'))
    if old is not None:
        tblPr.remove(old)
    b = OxmlElement('w:tblBorders')
    b.append(border('top', 8))
    b.append(border('bottom', 8))
    tblPr.append(b)
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tb = OxmlElement('w:tcBorders')
        tb.append(border('bottom', 4))
        tcPr.append(tb)
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                for r in p.runs:
                    r.font.size, r.font.name = Pt(8), FONT


def no_borders_table(doc, widths_cm):
    t = doc.add_table(rows=1, cols=len(widths_cm))
    tblPr = t._tbl.tblPr
    b = OxmlElement('w:tblBorders')
    for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        e = OxmlElement(f'w:{side}')
        e.set(qn('w:val'), 'nil')
        b.append(e)
    tblPr.append(b)
    for cell, w in zip(t.rows[0].cells, widths_cm):
        cell.width = Cm(w)
    return t


def number_equations(doc):
    """Put each display equation and its number in a borderless 1x2 Word table (equation centred, number right)."""
    paras = list(doc.paragraphs)
    n = 0
    for i, p in enumerate(paras):
        m = re.fullmatch(r'EQNUM (\(\w+\))', p.text.strip())
        if not m:
            continue
        eq_p = paras[i - 1]
        assert eq_p._p.find(qn('m:oMathPara')) is not None, eq_p.text
        t = no_borders_table(doc, [14.5, 1.5])
        eq_p._p.addprevious(t._tbl)
        c0, c1 = t.rows[0].cells
        c0._tc.remove(c0.paragraphs[0]._p)
        c0._tc.append(eq_p._p)
        eq_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        omp = eq_p._p.find(qn('m:oMathPara'))
        ppr = OxmlElement('m:oMathParaPr')
        jc = OxmlElement('m:jc')
        jc.set(qn('m:val'), 'center')
        ppr.append(jc)
        omp.insert(0, ppr)
        c1.paragraphs[0].text = m.group(1)
        c1.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        for c in (c0, c1):
            tcPr = c._tc.get_or_add_tcPr()
            v = OxmlElement('w:vAlign')
            v.set(qn('w:val'), 'center')
            tcPr.append(v)
        p._p.getparent().remove(p._p)
        n += 1
    return n


def postprocess(path, sectpr_src):
    doc = Document(path)
    for t in doc.tables:
        booktabs(t)
    print('numbered equations:', number_equations(doc))
    # pandoc keeps the reference doc's styles but writes its own final sectPr: copy page setup, footer, line numbers
    ref = Document(sectpr_src)
    body = doc.element.body
    old = body.find(qn('w:sectPr'))
    new = deepcopy(ref.element.body.find(qn('w:sectPr')))
    for fr in new.findall(qn('w:footerReference')) + new.findall(qn('w:headerReference')):
        new.remove(fr)
    body.remove(old)
    body.append(new)
    sec = doc.sections[0]
    sec.footer.is_linked_to_previous = False
    add_page_number_footer(sec)
    doc.save(path)


def main(work, out):
    work = Path(work)
    md = fix_markdown((work / 'word_src.md').read_text(encoding='utf-8'))
    (work / 'word_fixed.md').write_text(md, encoding='utf-8')
    ref = work / 'reference_mme.docx'
    make_reference(ref)
    subprocess.run(['pandoc', str(work / 'word_fixed.md'), '-f', 'markdown', '-o', out,
                    '--reference-doc', str(ref), '--resource-path', str(work)], check=True)
    postprocess(out, ref)
    print('written', out)


if __name__ == '__main__':
    main(*sys.argv[1:3])
