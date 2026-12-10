from pathlib import Path
import re
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(r'C:\Users\lbwnb\Documents\Codex\2026-12-01\zi\outputs\manuscript')
SRC=ROOT/'论文初稿_中文.md'; OUT=ROOT/'论文初稿_中文.docx'
lines=SRC.read_text(encoding='utf-8-sig').splitlines()
doc=Document(); sec=doc.sections[0]
sec.top_margin=Inches(0.85); sec.bottom_margin=Inches(0.85); sec.left_margin=Inches(1); sec.right_margin=Inches(1)
# Document defaults
for stylename in ['Normal','Title','Heading 1','Heading 2','Heading 3','Caption']:
    s=doc.styles[stylename]
    s.font.name='Times New Roman'
    s._element.rPr.rFonts.set(qn('w:eastAsia'),'宋体')
    s.font.color.rgb=None
normal=doc.styles['Normal']; normal.font.size=Pt(11.5)
normal.paragraph_format.line_spacing=1.12; normal.paragraph_format.space_after=Pt(6)
for name,size in [('Title',18),('Heading 1',15),('Heading 2',13),('Heading 3',12)]:
    s=doc.styles[name]; s.font.size=Pt(size); s.font.bold=True
    s.paragraph_format.space_before=Pt(10 if name!='Title' else 0); s.paragraph_format.space_after=Pt(6)
    s.paragraph_format.keep_with_next=True
# no title border
for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):
    border.set(qn('w:val'),'nil')
# footer page number
fp=sec.footer.paragraphs[0]; fp.alignment=WD_ALIGN_PARAGRAPH.CENTER
run=fp.add_run(); fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); run._r.addnext(fld)

def set_run_font(run, size=None, bold=None, italic=None):
    run.font.name='Times New Roman'; run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体')
    if size: run.font.size=Pt(size)
    if bold is not None: run.bold=bold
    if italic is not None: run.italic=italic

def inline(p,text):
    parts=re.split(r'(\*\*.*?\*\*|\*.*?\*)',text)
    for part in parts:
        if not part: continue
        if part.startswith('**') and part.endswith('**'):
            r=p.add_run(part[2:-2]); set_run_font(r,bold=True)
        elif part.startswith('*') and part.endswith('*'):
            r=p.add_run(part[1:-1]); set_run_font(r,italic=True)
        else:
            r=p.add_run(part); set_run_font(r)

def shade(cell,fill):
    tcPr=cell._tc.get_or_add_tcPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),fill); tcPr.append(shd)

def repeat_header(row):
    trPr=row._tr.get_or_add_trPr(); el=OxmlElement('w:tblHeader'); el.set(qn('w:val'),'true'); trPr.append(el)

def add_table(rows):
    n=len(rows[0]); table=doc.add_table(rows=0,cols=n); table.alignment=WD_TABLE_ALIGNMENT.CENTER; table.style='Table Grid'; table.autofit=True
    for ri,rowdata in enumerate(rows):
        row=table.add_row(); row.height=None
        for ci,text in enumerate(rowdata):
            cell=row.cells[ci]; cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0]; p.paragraph_format.space_after=Pt(1); p.paragraph_format.space_before=Pt(1)
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER if ci>0 else WD_ALIGN_PARAGRAPH.LEFT
            inline(p,text.strip())
            for r in p.runs: set_run_font(r,size=7.4 if n>=7 else (8.3 if n>=5 else 9))
            if ri==0:
                shade(cell,'D9E2F3')
                for r in p.runs: r.bold=True
        if ri==0: repeat_header(row)
    doc.add_paragraph().paragraph_format.space_after=Pt(2)

in_table=False; table_rows=[]; in_eq=False; eq=[]; para=[]; image_re=re.compile(r'^!\[(.*?)\]\((.*?)\)$')
def flush_para():
    global para
    if para:
        txt=' '.join(x.strip() for x in para).strip()
        if txt:
            p=doc.add_paragraph(); inline(p,txt)
        para=[]

def flush_table():
    global table_rows
    if table_rows:
        add_table(table_rows); table_rows=[]

i=0
while i<len(lines):
    line=lines[i].rstrip()
    if line.strip()=='---':
        flush_para(); flush_table(); i+=1; continue
    if line.strip().startswith('|') and line.strip().endswith('|'):
        flush_para(); cells=[x.strip() for x in line.strip().strip('|').split('|')]
        if all(re.fullmatch(r':?-{3,}:?',x.replace(' ','')) for x in cells): i+=1; continue
        table_rows.append(cells); i+=1; continue
    flush_table()
    if line.strip().startswith('\\['):
        flush_para(); in_eq=True; eq=[]; i+=1; continue
    if in_eq:
        if line.strip().startswith('\\]'):
            p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(4); p.paragraph_format.space_after=Pt(8)
            r=p.add_run(' '.join(x.strip() for x in eq)); set_run_font(r,size=10)
            in_eq=False; eq=[]
        elif line.strip(): eq.append(line.strip())
        i+=1; continue
    m=image_re.match(line.strip())
    if m:
        flush_para(); alt,path=m.groups(); full=ROOT/path
        if full.exists():
            p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(full),width=Inches(6.25))
        else:
            p=doc.add_paragraph('[图片缺失：'+path+']'); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        i+=1; continue
    if line.startswith('# '):
        flush_para(); p=doc.add_paragraph(style='Title'); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; inline(p,line[2:]); i+=1; continue
    if line.startswith('## '):
        flush_para(); title=line[3:].strip()
        if title=='摘要': p=doc.add_paragraph(style='Heading 1'); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; inline(p,title)
        else: p=doc.add_paragraph(style='Heading 1'); inline(p,title)
        i+=1; continue
    if line.startswith('### '):
        flush_para(); p=doc.add_paragraph(style='Heading 2'); inline(p,line[4:]); i+=1; continue
    if line.startswith('#### '):
        flush_para(); p=doc.add_paragraph(style='Heading 3'); inline(p,line[5:]); i+=1; continue
    if not line.strip(): flush_para(); i+=1; continue
    para.append(line)
    i+=1
flush_para(); flush_table()
# Core properties
props=doc.core_properties; props.title='基于分块二部图配置模型与经验贝叶斯收缩的析氢电催化剂元素组合排序'; props.subject='中文研究论文工作稿'; props.author=''
doc.save(OUT)
print(OUT, OUT.stat().st_size)
