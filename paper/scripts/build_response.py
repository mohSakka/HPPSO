"""Build the response PDF from the authoritative editable TXT."""
from pathlib import Path
import re
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak

PAPER = Path(__file__).resolve().parents[1]
text = (PAPER / 'Response_to_Reviewer_2.txt').read_text(encoding='utf-8')
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='ResponseBody', fontName='Helvetica', fontSize=10,
                          leading=14, spaceAfter=9, splitLongWords=True))
styles.add(ParagraphStyle(name='ResponseHeading', fontName='Helvetica-Bold',
                          fontSize=14, leading=18, spaceAfter=12,
                          textColor=colors.HexColor('#123e65')))
blocks = re.split(r'\nCOMMENT (\d+): ', text)
assert len(blocks) == 33, 'Expected 16 reviewer comments'
intro = blocks[0].strip().split('\n', 2)
story = [Paragraph(escape(intro[0]), styles['Title']),
         Paragraph(escape(intro[1]), styles['ResponseBody']),
         Paragraph(escape(intro[2]), styles['ResponseBody']), Spacer(1, 12)]
for i in range(1, len(blocks), 2):
    number, body = blocks[i:i+2]
    title, remainder = body.split('\n', 1)
    story.append(Paragraph(f'Comment {number}. {escape(title)}', styles['ResponseHeading']))
    for paragraph in remainder.strip().split('\n\n'):
        label, content = paragraph.split(': ', 1)
        story.append(Paragraph(f'<b>{escape(label)}.</b> {escape(content)}', styles['ResponseBody']))
    if number != '16':
        story.append(PageBreak())

def footer(canvas, document):
    canvas.setFont('Helvetica', 8)
    canvas.drawString(45, 25, 'HPPSO | Reviewer 2 response | 12 December 2026')
    canvas.drawRightString(A4[0] - 45, 25, str(document.page))

SimpleDocTemplate(str(PAPER / 'Response_to_Reviewer_2.pdf'), pagesize=A4,
                  leftMargin=45, rightMargin=45, topMargin=44, bottomMargin=44,
                  title='HPPSO - Response to Reviewer 2').build(
                      story, onFirstPage=footer, onLaterPages=footer)
print('Response PDF rebuilt from 16 comments.')
