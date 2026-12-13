"""
Export a Markdown research report to Word (.docx) and PDF.
"""

import io
import os
import re
from datetime import datetime

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor
from fpdf import FPDF


# =====================================================
# Shared helpers
# =====================================================

def _is_table_separator(line: str) -> bool:
    return bool(re.match(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$", line))


def _split_row(line: str):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _parse_blocks(markdown_text: str):
    """Turn Markdown into simple blocks: heading, bullet, number, table, para."""
    lines = markdown_text.replace("\r\n", "\n").split("\n")
    blocks, i = [], 0

    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped or stripped in ("---", "***", "___"):
            i += 1
            continue

        # Table
        if stripped.startswith("|") and i + 1 < len(lines) and _is_table_separator(lines[i + 1]):
            rows = [_split_row(stripped)]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            blocks.append(("table", rows))
            continue

        heading = re.match(r"^(#{1,6})\s+(.*)", stripped)
        if heading:
            blocks.append(("heading", len(heading.group(1)), heading.group(2).strip("# ")))
        elif re.match(r"^[-*+]\s+", stripped):
            blocks.append(("bullet", re.sub(r"^[-*+]\s+", "", stripped)))
        elif re.match(r"^\d+[.)]\s+", stripped):
            blocks.append(("number", stripped))
        else:
            blocks.append(("para", stripped))
        i += 1

    return blocks


def _clean_inline(text: str) -> str:
    """Remove Markdown symbols; keep link text and URL."""
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = text.replace("**", "").replace("__", "")
    text = re.sub(r"(?<!\w)\*(?!\s)([^*]+)(?<!\s)\*(?!\w)", r"\1", text)
    return text


# =====================================================
# Word (.docx)
# =====================================================

def _add_rich_text(paragraph, text: str):
    """Add text to a paragraph, making **bold** parts bold."""
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    for part in re.split(r"(\*\*[^*]+\*\*)", text):
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            paragraph.add_run(part[2:-2]).bold = True
        elif part:
            paragraph.add_run(part.replace("__", ""))


def markdown_to_docx(markdown_text: str, topic: str = "") -> bytes:
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    for block in _parse_blocks(markdown_text):
        kind = block[0]

        if kind == "heading":
            level = min(block[1], 4)
            if level == 1:
                h = doc.add_heading(_clean_inline(block[2]), level=0)
                h.alignment = WD_ALIGN_PARAGRAPH.CENTER
                meta = doc.add_paragraph(
                    f"Prepared by AI Research Team · {datetime.now():%d %B %Y}"
                )
                meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
                meta.runs[0].font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
            else:
                doc.add_heading(_clean_inline(block[2]), level=level - 1)

        elif kind == "bullet":
            _add_rich_text(doc.add_paragraph(style="List Bullet"), block[1])

        elif kind == "number":
            _add_rich_text(doc.add_paragraph(), block[1])

        elif kind == "table":
            rows = block[1]
            cols = max(len(r) for r in rows)
            table = doc.add_table(rows=len(rows), cols=cols)
            table.style = "Light Grid Accent 1"
            for r, row in enumerate(rows):
                for c in range(cols):
                    cell_text = _clean_inline(row[c]) if c < len(row) else ""
                    cell = table.cell(r, c)
                    cell.text = cell_text
                    if r == 0 and cell.paragraphs[0].runs:
                        cell.paragraphs[0].runs[0].bold = True
            doc.add_paragraph()

        else:
            _add_rich_text(doc.add_paragraph(), block[1])

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


# =====================================================
# PDF
# =====================================================

_FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
]


class _ReportPDF(FPDF):
    font_family_name = "Helvetica"

    def multi_cell(self, *args, **kwargs):
        # Always return to the left margin on a new line after each block
        kwargs.setdefault("new_x", "LMARGIN")
        kwargs.setdefault("new_y", "NEXT")
        return super().multi_cell(*args, **kwargs)

    def footer(self):
        self.set_y(-12)
        self.set_font(self.font_family_name, "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"AI Research Team  |  Page {self.page_no()}", align="C")


def markdown_to_pdf(markdown_text: str, topic: str = "") -> bytes:
    pdf = _ReportPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(18, 18, 18)

    # Use a Unicode font if available (installed via packages.txt)
    unicode_font = next((p for p in _FONT_PATHS if os.path.exists(p)), None)
    if unicode_font:
        bold_path = unicode_font.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
        pdf.add_font("DejaVu", "", unicode_font)
        pdf.add_font("DejaVu", "B", bold_path if os.path.exists(bold_path) else unicode_font)
        pdf.font_family_name = "DejaVu"

    family = pdf.font_family_name

    def safe(text: str) -> str:
        text = _clean_inline(text)
        if unicode_font:
            return text
        replacements = {"–": "-", "—": "-", "‘": "'", "’": "'",
                        "“": '"', "”": '"', "•": "-", "…": "..."}
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text.encode("latin-1", "replace").decode("latin-1")

    pdf.add_page()
    width = pdf.w - pdf.l_margin - pdf.r_margin

    for block in _parse_blocks(markdown_text):
        kind = block[0]
        pdf.set_x(pdf.l_margin)

        if kind == "heading":
            level = block[1]
            text = safe(block[2])
            if level == 1:
                pdf.set_font(family, "B", 20)
                pdf.set_text_color(30, 58, 138)
                pdf.multi_cell(width, 10, text, align="C")
                pdf.set_font(family, "", 10)
                pdf.set_text_color(100, 116, 139)
                pdf.multi_cell(width, 6, safe(
                    f"Prepared by AI Research Team · {datetime.now():%d %B %Y}"), align="C")
                pdf.ln(6)
            else:
                size = {2: 15, 3: 13}.get(level, 12)
                pdf.ln(3)
                pdf.set_font(family, "B", size)
                pdf.set_text_color(30, 58, 138)
                pdf.multi_cell(width, size * 0.55, text)
                if level == 2:
                    y = pdf.get_y()
                    pdf.set_draw_color(37, 99, 235)
                    pdf.line(pdf.l_margin, y + 1, pdf.l_margin + width, y + 1)
                    pdf.ln(3)
                else:
                    pdf.ln(1)

        elif kind in ("bullet", "number"):
            pdf.set_font(family, "", 11)
            pdf.set_text_color(33, 37, 41)
            prefix = ("• " if unicode_font else "- ") if kind == "bullet" else ""
            pdf.set_x(pdf.l_margin + 4)
            pdf.multi_cell(width - 4, 6, prefix + safe(block[1]))
            pdf.ln(1)

        elif kind == "table":
            rows = block[1]
            cols = max(len(r) for r in rows)
            pdf.set_font(family, "", 9)
            pdf.set_text_color(33, 37, 41)
            try:
                with pdf.table(col_widths=[1] * cols, line_height=5.5,
                               text_align="LEFT", first_row_as_headings=True) as table:
                    for row in rows:
                        r = table.row()
                        for c in range(cols):
                            r.cell(safe(row[c]) if c < len(row) else "")
            except Exception:
                for row in rows:
                    pdf.multi_cell(width, 5.5, safe(" | ".join(row)))
            pdf.ln(3)

        else:
            pdf.set_font(family, "", 11)
            pdf.set_text_color(33, 37, 41)
            pdf.multi_cell(width, 6, safe(block[1]))
            pdf.ln(2)

    return bytes(pdf.output())
