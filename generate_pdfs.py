"""
Generate PDF versions of Task 1 and Task 2 reports using fpdf2.
"""

from __future__ import annotations

import re
from pathlib import Path

from fpdf import FPDF

REPORTS_DIR = Path(__file__).resolve().parent / "reports"


class PDFReport(FPDF):
    def __init__(self):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_auto_page_break(auto=True, margin=15)
        self.set_margins(15, 15, 15)
        self.set_font("helvetica", "", 10)

    def header(self):
        self.set_font("helvetica", "B", 10)
        self.set_text_color(26, 62, 94)
        self.cell(0, 8, "Fremont Bridge Bicycle Counter - Data Science Assignment", new_x="LMARGIN", new_y="NEXT", align="C")
        self.set_font("helvetica", "", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 5, "Kovai.co Data Science Intern Recruitment Task", new_x="LMARGIN", new_y="NEXT", align="C")
        self.ln(3)

    def footer(self):
        self.set_y(-10)
        self.set_font("helvetica", "", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 5, f"Page {self.page_no()}", align="C")

    def h1(self, text):
        self.set_font("helvetica", "B", 16)
        self.set_text_color(26, 62, 94)
        self.cell(0, 10, text, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(26, 62, 94)
        self.set_line_width(0.5)
        self.line(15, self.get_y(), 195, self.get_y())
        self.ln(4)

    def h2(self, text):
        self.set_font("helvetica", "B", 12)
        self.set_text_color(44, 95, 138)
        self.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def h3(self, text):
        self.set_font("helvetica", "B", 10)
        self.set_text_color(44, 95, 138)
        self.cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body(self, text, size=10):
        self.set_font("helvetica", "", size)
        self.set_text_color(50, 50, 50)
        self.multi_cell(0, 5, text)
        self.ln(2)

    def bullet(self, text, size=10):
        self.set_font("helvetica", "", size)
        self.set_text_color(50, 50, 50)
        self.cell(5, 5, "*", new_x="RIGHT", new_y="TOP")
        self.multi_cell(0, 5, text)
        self.ln(1)

    def table(self, headers, rows, size=9):
        self.set_font("helvetica", "B", size)
        self.set_text_color(255, 255, 255)
        self.set_fill_color(44, 95, 138)
        col_width = 180 / len(headers)
        for h in headers:
            self.cell(col_width, 6, h, fill=True, align="C")
        self.ln()
        self.set_font("helvetica", "", size)
        self.set_text_color(50, 50, 50)
        self.set_fill_color(240, 248, 255)
        for i, row in enumerate(rows):
            fill = i % 2 == 0
            for j, cell in enumerate(row):
                self.cell(col_width, 6, str(cell), fill=fill, align="C" if j > 0 else "L")
            self.ln()
        self.ln(3)


def parse_markdown(md_text):
    lines = md_text.split("\n")
    blocks = []
    current_block = []
    current_type = None

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# "):
            if current_block:
                blocks.append((current_type, current_block))
                current_block = []
            current_type = "h1"
            current_block.append(stripped[2:])
        elif stripped.startswith("## "):
            if current_block:
                blocks.append((current_type, current_block))
                current_block = []
            current_type = "h2"
            current_block.append(stripped[3:])
        elif stripped.startswith("### "):
            if current_block:
                blocks.append((current_type, current_block))
                current_block = []
            current_type = "h3"
            current_block.append(stripped[4:])
        elif stripped.startswith("|") and not stripped.startswith("|---"):
            if current_type != "table":
                if current_block:
                    blocks.append((current_type, current_block))
                    current_block = []
                current_type = "table"
            current_block.append(stripped)
        elif stripped.startswith("|---"):
            continue
        elif stripped.startswith("- "):
            if current_type != "bullet":
                if current_block:
                    blocks.append((current_type, current_block))
                    current_block = []
                current_type = "bullet"
            current_block.append(stripped[2:])
        elif stripped == "":
            if current_block:
                blocks.append((current_type, current_block))
                current_block = []
                current_type = None
        else:
            if current_type not in ("body", None):
                if current_block:
                    blocks.append((current_type, current_block))
                    current_block = []
                current_type = "body"
            current_block.append(stripped)

    if current_block:
        blocks.append((current_type, current_block))

    return blocks


def md_to_pdf(md_path, pdf_path):
    md_text = md_path.read_text(encoding="utf-8")
    # Replace Unicode characters that fpdf2 (latin-1) can't handle
    replacements = {
        "\u2014": "-",   # em dash
        "\u2013": "-",   # en dash
        "\u2019": "'",   # right single quote
        "\u2018": "'",   # left single quote
        "\u201c": '"',   # right double quote
        "\u201d": '"',   # left double quote
        "\u2026": "...", # ellipsis
        "\u00d7": "x",   # multiplication sign
        "\u00b1": "+/-", # plus-minus
        "\u2212": "-",   # minus sign
        "\u2022": "*",   # bullet
    }
    for char, replacement in replacements.items():
        md_text = md_text.replace(char, replacement)
    # Remove any remaining non-latin-1 characters
    md_text = md_text.encode("latin-1", errors="replace").decode("latin-1")
    blocks = parse_markdown(md_text)
    pdf = PDFReport()
    pdf.add_page()

    for block_type, lines in blocks:
        if block_type == "h1":
            pdf.h1(lines[0])
        elif block_type == "h2":
            pdf.h2(lines[0])
        elif block_type == "h3":
            pdf.h3(lines[0])
        elif block_type == "body":
            text = " ".join(lines)
            text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
            pdf.body(text)
        elif block_type == "bullet":
            for line in lines:
                line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
                pdf.bullet(line)
        elif block_type == "table":
            rows = []
            for line in lines:
                cells = [c.strip() for c in line.split("|") if c.strip()]
                if cells:
                    rows.append(cells)
            if len(rows) > 1:
                pdf.table(rows[0], rows[1:])

    pdf.output(str(pdf_path))
    print(f"PDF generated: {pdf_path}")


def main():
    md_to_pdf(REPORTS_DIR / "task1_insights.md", REPORTS_DIR / "task1_insights.pdf")
    md_to_pdf(REPORTS_DIR / "task2_forecast.md", REPORTS_DIR / "task2_forecast.pdf")


if __name__ == "__main__":
    main()