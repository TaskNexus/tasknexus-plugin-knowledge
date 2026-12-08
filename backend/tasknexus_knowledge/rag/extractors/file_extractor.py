from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any


SUPPORTED_FILE_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".mdx",
    ".pdf",
    ".docx",
    ".csv",
    ".xlsx",
    ".html",
    ".htm",
}


def _decode_bytes(raw_bytes: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _extract_pdf(file_path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    pages: list[str] = []
    for page in reader.pages:
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(text)
    return pages


def _extract_docx(file_path: Path) -> list[str]:
    from docx import Document as WordDocument
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = WordDocument(str(file_path))
    blocks: list[str] = []
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if text:
                blocks.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, document)
            rows = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    rows.append(cells)
            if rows:
                header = rows[0]
                markdown_lines = [
                    "| " + " | ".join(header) + " |",
                    "| " + " | ".join(["---"] * len(header)) + " |",
                ]
                for data_row in rows[1:]:
                    padded = data_row + [""] * max(0, len(header) - len(data_row))
                    markdown_lines.append("| " + " | ".join(padded[: len(header)]) + " |")
                blocks.append("\n".join(markdown_lines))
    return ["\n\n".join(blocks)] if blocks else []


def _extract_csv(file_path: Path, *, doc_form: str) -> tuple[list[str], list[tuple[str, str]]]:
    content = _decode_bytes(file_path.read_bytes())
    reader = csv.reader(io.StringIO(content))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return [], []
    if doc_form == "qa_model":
        qa_pairs: list[tuple[str, str]] = []
        start_index = 1 if len(rows) > 1 and rows[0][0].strip().lower() in {"question", "q", "问题"} else 0
        for row in rows[start_index:]:
            if len(row) >= 2 and row[0].strip():
                qa_pairs.append((row[0].strip(), row[1].strip()))
        return [], qa_pairs

    headers = [cell.strip() or f"列{index + 1}" for index, cell in enumerate(rows[0])]
    records: list[str] = []
    for row in rows[1:]:
        pairs = []
        for index, header in enumerate(headers):
            value = row[index].strip() if index < len(row) else ""
            if value:
                pairs.append(f"{header}: {value}")
        if pairs:
            records.append("\n".join(pairs))
    if not records:
        records = [" | ".join(headers)]
    return records, []


def _extract_xlsx(file_path: Path, *, doc_form: str) -> tuple[list[str], list[tuple[str, str]]]:
    from openpyxl import load_workbook

    workbook = load_workbook(filename=str(file_path), read_only=True, data_only=True)
    texts: list[str] = []
    qa_pairs: list[tuple[str, str]] = []
    try:
        for sheet in workbook.worksheets:
            rows = []
            for raw_row in sheet.iter_rows(values_only=True):
                cells = ["" if value is None else str(value).strip() for value in raw_row]
                if any(cells):
                    rows.append(cells)
            if not rows:
                continue
            if doc_form == "qa_model":
                start_index = 1 if len(rows) > 1 and rows[0][0].lower() in {"question", "q", "问题"} else 0
                for row in rows[start_index:]:
                    if len(row) >= 2 and row[0]:
                        qa_pairs.append((row[0], row[1]))
                continue
            headers = [cell or f"列{index + 1}" for index, cell in enumerate(rows[0])]
            for row in rows[1:]:
                pairs = []
                for index, header in enumerate(headers):
                    value = row[index] if index < len(row) else ""
                    if value:
                        pairs.append(f"{header}: {value}")
                if pairs:
                    texts.append(f"[{sheet.title}]\n" + "\n".join(pairs))
    finally:
        workbook.close()
    return texts, qa_pairs


def _extract_html(file_path: Path) -> list[str]:
    from bs4 import BeautifulSoup

    html = _decode_bytes(file_path.read_bytes())
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "svg"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return ["\n".join(lines)] if lines else []


def extract_from_file(file_path: Path, *, doc_form: str = "text_model") -> dict[str, Any]:
    extension = file_path.suffix.lower()
    if extension not in SUPPORTED_FILE_EXTENSIONS:
        raise ValueError(f"不支持的文件格式：{extension or '未知'}。")

    qa_pairs: list[tuple[str, str]] = []
    if extension in {".txt", ".md", ".markdown", ".mdx"}:
        texts = [_decode_bytes(file_path.read_bytes())]
    elif extension == ".pdf":
        texts = _extract_pdf(file_path)
    elif extension == ".docx":
        texts = _extract_docx(file_path)
    elif extension == ".csv":
        texts, qa_pairs = _extract_csv(file_path, doc_form=doc_form)
    elif extension == ".xlsx":
        texts, qa_pairs = _extract_xlsx(file_path, doc_form=doc_form)
    elif extension in {".html", ".htm"}:
        texts = _extract_html(file_path)
    else:
        raise ValueError(f"不支持的文件格式：{extension}。")

    return {"texts": texts, "qa_pairs": qa_pairs}
