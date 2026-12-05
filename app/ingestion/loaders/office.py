import logfire
from docx import Document
from pptx import Presentation


def _parse_docx(file_path: str) -> str:
    document = Document(file_path)
    parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _parse_pptx(file_path: str) -> str:
    presentation = Presentation(file_path)
    parts = []
    for slide_number, slide in enumerate(presentation.slides, start=1):
        parts.append(f"Slide {slide_number}")
        for shape in slide.shapes:
            if not getattr(shape, "has_text_frame", False):
                continue
            for paragraph in shape.text_frame.paragraphs:
                text = "".join(run.text for run in paragraph.runs).strip()
                if text:
                    parts.append(text)
    return "\n".join(parts)


def parse_office(file_path: str):
    """
    Parses Office documents (.docx, .pptx) locally using lightweight parsers.
    """
    with logfire.span("📄 Office Document Parsing", filename=file_path):
        try:
            suffix = file_path.lower().rsplit(".", 1)[-1]
            if suffix == "docx":
                full_text = _parse_docx(file_path)
            elif suffix == "pptx":
                full_text = _parse_pptx(file_path)
            else:
                raise ValueError(f"Unsupported office format: {file_path}")

            if not full_text.strip():
                logfire.warning(f"⚠️ Parser returned empty text for {file_path}")
            else:
                logfire.info(f"✅ Successfully parsed {len(full_text)} characters")

            return full_text
        except Exception as e:
            logfire.error(f"❌ Office Parse Failed: {e}")
            raise e
