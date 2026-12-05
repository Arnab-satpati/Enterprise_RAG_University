"""Supported document parsers used by batch and user-upload ingestion."""

from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.office import parse_office
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.text import parse_text

SUPPORTED_FILE_EXTENSIONS = frozenset({"pdf", "html", "htm", "txt", "docx", "pptx"})


class UnsupportedDocumentType(ValueError):
    """Raised when a document does not have a supported file extension."""


def parse_document(file_path: str, filename: str) -> str:
    """Extract text from a supported document using its filename extension."""
    extension = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if extension not in SUPPORTED_FILE_EXTENSIONS:
        raise UnsupportedDocumentType(f"Unsupported document type: .{extension or 'unknown'}")
    if extension == "pdf":
        return parse_pdf(file_path)
    if extension in {"html", "htm"}:
        return parse_html(file_path)
    if extension == "txt":
        return parse_text(file_path)
    return parse_office(file_path)
