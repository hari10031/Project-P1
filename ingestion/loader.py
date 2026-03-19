"""
Document loaders for various file formats.
"""
from pathlib import Path
from dataclasses import dataclass
from typing import Any
import io


@dataclass
class LoadedDocument:
    """Represents a loaded document with text and metadata."""
    text: str
    metadata: dict[str, Any]


class DocumentLoader:
    """Loads documents from various file formats."""

    SUPPORTED_EXTENSIONS = {".txt", ".csv", ".xlsx", ".xls", ".pdf"}

    @classmethod
    def load(cls, file_path: str | Path = None, uploaded_file=None) -> list[LoadedDocument]:
        """
        Load a document from a file path or a Streamlit UploadedFile.
        Returns a list of LoadedDocument (one per logical section/row).
        """
        if uploaded_file is not None:
            name = uploaded_file.name
            ext = Path(name).suffix.lower()
            content = uploaded_file.read()
            uploaded_file.seek(0)
            return cls._load_by_extension(ext, name, content_bytes=content)
        elif file_path is not None:
            path = Path(file_path)
            ext = path.suffix.lower()
            content = path.read_bytes()
            return cls._load_by_extension(ext, path.name, content_bytes=content)
        else:
            raise ValueError("Either file_path or uploaded_file must be provided.")

    @classmethod
    def _load_by_extension(cls, ext: str, filename: str, content_bytes: bytes) -> list[LoadedDocument]:
        if ext == ".txt":
            return cls._load_txt(filename, content_bytes)
        elif ext == ".csv":
            return cls._load_csv(filename, content_bytes)
        elif ext in (".xlsx", ".xls"):
            return cls._load_excel(filename, content_bytes)
        elif ext == ".pdf":
            return cls._load_pdf(filename, content_bytes)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    @staticmethod
    def _load_txt(filename: str, content_bytes: bytes) -> list[LoadedDocument]:
        text = content_bytes.decode("utf-8", errors="replace")
        return [LoadedDocument(text=text, metadata={"source_file": filename, "format": "txt"})]

    @staticmethod
    def _load_csv(filename: str, content_bytes: bytes) -> list[LoadedDocument]:
        import pandas as pd
        df = pd.read_csv(io.BytesIO(content_bytes))
        docs = []
        for idx, row in df.iterrows():
            row_text = " | ".join(f"{col}: {val}" for col, val in row.items() if pd.notna(val))
            docs.append(LoadedDocument(
                text=row_text,
                metadata={"source_file": filename, "format": "csv", "row_index": idx},
            ))
        return docs

    @staticmethod
    def _load_excel(filename: str, content_bytes: bytes) -> list[LoadedDocument]:
        import pandas as pd
        # sheet_name=None reads ALL sheets, returns dict {sheet_name: DataFrame}
        sheets = pd.read_excel(io.BytesIO(content_bytes), sheet_name=None)
        docs = []
        for sheet_name, df in sheets.items():
            for idx, row in df.iterrows():
                row_text = " | ".join(f"{col}: {val}" for col, val in row.items() if pd.notna(val))
                if row_text.strip():
                    docs.append(LoadedDocument(
                        text=f"[Sheet: {sheet_name}] {row_text}",
                        metadata={
                            "source_file": filename,
                            "format": "excel",
                            "sheet_name": str(sheet_name),
                            "row_index": f"{sheet_name}_{idx}",
                        },
                    ))
        return docs

    @staticmethod
    def _load_pdf(filename: str, content_bytes: bytes) -> list[LoadedDocument]:
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(io.BytesIO(content_bytes))
            docs = []
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(LoadedDocument(
                        text=text,
                        metadata={"source_file": filename, "format": "pdf", "page_number": page_num + 1},
                    ))
            return docs if docs else [LoadedDocument(text="[Empty PDF]", metadata={"source_file": filename, "format": "pdf"})]
        except Exception as e:
            return [LoadedDocument(text=f"[PDF Load Error: {e}]", metadata={"source_file": filename, "format": "pdf"})]
