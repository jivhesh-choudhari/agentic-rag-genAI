import os
from PyPDF2 import PdfReader

class PDFLoader:
    """
    Loads PDFs and extracts page-wise text + metadata.
    """

    def load(self, pdf_path: str) -> list:
        """
        Returns list of {filename, page, text}.
        """
        reader = PdfReader(pdf_path)
        pages = []

        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            pages.append({
                "filename": os.path.basename(pdf_path),
                "page": i + 1,
                "text": text
            })

        return pages
