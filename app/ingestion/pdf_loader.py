class PDFLoader:
    """
    Loads PDFs, extracts text + metadata (page numbers, filenames).
    """

    def __init__(self):
        pass

    def load_pdf(self, pdf_path: str) -> list:
        """
        Extract text from PDF and return:
        [
            {"page": 1, "text": "...", "filename": "x.pdf"},
            ...
        ]
        """
        # TODO: Implement PyPDF2/pdfminer logic
        return []
