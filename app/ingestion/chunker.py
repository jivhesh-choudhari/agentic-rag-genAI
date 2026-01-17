class Chunker:
    """
    Splits cleaned text into chunks with overlap.
    """

    def __init__(self, chunk_size: int, overlap: int):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, pages: list) -> list:
        """
        Input: list of {page, text, filename}
        Output: list of chunks with metadata:
        [
            {"chunk_id": "...", "text": "...", "page": 2, "filename": "x.pdf"},
        ]
        """
        # TODO: Implement chunking
        return []
