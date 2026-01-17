import uuid

class Chunker:
    """
    Creates overlapping chunks from cleaned PDF pages.
    """

    def __init__(self, size: int, overlap: int):
        self.size = size
        self.overlap = overlap
        print(f"[DEBUG] Chunker generated with size: {size} and overlap: {overlap}")

    def chunk(self, pages: list) -> list:
        """
        pages = [ {filename, page, text}, ... ]
        returns chunks = [{chunk_id, filename, page, text}]
        """
        chunks = []
        print(f"[DEBUG] processing {len(pages)} pages for chunking")
        for page_dict in pages:
            text = page_dict["text"]
            filename = page_dict["filename"]
            page = page_dict["page"]

            words = text.split()
            start = 0

            while start < len(words):
                end = start + self.size
                chunk_words = words[start:end]

                chunk_text = " ".join(chunk_words)

                chunks.append({
                    "chunk_id": str(uuid.uuid4()),
                    "filename": filename,
                    "page": page,
                    "text": chunk_text
                })

                start += self.size - self.overlap
        print(f"[DEBUG] processing complete")
        return chunks
