import re
class TextCleaner:
    """
    Cleans extracted PDF text.
    """

    def clean(self, text: str) -> str:
        text = text.replace("\n", " ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()
