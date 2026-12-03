from enum import Enum


class BaseEnum(str, Enum):
    """Base enum that behaves like a string in comparisons and formatting."""

    def __str__(self):
        return self.value


class Indexes(BaseEnum):
    """Logical names of index files."""

    TITLE = "title"
    DOCUMENTS = "documents"
    CHARACTERS = "characters"
    GENRES = "genres"
    DESCRIPTION = "description"
    AUTHOR = "author"
    STARS = "stars"


class IndexTypes(BaseEnum):
    """Suffixes for alternate index representations."""

    TIERED = "tiered"
    DOCUMENT_LENGTH = "document_length"
    METADATA = "metadata"
