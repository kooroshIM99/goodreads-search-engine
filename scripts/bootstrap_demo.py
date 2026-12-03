"""Build a small, synthetic book collection for a portable offline demo.

No Goodreads data is downloaded or redistributed by this script.
Run from the repository root after installing requirements.txt.
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nltk.stem.porter import PorterStemmer
from Logic.indexer.index import Index
from Logic.indexer.document_lengths_index import DocumentLengthsIndex

SAMPLES = [
    ("The Lunar Archive", "A scientist searches an abandoned lunar station for a missing archive and a silent robot.", ["Science Fiction", "Mystery"], ["Mira", "Robot"]),
    ("Harbor Signals", "A radio operator follows mysterious ocean signals to a forgotten harbor and a hidden island.", ["Mystery", "Adventure"], ["Nora", "Sailor"]),
    ("The Glass Orchard", "A gardener discovers a magical orchard where glass trees preserve lost memories.", ["Fantasy"], ["Gardener", "Mage"]),
    ("A Map of Small Towns", "A traveler visits quiet towns and learns stories about friendship and family.", ["Fiction", "Travel"], ["Traveler"]),
    ("Winter Circuit", "Two engineers build a resilient robot during a winter storm in a remote mountain laboratory.", ["Science Fiction"], ["Engineer", "Robot"]),
    ("The Missing Manuscript", "A librarian and a detective search an old library for a missing manuscript.", ["Mystery"], ["Librarian", "Detective"]),
    ("Across the Ember Sea", "A young navigator sails across a dangerous ocean to restore an island lighthouse.", ["Adventure", "Fantasy"], ["Navigator", "Captain"]),
    ("Quiet Mathematics", "An illustrated introduction to patterns, probability, logic, and mathematical puzzles.", ["Education", "Mathematics"], ["Teacher"]),
    ("The Last Green Roof", "Neighbors create a rooftop garden and rebuild their community after a difficult year.", ["Fiction"], ["Gardener", "Neighbors"]),
    ("Astronomy at Dawn", "A practical guide to observing planets, lunar craters, stars, and distant galaxies.", ["Science", "Astronomy"], ["Observer"]),
    ("The Clockmaker's River", "A clockmaker follows a river through a changing city to find a childhood friend.", ["Fantasy", "Fiction"], ["Clockmaker", "Friend"]),
    ("Forest Field Notes", "A naturalist documents forest trees, birds, seasons, and the ecology of small habitats.", ["Nature", "Science"], ["Naturalist"]),
]

def main() -> None:
    raw = [dict(id=i, title=title, author="Synthetic Demo", rating=4.0,
                description=description, genres=genres, characters=characters)
           for i, (title, description, genres, characters) in enumerate(SAMPLES, 1)]
    (ROOT / 'crawled.json').write_text(json.dumps(raw, indent=2))
    stemmer = PorterStemmer()
    stopwords = set((ROOT / 'Logic/stopwords.txt').read_text().split())
    def tokens(text: str) -> list[str]:
        return [stemmer.stem(t) for t in re.findall(r'[a-z]+', text.lower()) if t not in stopwords]
    processed = copy.deepcopy(raw)
    for book in processed:
        for field in ['title', 'author', 'description']:
            book[field] = tokens(book[field])
        for field in ['genres', 'characters']:
            book[field] = sorted({t for item in book[field] for t in tokens(item)})
    for name in ['preprocessed.json', 'preprocessed_deduplicated.json']:
        (ROOT / name).write_text(json.dumps(processed, indent=2))
    index = Index(processed)
    directory = ROOT / 'indexes'
    for name in index.index:
        index.store_index(str(directory), name)
    DocumentLengthsIndex(str(directory) + '/')
    print(f'Ready: {len(raw)} synthetic books. Run streamlit run UI/main.py from {ROOT.name}.')

if __name__ == '__main__':
    main()
