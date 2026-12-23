"""Search by meaning. Try it with: python -m app.search "your question" """

import sys

from app.gemini import embed_query
from app.store import Store


def search(question: str, limit: int = 5) -> list[dict]:
    return Store().search(embed_query(question), limit)


if __name__ == "__main__":
    for hit in search(" ".join(sys.argv[1:])):
        print(f"{hit['score']:.3f}  {hit['title']} > {hit['section']}\n       {hit['source_url']}")
