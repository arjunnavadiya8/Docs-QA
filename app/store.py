"""Qdrant access over its REST API.

The official Python package is not used because it always loads gRPC, a native
library that Windows Application Control can block.
"""

import httpx

from app.config import settings


class StoreError(Exception):
    """The vector database is unreachable or rejected a request."""

    def __init__(self, message: str, kind: str = "error"):
        super().__init__(message)
        self.kind = kind  # "not_indexed" or "error"


class Store:
    def __init__(self, collection: str | None = None):
        self.name = collection or settings.collection
        headers = {}
        key = settings.qdrant_api_key.get_secret_value()
        if key:
            headers["api-key"] = key
        self.client = httpx.Client(base_url=settings.qdrant_url, headers=headers, timeout=15)

    def _request(self, method: str, path: str, body: dict | None = None):
        try:
            response = self.client.request(method, f"/collections/{self.name}{path}", json=body)
            response.raise_for_status()
            return response.json()["result"]
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            kind = "not_indexed" if exc.response.status_code == 404 else "error"
            raise StoreError(f"Qdrant HTTP {exc.response.status_code}: {detail}", kind) from exc
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise StoreError(f"Qdrant request failed: {type(exc).__name__}") from exc

    def ensure_collection(self) -> None:
        if not self._request("GET", "/exists")["exists"]:
            size = settings.embedding_dimensions
            self._request("PUT", "", {"vectors": {"dense": {"size": size, "distance": "Cosine"}}})

    def drop(self) -> None:
        self._request("DELETE", "")

    def payloads(self) -> dict[str, dict]:
        """Every stored chunk's payload, by ID."""
        found: dict[str, dict] = {}
        offset = None
        while True:
            body = {"limit": 500, "with_payload": True, "with_vector": False}
            if offset:
                body["offset"] = offset
            page = self._request("POST", "/points/scroll", body)
            found.update({point["id"]: point["payload"] for point in page["points"]})
            offset = page.get("next_page_offset")
            if not offset:
                return found

    def upsert(self, points: list[dict]) -> None:
        self._request("PUT", "/points?wait=true", {"points": points})

    def replace_payload(self, chunk_id: str, payload: dict) -> None:
        self._request("PUT", "/points/payload?wait=true", {"payload": payload, "points": [chunk_id]})

    def delete(self, ids: list[str]) -> None:
        self._request("POST", "/points/delete?wait=true", {"points": ids})

    def count(self) -> int:
        return self._request("POST", "/points/count", {"exact": True})["count"]

    def search(self, vector: list[float], limit: int) -> list[dict]:
        """The closest chunks by meaning, best first. Score runs from -1 to 1."""
        body = {"query": vector, "using": "dense", "limit": limit, "with_payload": True}
        points = self._request("POST", "/points/query", body)["points"]
        if not points:
            raise StoreError("the collection is empty", "not_indexed")
        return [point["payload"] | {"score": point["score"]} for point in points]
