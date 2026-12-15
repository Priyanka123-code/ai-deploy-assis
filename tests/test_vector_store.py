import pytest
from qdrant_client import QdrantClient

from app.rag.vector_store import Point, VectorStore, VectorStoreError

A = "11111111-1111-1111-1111-111111111111"
B = "22222222-2222-2222-2222-222222222222"
C = "33333333-3333-3333-3333-333333333333"


@pytest.fixture
def store():
    return VectorStore(QdrantClient(":memory:"), "test_docs")


def points():
    return [
        Point(A, [1.0, 0.0, 0.0], {"document_id": "d1", "oem": "Veeam", "product_version": "13", "text": "alpha"}),
        Point(B, [0.9, 0.1, 0.0], {"document_id": "d1", "oem": "Veeam", "product_version": "12", "text": "beta"}),
        Point(C, [0.0, 1.0, 0.0], {"document_id": "d2", "oem": "Other", "product_version": "13", "text": "gamma"}),
    ]


def test_health_before_and_after_collection_exists(store):
    assert store.health()["collection_exists"] is False
    store.ensure_collection(3)
    store.upsert(points())
    health = store.health()
    assert health["collection_exists"] and health["points"] == 3 and health["vector_size"] == 3


def test_ensure_collection_is_repeatable_but_refuses_other_sizes(store):
    store.ensure_collection(3)
    store.ensure_collection(3)
    with pytest.raises(VectorStoreError, match="size 3.*size 5"):
        store.ensure_collection(5)


def test_upserting_the_same_ids_does_not_duplicate(store):
    store.ensure_collection(3)
    store.upsert(points())
    store.upsert(points())
    assert store.health()["points"] == 3


def test_search_ranks_by_similarity_and_limits_results(store):
    store.ensure_collection(3)
    store.upsert(points())
    hits = store.search([1.0, 0.0, 0.0], top_k=2)
    assert [h.payload["text"] for h in hits] == ["alpha", "beta"]
    assert hits[0].score >= hits[1].score


def test_search_filters_by_metadata(store):
    store.ensure_collection(3)
    store.upsert(points())
    only_other = store.search([1.0, 0.0, 0.0], filters={"oem": "Other"})
    assert [h.payload["text"] for h in only_other] == ["gamma"]
    v13 = store.search([1.0, 0.0, 0.0], filters={"oem": "Veeam", "product_version": "13"})
    assert [h.payload["text"] for h in v13] == ["alpha"]
    assert store.search([1.0, 0.0, 0.0], filters={"oem": "Nobody"}) == []


def test_search_ignores_empty_filters_rejects_unknown_ones_and_applies_min_score(store):
    store.ensure_collection(3)
    store.upsert(points())
    assert len(store.search([1.0, 0.0, 0.0], filters={"oem": ""}, top_k=10)) == 3
    with pytest.raises(ValueError):
        store.search([1.0, 0.0, 0.0], filters={"text": "alpha"})
    strong = store.search([1.0, 0.0, 0.0], min_score=0.9, top_k=10)
    assert [h.payload["text"] for h in strong] == ["alpha", "beta"]


def test_search_on_missing_collection_returns_nothing(store):
    assert store.search([1.0, 0.0, 0.0]) == []


def test_delete_document_removes_only_that_document(store):
    store.ensure_collection(3)
    store.upsert(points())
    assert store.delete_document("d1") == 2
    assert store.health()["points"] == 1
    assert store.delete_document("d1") == 0


def test_delete_on_missing_collection_is_zero(store):
    assert store.delete_document("d1") == 0


def test_database_failures_become_vector_store_errors():
    class Broken:
        def collection_exists(self, *a, **k):
            raise RuntimeError("boom with secret details")

    with pytest.raises(VectorStoreError) as err:
        VectorStore(Broken(), "x").health()
    assert "RuntimeError" in str(err.value) and "secret" not in str(err.value)