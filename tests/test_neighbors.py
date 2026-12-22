import uuid

import pytest
from qdrant_client import QdrantClient

from app.rag.embeddings import HashingEmbedder
from app.rag.metadata import chunk_point_id
from app.rag.retriever import Retriever
from app.rag.vector_store import Point, VectorStore

DOC = uuid.uuid4()
OTHER = uuid.uuid4()


PROFILE = "fixed|test|2|none"


class FixedEmbedder(HashingEmbedder):
    """Every query points the same way, so the test decides which chunk is the hit by its vector."""

    def __init__(self):
        super().__init__()
        self.profile = PROFILE

    def embed_query(self, text):
        return [1.0, 0.0]


def point(doc, index, vector, platform="VMware vSphere", page=None):
    return Point(chunk_point_id(doc, index), vector,
                 {"document_id": str(doc), "chunk_index": index, "chunk_id": f"{doc}:{index}", "text": f"c{index}",
                  "page_number": page or index, "platform": platform, "embedding_profile": PROFILE, "source_reference": f"g.pdf p.{index}"})


@pytest.fixture
def store():
    s = VectorStore(QdrantClient(":memory:"), "neighbors")
    s.ensure_collection(2)
    # chunk 5 is the best hit; 4 and 6 are weak (they only exist to be fetched by id)
    s.upsert([point(DOC, 4, [0.0, 1.0]), point(DOC, 5, [1.0, 0.0]), point(DOC, 6, [0.0, 1.0]),
              point(DOC, 7, [0.0, 1.0], platform="Microsoft Hyper-V"), point(DOC, 8, [0.0, 1.0]),
              point(DOC, 1, [0.5, 0.5]), point(DOC, 20, [0.4, 0.6]), point(DOC, 30, [0.3, 0.7]), point(DOC, 40, [0.2, 0.8]),
              point(OTHER, 6, [0.0, 1.0])])
    return s


def texts(chunks):
    return [c.text for c in chunks]


def test_a_hit_comes_with_the_chunks_next_to_it_in_document_order(store):
    r = Retriever(store, FixedEmbedder(), top_k=1, neighbors=1)
    chunks = r.retrieve("q")
    assert texts(chunks) == ["c4", "c5", "c6"]
    assert [c.is_neighbor for c in chunks] == [True, False, True]
    assert chunks[0].score == chunks[1].score  # a neighbour keeps its hit's score
    assert all(c.document_id == str(DOC) for c in chunks)  # same document only (OTHER also has a chunk 6)


def test_width_zero_and_the_default_change_nothing(store):
    assert texts(Retriever(store, FixedEmbedder(), top_k=1).retrieve("q")) == ["c5"]
    assert texts(Retriever(store, FixedEmbedder(), top_k=1, neighbors=3).retrieve("q", neighbors=0)) == ["c5"]


def test_a_neighbour_that_is_also_a_hit_appears_once_in_its_own_place(store):
    chunks = Retriever(store, FixedEmbedder(), top_k=3, neighbors=1).retrieve("q")
    assert texts(chunks).count("c4") <= 1 and len(texts(chunks)) == len(set(texts(chunks)))


def test_neighbours_must_pass_the_same_platform_filter(store):
    r = Retriever(store, FixedEmbedder(), top_k=1, neighbors=2)
    chunks = r.retrieve("q", filters={"platform": "VMware vSphere"})
    assert "c7" not in texts(chunks)  # chunk 7 is Hyper-V
    assert {"c4", "c5", "c6"} <= set(texts(chunks))


def test_only_the_best_few_hits_are_widened(store):
    chunks = Retriever(store, FixedEmbedder(), top_k=5, neighbors=1).retrieve("q")
    hits = [c for c in chunks if not c.is_neighbor]
    assert len(hits) == 5
    assert sum(c.is_neighbor for c in chunks) <= 6  # 3 widened hits x 2 sides at most