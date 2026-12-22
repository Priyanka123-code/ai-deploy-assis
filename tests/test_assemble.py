from app.rag.answer import assemble_chunks
from app.rag.retriever import RetrievedChunk


def chunk(index, page, score, text=None):
    return RetrievedChunk(score=score, text=text or f"text number {index} " + "x" * 100, source_reference=f"g.pdf p.{page}",
                          document_id="d", document_name="g.pdf", page_number=page, section_heading="S", oem=None,
                          product_name=None, product_version=None, operating_system=None, document_version=None,
                          chunk_id=f"d:{index}")


def test_when_the_limit_is_hit_the_least_relevant_chunks_are_left_out_not_the_last_pages():
    chunks = [chunk(1, 10, 0.95), chunk(2, 500, 0.90), chunk(3, 20, 0.50)]  # the best hit is on the highest page
    cost = len(chunks[0].text) + len(chunks[0].source_reference) + 80
    selected, excluded = assemble_chunks(chunks, max_context_chars=cost * 2 + 5)
    assert [c.chunk_id for c in excluded] == ["d:3"]
    assert [c.page_number for c in selected] == [10, 500]  # kept chunks are in page order


def test_duplicates_are_removed_and_kept_chunks_follow_the_document_order():
    chunks = [chunk(2, 7, 0.9), chunk(1, 7, 0.8), chunk(5, 9, 0.7, text="same words"), chunk(6, 12, 0.6, text="same  words")]
    selected, excluded = assemble_chunks(chunks)
    assert [c.chunk_id for c in selected] == ["d:1", "d:2", "d:5"] and excluded == []