from app.rag.retriever import RetrievedChunk
from app.rag.show_context import describe


def chunk(index, page, text, neighbor=False):
    return RetrievedChunk(score=0.9, text=text, source_reference=f"g.pdf p.{page}", document_id="d", document_name="g.pdf",
                          page_number=page, section_heading="S", oem=None, product_name=None, product_version=None,
                          operating_system=None, document_version=None, chunk_id=f"d:{index}", is_neighbor=neighbor)


def test_it_lists_what_would_be_sent_and_marks_neighbours():
    chunks = [chunk(31, 7145, "rpm -i package.rpm", neighbor=True), chunk(29, 7144, "Consider the following"),
              chunk(99, 8000, "Consider the following")]  # an exact duplicate is not sent twice
    out = describe("how to install?", chunks)
    assert "retrieved=3  sent_to_model=2" in out and "neighbor" in out and "hit" in out
    assert out.index("7144") < out.index("7145")  # page order
    assert "<context>" not in out and "<context>" in describe("q", chunks, full=True)