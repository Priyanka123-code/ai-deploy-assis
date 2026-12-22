import json

from app.rag.answer import generate_answer
from app.rag.retriever import RetrievedChunk

WRAPPED = ("2. In the \\Plugins\\SAP on Oracle\\x64 folder, find the VeeamPluginforSAPOracle-13.1.0.411-\n"
           "1.x86_64.rpm file. \n3. Upload the packages to the Oracle server.")


class FakeLLM:
    model_name = "fake"

    def __init__(self, quote):
        self._quote = quote

    def complete(self, system, user):
        return json.dumps({
            "found": True,
            "answer": "Find the package.",
            "citations": [{"chunk": 1, "quote": self._quote}],
        })


def chunk(text):
    return RetrievedChunk(
        score=0.9,
        text=text,
        source_reference="g.pdf p.7144",
        document_id="d",
        document_name="g.pdf",
        page_number=7144,
        section_heading="S",
        oem=None,
        product_name=None,
        product_version=None,
        operating_system=None,
        document_version=None,
        chunk_id="d:1",
    )


def test_a_quote_of_a_file_name_that_the_pdf_wrapped_is_still_verified():
    answer = generate_answer(
        "q?",
        [chunk(WRAPPED)],
        FakeLLM("find the VeeamPluginforSAPOracle-13.1.0.411-1.x86_64.rpm file"),
    )
    assert answer.found and answer.sources[0].quote_verified and answer.warning is None


def test_a_quote_that_is_not_in_the_chunk_is_still_rejected():
    answer = generate_answer(
        "q?",
        [chunk(WRAPPED)],
        FakeLLM("rpm -i VeeamPluginforSAPOracle-13.1.0.411-1.x86_64.rpm"),
    )
    assert not answer.found
