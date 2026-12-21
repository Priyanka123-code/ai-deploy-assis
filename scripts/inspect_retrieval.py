
import json
from pathlib import Path

from app.core.config import get_settings
from app.rag.embeddings import get_embedder
from app.rag.retriever import Retriever
from app.rag.vector_store import get_store


QUESTIONS = [
    {
        "id": "Q09",
        "question": "How do you disable the parent backup job when stopping transaction log backup jobs?",
        "platform": "VMware vSphere",
        "expected_pages": [2250],
    },
    {
        "id": "Q12",
        "question": "How does replication work in Microsoft Hyper-V?",
        "platform": "Microsoft Hyper-V",
        "expected_pages": [3047],
    },
    {
        "id": "Q13",
        "question": "How does disk restore work in Microsoft Azure?",
        "platform": "Microsoft Azure",
        "expected_pages": [3485],
    },
    {
        "id": "Q15",
        "question": "How do you install the Veeam plug-in for SAP on Oracle?",
        "platform": "Databases and Enterprise Applications",
        "expected_pages": [7143],
    },
]


def main():
    settings = get_settings()
    store = get_store()
    embedder = get_embedder()

    retriever = Retriever(
        store,
        embedder,
        top_k=20,
        min_score=0.0,
    )

    output = []

    for case in QUESTIONS:
        print("\n" + "=" * 90)
        print(f"{case['id']} | {case['question']}")
        print(f"Platform filter: {case['platform']}")
        print(f"Expected pages: {case['expected_pages']}")
        print("=" * 90)

        chunks = retriever.retrieve(
            case["question"],
            filters={"platform": case["platform"]},
            top_k=20,
            min_score=0.0,
        )

        case_result = {
            **case,
            "retrieved_chunks": [],
        }

        if not chunks:
            print("No chunks retrieved.")
        
        for rank, chunk in enumerate(chunks, start=1):
            data = chunk.to_dict()

            print(f"\nRANK: {rank}")
            print(f"SCORE: {chunk.score}")
            print(f"PAGE: {chunk.page_number}")
            print(f"SECTION: {chunk.section_heading}")
            print(f"DOCUMENT: {chunk.document_name}")
            print(f"CHUNK ID: {chunk.chunk_id}")
            print("-" * 70)
            print(chunk.text[:2500])

            case_result["retrieved_chunks"].append(data)

        output.append(case_result)

    output_path = Path("evaluation/retrieved_chunk_inspection.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nInspection completed.")
    print(f"Saved output: {output_path.resolve()}")


if __name__ == "__main__":
    main()
