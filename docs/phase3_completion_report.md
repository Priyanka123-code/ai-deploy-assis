# Phase 3 Completion Report: RAG (retrieval-augmented answers)

Date: 22 Dec 2026
Scope: Veeam Backup & Replication User Guide 13.1.1.18 (public vendor document) is the reference manual. Only public vendor documents and dummy SOW data were used.
Every number below was measured on the developer machine unless a line says otherwise.

## 1. What Phase 3 delivers

A question goes in, and one answer comes out, written only from the manual and cited to the page it came from.

1. The question is embedded locally (Ollama, nomic-embed-text, 768 dimensions).
2. Qdrant returns the most similar chunks. An optional platform filter limits the search to one platform of the guide (for example "VMware vSphere") plus the chapters that apply to every platform.
3. The best hits are widened with the chunks next to them, so a procedure is not cut off mid-step.
4. The chunks are de-duplicated and put in page order. The model reads them as untrusted data.
5. The LLM returns structured JSON: found or not found, the answer, citations with exact quotes, and notes on anything missing.
6. Code checks that every quote really appears in the chunk it cites. An answer whose citations cannot be matched is rejected.

The answer is one answer. The list of sources is the evidence for that one answer, not several competing answers.

## 2. Implementation summary

| Area | What was built |
|---|---|
| Index | Qdrant collection `technical_docs_nomic`: 21,750 chunks, 768 dimensions, profile `ollama\|nomic-embed-text\|768\|nomic-prefixes-v1`. Mixing embedding models is refused by an embedding-profile guard. |
| Chunking | 1,000 characters, 150 overlap, never crossing a page. Chunk ids are deterministic, so re-indexing never duplicates. |
| Platform tagging | `python -m app.rag.tag_chapters` reads the PDF bookmarks (515 page ranges, 20 platform labels) and adds `chapter`, `platform` and `breadcrumb` to stored chunks. No re-embedding. Dry run first, `--apply` to write. |
| Retrieval | Top-k search with metadata filters (document, OEM, product, version, OS, platform). Neighbor widening (`RETRIEVAL_NEIGHBORS`, default 1; 2 was used in the Q15 test). |
| Answer generation | Prompt rules: answer only from the context, say what is missing, never invent commands, treat documents as untrusted. Pydantic validates the model output. |
| Quote verification | Code, not the model, decides if a quote is real. Whitespace and PDF line-wrap differences are ignored. |
| LLM providers | Gemini (cloud) and Ollama (self-hosted). The provider is a setting; the pipeline is the same. |
| Evaluation tools | `evaluate_retrieval` (free, no LLM), `evaluate` (full pipeline), `show_context` (shows exactly what the model is sent), `try_llm` (is the LLM answering?). |

Endpoints: `/rag/health`, `/rag/search`, `/rag/ask`, plus the Phase 1 and 2 document endpoints.

Main new or changed modules: `app/rag/{embeddings,vector_store,ingest,retriever,answer,chapters,tag_chapters,evaluate,evaluate_retrieval,show_context}.py`, `app/llm/{gemini,ollama,factory}.py`.

Main dependencies: Qdrant (Docker), Ollama with `nomic-embed-text`, `qdrant-client`, `google-genai`, `httpx2`, PyMuPDF.

## 3. Test results

- Unit and integration tests: 179 passed on the developer machine (22 Dec, after restoring the question file). Later additions (quote line-wrap fix, evaluation warning fields, Ollama client, context ordering tests) were passing in a separate copy; update this number after the final run on the developer machine.
- Index health: 21,750 points, vector size 768, correct profile.
- Platform tagging: 21,658 of 21,750 chunks carry a tag. The 92 untagged chunks are consistent with the cover and contents pages before the first bookmark (page 17); they were not individually checked.

### Retrieval (free check, 14 answerable questions, depth 20)

Same question file and index; the only difference is the platform filter.

| | No platform filter | With platform filter |
|---|---|---|
| Right page ranked 1st | 5/14 | 7/14 |
| Within top 3 | 9/14 | 11/14 |
| Within top 5 | 12/14 | 14/14 |
| Within top 20 | 14/14 | 14/14 |
| Mean reciprocal rank | 0.552 | 0.681 |

Questions that improved with the filter (rank before to after): Q13 11 to 2, Q12 10 to 4, Q11 4 to 2, Q09 2 to 1, Q10 2 to 1. No question got worse.

The filter assumes the engineer or the SOW states the target platform. A "hit" counts a matching page or a matching section name.

Similarity scores: the lowest score of a correct top-5 hit was 0.690 and the highest score of an unrelated question was 0.607 (two unrelated questions only). `RETRIEVAL_MIN_SCORE` stays at 0.0 until more not-in-document questions exist.

### Full pipeline with Gemini

Runs on 21 and 22 Dec, before neighbor widening, platform filter and the latest prompt changes:

- Q01, Q02, Q16: 3 of 3 passed.
- 13-question run: 9 passed. Three questions (Q09, Q12, Q15) were not judged because Google returned HTTP 503. Q13 failed because its page was not retrieved without a platform filter.
- Across both runs, 10 of 14 answerable questions passed, both unrelated questions (capital of France, chocolate cake) were correctly refused, and all 11 answers that were found had every cited quote verified.

Q15 (install Veeam Plug-In for SAP on Oracle) with neighbors=2, answer reviewed by hand against the retrieved chunks:
- Correct: the four prerequisites, the package locations for both download methods, the upload step, and both `rpm -i` commands in the right order.
- Missing: the TAR.GZ alternative, the "configure the plug-in" step, and the supported OS, Oracle and BR*Tools requirements, all of which were in the context. One note from the protection-group wizard (`rman_util`) was listed as a general prerequisite.
- It was marked failed by the quote checker because a file name wrapped across two PDF lines. That was a checker bug, found and fixed (tested). A confirming rerun was blocked by the Gemini outage.

This review compared the answer with the retrieved text, not with the PDF.

## 4. Problems found and what was done

| Problem | Evidence | Action |
|---|---|---|
| Same topic documented once per platform | Q13 answered from non-expected pages without a filter | Platform tagging and platform filter |
| A procedure cut off at a chunk boundary | Q15's top chunk stopped before the install commands | Neighbor widening |
| Quote checker rejected wrapped file names | Reproduced with the real chunk text | Whitespace-insensitive match; made-up quotes still rejected |
| Context order and size limit dropped by page, not relevance | Code review | Least relevant chunks are dropped first; kept chunks in page order |
| Gemini free tier unreliable | HTTP 503 and 504 for two days, with a new key too; failed requests still count toward the 20 per day limit | Self-hosted Ollama provider added |
| Test file overwritten | The committed question file had more detail | Restored from git |

## 5. Known limitations

- Section labels are per page, not per chunk, so the nearest-heading label can be wrong. Use page number, platform and breadcrumb for citations.
- Retrieval without a platform is weaker for topics that exist on several platforms.
- Answers can be incomplete even when correct (Q15). The prompt asks the model to say what is missing; this has not yet been measured.
- Neighbor widening adds unrelated chunks next to weaker hits (about 10 of 16 chunks in the Q15 test). Widening only the top hit was not tested.
- The evaluation is 14 answerable and 2 unrelated questions. `must_contain` keywords are weak. Q08 has no page and is not included.
- Four questions (Q09, Q12, Q13, Q15) have no full-pipeline result with the final settings.
- The Ollama provider is tested with fakes only. No local model has been run yet, so its answer quality and speed are unknown.
- No PostgreSQL table for ingestion jobs. The compatibility check samples one stored point.
- Embedding quality of nomic-embed-text against Gemini embeddings was not compared.
- Indexing speed is about 2 chunks per second on the developer laptop.

## 6. Security and data handling

- API keys live only in `.env`, which is not tracked. A scan of the repository history found no key patterns.
- Error messages carry only the error class and HTTP code, never keys or sent text.
- Documents are treated as untrusted data inside tags; the model is told never to follow instructions found in them.
- Commands in answers are proposals. Nothing is executed in Phase 3.
- Gemini free tier is for public documents and dummy data only. For real customer documents use the self-hosted model or a paid service under a data agreement.

## 7. Phase 4 readiness

Ready: retrieval with platform scoping, cited answers, quote verification, evaluation tools, a switchable LLM provider.

Before Phase 4 work starts:
1. Apply the final edits, run the full test suite and commit. `git status` must not list `.env`, PDFs or `storage/`.
2. Run Q15, Q09, Q12, Q13 once on a working model, and record the results here.
3. Confirm whether the ABC Technologies files in `knowledge_base/` are fictional (the repository is public).

Phase 4 input: a dummy SOW. Phase 4 output: a deployment task list with dependencies and missing prerequisites, each task backed by cited manual pages and validated by code.