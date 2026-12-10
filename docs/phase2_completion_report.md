\# Phase 2 completion report: Document intelligence



Date: 2026-12-09

Project: AI Deployment \& Configuration Assistant



\## 1. Implemented



\- SOW upload endpoint, POST /documents (PDF, DOCX, XLSX): extension, size and file-content checks, generated file names, SHA-256 hash

\- Text extraction: PyMuPDF (PDF, with page markers), python-docx (paragraphs and tables), openpyxl (sheets)

\- Scanned-PDF detection (needs\_ocr flag); OCR itself is not implemented

\- PostgreSQL tables documents and sow\_analyses, created through Alembic migrations

\- LLM interface with a Gemini adapter; provider, key and model are settings in .env

\- SOW analyzer: SOW text to structured tasks, validated with Pydantic

&#x20; - rejects output that does not match the schema, unknown or circular task dependencies

&#x20; - checks each task's source quote against the SOW text in code (quote\_verified)

&#x20; - treats SOW text as data inside <sow> tags

\- Endpoints: POST /documents/{id}/analyze, GET /documents/{id}/analysis, GET /documents/{id}/analysis/summary

\- Summary: suggested task order, tasks needing engineer check, tasks needing customer approval, missing information



\## 2. Verified (executed, result seen)



| Check | Result |

|---|---|

| pytest (documents, analysis, summary, health) | \[ ] \_\_ passed on my machine |

| Alembic: documents and sow\_analyses tables | alembic current shows head on my machine: \[ ] |

| Upload of a sample DOCX through /docs | 201, 5668 characters extracted, needs\_ocr false (seen) |

| Live Gemini analysis of the sample SOW | Reported as working by the engineer; output not reviewed by the assistant: \[ ] |

| Summary endpoint on the live analysis | \[ ] |



\## 3. Pending / not verified



\- Real SOWs: only a fictional sample has been analysed. Accuracy on real, longer SOWs is unknown.

\- XLSX and PDF uploads were tested only with generated files in automated tests, not with real customer files.

\- OCR for scanned PDFs is not built.

\- No retry when the LLM returns an invalid reply; the request fails with 502.

\- Documents longer than 60,000 characters are rejected (chunking comes with Phase 3).

\- No authentication; any caller of the API can upload and analyse (Phase 9).

\- Windows backup server requirements, ports and compatibility from Phase 1 are still pending.



\## 4. Assumptions



\- Gemini (model set in .env) is the LLM for now; the interface allows changing it.

\- Free-tier LLM terms: only fictional or sample documents are sent. Real customer data needs a confirmed provider policy first.

\- Documents are stored on local disk under storage/, which is excluded from Git.

\- One analysis per run; every run is kept, the latest is shown.



\## 5. Deferred to later phases



| Phase | Item |

|---|---|

| 3 | Chunking, Mistral embeddings, Qdrant, LangChain RAG, long-document handling |

| 4 | Deployment planning and installation procedures with sources |

| 5 | Prerequisite and validation engines |

| 6 | Script generation |

| 7 | Approvals, execution, audit |

| 8 | Reports |

| 9 | Docker, authentication and RBAC, monitoring |

| Later | Streamlit review screen, OCR |



\## 6. Readiness for Phase 3



Ready when section 2 has no empty \[ ] marks, and the analyzer has been tried on at least one more SOW-style document with different wording. Phase 3 needs: extracted text of Veeam manuals (the document inventory), a Mistral API key and a Qdrant instance.

