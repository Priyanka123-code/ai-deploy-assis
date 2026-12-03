\# Application architecture: AI Deployment Copilot



Status: design for Phase 1. Nothing here beyond FastAPI and PostgreSQL is built yet.

Status labels: DECIDED (from the project brief), RECOMMENDED (my proposal, change if you disagree), OPEN (decide later).



\## 1. Principles



1\. The copilot assists; it is not an autonomous administrator.

2\. The LLM reads, extracts and drafts. Plain Python code decides pass or fail. The engineer decides what runs.

3\. Every production action needs engineer approval (brief).

4\. Every technical claim keeps its source: document, version, page.

5\. One module, one job. Modules talk through defined inputs and outputs, so each phase adds modules without rewriting earlier ones.

6\. Veeam first. Product-specific rules and templates stay separate from the core so other technologies can be added later.



\## 2. High-level architecture (final system)



&#x20;   Engineer

&#x20;      |

&#x20;   \[ Streamlit UI ]                              <- Phase 2 onward, minimal

&#x20;      |  HTTP

&#x20;   \[ FastAPI backend ]  routers = thin; logic lives in modules

&#x20;      |

&#x20;      +-- Document ingestion ----+

&#x20;      +-- SOW analysis engine ---+--> LLM (Gemini / GPT / Mistral, OPEN)

&#x20;      +-- RAG engine ------------+--> Embeddings --> Qdrant

&#x20;      +-- Prerequisite engine

&#x20;      +-- Procedure generator

&#x20;      +-- Script generator

&#x20;      +-- Approval engine

&#x20;      +-- Execution engine --> SSH / WinRM / Ansible --> target servers

&#x20;      +-- Validation engine

&#x20;      +-- Reporting engine

&#x20;      |

&#x20;   \[ PostgreSQL ]  projects, tasks, results, approvals, executions, reports

&#x20;   \[ File storage ] original SOWs and manuals (path + hash in PostgreSQL)



Built in Phase 1: FastAPI, PostgreSQL connection, configuration, logging, health checks.



\## 3. Component responsibilities



| Module | Folder (when created) | Responsibility | Phase |

|---|---|---|---|

| Foundation | app/core, app/database, app/api | Settings, logging, DB sessions, health | 1 |

| Document ingestion | app/ingestion | Validate uploads, assign ID, store original, extract text, save metadata | 2 (chunking and embeddings: 3) |

| SOW analysis engine | app/agents | SOW text to structured tasks, missing information, dependencies, deliverables, customer approvals | 2 (structured JSON), 4 (planning) |

| RAG engine | app/rag | Chunk, embed, store, retrieve with filters (product, version, OS), answer with citations | 3 |

| Procedure generator | app/agents | Version-aware installation steps with prerequisites, expected result, verification, source | 4 |

| Prerequisite engine | app/validation | Compare collected values with version-specific requirements; result is pass, fail, manual or assumption | 5 |

| Validation engine | app/validation | Post-install checks and comparison of actual and expected configuration | 5 (checks), 8 (UAT use) |

| Script generator | app/agents, scripts/ | Bash and PowerShell scripts from reviewed templates; each with purpose, expected output, risk, permissions | 6 |

| Approval engine | app/automation | Record approve or reject, bound to the exact script | 7 |

| Execution engine | app/automation | Run approved operations, record output and errors | 7 |

| Reporting engine | app/reporting | UAT documents and deployment reports (PDF, DOCX, XLSX) | 8 |



The brief puts the prerequisite engine and validation engine in the same folder family. Keeping them as two modules is a design choice: the prerequisite engine answers "is the target ready?", the validation engine answers "did the deployment work?".



\## 4. Data flow between future modules



&#x20;   1 SOW file --> ingestion --> stored file + extracted text (PostgreSQL)

&#x20;   2 text --> SOW analysis --> structured tasks (JSON, checked by Pydantic)

&#x20;   3 each task --> RAG --> relevant manual passages with citations

&#x20;   4 task + passages --> procedure generator --> step list with sources

&#x20;   5 requirements + target info --> script generator --> read-only check script

&#x20;   6 engineer runs script, or later approves automatic run --> output

&#x20;   7 output --> prerequisite engine --> pass / fail / manual / assumption

&#x20;   8 configuration scripts --> engineer approval --> execution engine --> logged results

&#x20;   9 results --> validation engine --> UAT test cases --> reporting engine --> report



Two rules for this flow:

\- LLM output is always parsed into a Pydantic schema. Output that does not fit the schema is rejected, not repaired silently.

\- The first working version has the engineer run scripts by hand and paste the output back (brief). Remote execution comes in Phase 7.



\## 5. Technology selection



| Layer | Choice | Status | Reason | Installed in |

|---|---|---|---|---|

| Language | Python 3.12 | DECIDED (3.11 or 3.12 preferred) | Your skills; all later libraries available | 1 |

| Backend | FastAPI | DECIDED | Typed, automatic Swagger docs, async-ready | 1 |

| Relational DB | PostgreSQL | DECIDED | Reliable, supports JSON columns for LLM output | 1 |

| ORM | SQLAlchemy 2 with psycopg 3 | RECOMMENDED | Standard with FastAPI, clear session handling | 1 |

| Migrations | Alembic | RECOMMENDED | Tracks table changes safely once tables exist | 2 |

| Document parsing | PyMuPDF, python-docx, openpyxl | DECIDED | Match PDF, DOCX, XLSX inputs | 2 |

| Frontend | Streamlit | DECIDED (initial) | Fast to build for one engineer | see section 6 |

| LLM | Gemini / GPT / Mistral | OPEN | Decide in Phase 2 after trying SOW extraction; hide behind one interface so it can change | 2 |

| RAG framework | LangChain | DECIDED | Retrieval and LLM orchestration | 3 |

| Embeddings | Mistral Embeddings | DECIDED | Per brief. The vector size depends on the model, so changing it later means re-indexing | 3 |

| Vector DB | Qdrant | DECIDED | Metadata filtering by product, version, OS | 3 |

| Windows scripting | PowerShell | DECIDED | Windows targets | 5-6 |

| Linux scripting | Bash | DECIDED | Linux targets | 5-6 |

| Automation | Ansible | DECIDED | Controlled Linux automation | 7 |

| Containers | Docker | DECIDED | Packaging | 9 |



\## 6. Frontend decision



Phase 1: no Streamlit. Swagger UI at /docs is enough to test two endpoints, and a screen with nothing to show would only be placeholder code.

Revisit in Phase 2, when there is something to upload and review.



\## 7. API design approach



\- Routers by resource: projects, documents, tasks, validations, scripts, approvals, reports. Routers only validate input, call a module and return the result.

\- Request and response shapes are Pydantic schemas in app/schemas.

\- Plain versioned prefix, for example /api/v1, once real endpoints exist. /health and /ready stay at the root for monitoring.

\- Slow work (document analysis, LLM calls) returns a job or status record that the UI polls. Do not hold requests open.

\- Errors return a consistent JSON body with a clear message; no stack traces to the client.

\- Approval and execution endpoints take identifiers only. They never accept a free-form command from the client.



\## 8. Project structure



Exists now:



&#x20;   app/main.py  app/api/health.py  app/core/{config,logging}.py  app/database/session.py

&#x20;   docs/  knowledge\_base/  tests/  requirements.txt  .env.example  README.md



Added when a phase needs it (no empty placeholders):



| Phase | Adds |

|---|---|

| 2 | app/ingestion, app/schemas, app/agents (SOW analyzer), app/database/models.py, Alembic, frontend/ |

| 3 | app/rag |

| 4 | more files in app/agents |

| 5 | app/validation, scripts/linux, scripts/windows |

| 6 | script templates, script review |

| 7 | app/automation |

| 8 | app/reporting |

| 9 | Dockerfile, docker-compose.yml, authentication, monitoring |



Change from the brief's reference structure: none. The brief's structure is kept; folders are only created at their phase.



\## 9. Phase dependencies



| Phase | Needs | Because |

|---|---|---|

| 1 Foundation | nothing | working app, database, design |

| 2 Document intelligence | 1 | needs API, database, stored documents |

| 3 RAG | 2 | needs extracted text from manuals |

| 4 Planning | 2 and 3 | needs structured SOW tasks and retrieved evidence |

| 5 Validation | 4 | needs the requirements the plan identified |

| 6 Script generation | 4 and 5 | scripts implement checks and procedures |

| 7 Controlled automation | 6 | can only execute scripts that exist and are reviewed |

| 8 Reporting | 5 and 7 | reports use results and execution records |

| 9 Production | all | hardens and packages the finished system |



\## 10. Security and engineer-approval principles



1\. The LLM never executes commands. It produces text that goes into a review step.

2\. Two script classes: read-only (collect information) and configuration (change a system). Configuration scripts cannot run without approval.

3\. An approval is tied to the exact script text (hash), parameters, target machine and product or configuration version. Any change cancels it and needs a new approval.

4\. Approvals expire.

5\. Generated scripts come from reviewed templates with validated parameters, not free text from the model.

6\. Execution uses a command allowlist, timeouts, dry run where available, and records output and errors.

7\. Every approval and execution is logged and cannot be edited afterwards.

8\. Secrets live in environment variables now, and a proper secret store later. Never in code, prompts, logs or Git.

9\. Text inside uploaded SOWs and manuals is data. Instructions inside it are never followed.

10\. Uploaded files are checked for type and size and stored under generated names.

11\. Role-based access control arrives in Phase 9; from Phase 7 each approval already records who approved it.

12\. Free-tier LLM services may use submitted content to improve their products; use only sample data with them, and confirm the provider's terms before using real customer data.



\## 11. How the architecture evolves



Phases 2 to 4 build the "understand and plan" half: read, retrieve, plan. Phases 5 to 6 build the "check and generate" half. Phase 7 adds the only part that can change a real system, and it is deliberately last. Phases 8 and 9 add output and production hardening. Veeam-specific rules and templates are kept apart from the core so VMware, Nutanix or Kubernetes can follow without redesign.



\## 12. Open decisions



| Decision | When |

|---|---|

| Which LLM | Phase 2 |

| Whether to add a sow\_analyses table for raw LLM output | Phase 2 |

| Whether a target\_hosts table is needed (see database\_design.md) | Phase 5 |

| Exact Veeam build used for rules | Phase 3, from Module 2 inventory |

