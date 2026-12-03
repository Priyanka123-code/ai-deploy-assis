\# Initial database architecture



Status: design only. No tables are created in Phase 1. Tables are created in the phase that needs them.

Source of the table list: the project brief. Additions are marked PROPOSED.



\## Conventions (RECOMMENDED)



\- Primary keys: UUID.

\- Every table: created\_at, and updated\_at where rows change.

\- Fixed value sets (status, result) stored as short text with a check constraint.

\- LLM structured output stored in JSONB, after Pydantic validation.

\- Original files stay on disk; the database holds path and SHA-256 hash.

\- Tables created through Alembic migrations, starting in Phase 2.

\- Approval, execution and audit rows are never updated or deleted.



\## Entities



| Table | Purpose | Key columns | Created in |

|---|---|---|---|

| users | Engineers; needed to record who approved | id, name, email, role | 7 (login in 9) |

| projects | One customer deployment | id, name, customer, product, product\_version, status | 2 |

| documents | Uploaded SOWs and manuals | id, project\_id (optional), kind, filename, stored\_path, sha256, oem, product, product\_version, document\_version, revision\_date, source\_url, parse\_status | 2 |

| deployment\_tasks | Tasks extracted from the SOW | id, project\_id, name, component, status, source\_quote, needs\_customer\_approval | 2 (planning data in 4) |

| task\_dependencies (PROPOSED) | Which task must finish before another | task\_id, depends\_on\_task\_id | 4 |

| prerequisites | Expected requirements per component and version | id, component, check\_key, expected\_value, check\_type, product\_version, source\_document\_id, page | 4-5 |

| target\_hosts (PROPOSED) | Machines being deployed or checked | id, project\_id, hostname, os, role | 5 |

| validation\_results | Outcome of each check | id, task\_id, prerequisite\_id, target\_host\_id, actual\_value, result, collected\_at | 5 |

| generated\_scripts | Scripts and their versions | id, task\_id, target\_os, category, content, content\_sha256, version, purpose, expected\_output, risk\_level, required\_permissions, status | 6 |

| approvals | Engineer decisions | id, script\_id, script\_sha256, parameters\_hash, target\_host\_id, config\_version, decision, approver\_id, decided\_at, expires\_at | 7 |

| executions | What actually ran | id, approval\_id, started\_at, finished\_at, exit\_status, output, error | 7 |

| audit\_log (PROPOSED) | Append-only record of key actions | id, actor, action, object\_type, object\_id, at | 7 |

| test\_cases | UAT cases | id, project\_id, name, expected, actual, status, evidence\_ref, recorded\_by | 8 |

| reports | Generated report metadata | id, project\_id, format, stored\_path, sha256, generated\_at | 8 |



check\_type values: automated, manual, assumption (the brief requires telling these apart).

result values: pass, fail, manual, unknown. Missing data is unknown, never pass.



\## Relationships



&#x20;   users -----------------< approvals

&#x20;   projects --< documents

&#x20;   projects --< deployment\_tasks --< task\_dependencies

&#x20;   projects --< target\_hosts

&#x20;   projects --< test\_cases

&#x20;   projects --< reports

&#x20;   deployment\_tasks --< validation\_results >-- prerequisites >-- documents

&#x20;   deployment\_tasks --< generated\_scripts --< approvals --< executions



(--< means one to many)



\## Qdrant (Phase 3, not PostgreSQL)



One technical documentation collection with metadata filters, as in the brief:

OEM, product, product version, OS, document type, document version, page number, section.

PostgreSQL keeps document-level records; Qdrant keeps the searchable passages.



\## Open questions



\- Raw LLM output: separate sow\_analyses table or JSONB on documents (decide Phase 2).

\- target\_hosts: needed once validation results and approvals must name a machine (decide Phase 5).

