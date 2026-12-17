# KnowledgeHub — Motor Claims Resolution Assistant
## Synthetic dataset package

This package contains a fictional motor-claims corpus and supporting structured data for the KnowledgeHub project.

## 1. Folder contents

- `rag_documents/policies/` — six policy and endorsement documents.
- `rag_documents/sops/` — five operational procedure documents.
- `rag_documents/historical_claims/` — eight historical case summaries.
- `structured_data/` — policy records, claim records, coverage-rule examples and repair rate card.
- `agent_scenarios/` — workflow scenarios for agent orchestration.
- `evaluation/` — retrieval questions and tool test cases.
- `metadata/` — document metadata and corpus manifest.

## 2. Which files should be ingested into Chroma?

**Ingest the PDF files only** from the three folders under `rag_documents/`.

The paired `.txt` files are plain-text mirrors supplied for inspection and debugging PDF text extraction. They are not a second corpus. Do not ingest both PDF and TXT copies, because that would duplicate the same content and can distort retrieval rankings.

The JSON files are not part of the document-ingestion corpus. Load them through the application's structured-data/repository layer or use them in tests, as appropriate.

## 3. Metadata

Use `metadata/dataset_manifest.json` as the document inventory and metadata guide. Attach metadata such as `document_id`, `source_type`, `title`, `version`, `department` and `access_level` to each loaded document/chunk.

Metadata is maintained outside the PDF body so it can be attached consistently during ingestion without adding repeated administrative text to the searchable content.

## 4. Important distinction between sources

- Policy documents define the policy wording used by the exercise.
- SOP documents describe operational handling procedures.
- Historical claim summaries describe prior case events and handling outcomes. They are useful as contextual examples, but they do not create or override policy rules.
- Structured policy records and deterministic coverage rules are used by application tools for date, status and rule checks. Do not ask the language model to replace those deterministic checks.

When answering a coverage question, retrieve relevant policy wording, inspect the structured policy record, and call the deterministic coverage tool. If sources conflict or evidence is incomplete, route the case for human review.

## 5. Fictional-data notice

Northstar Assurance, its policies, claimants, claim records, case histories, procedures and rate card in this package are fictional and created for software-engineering practice. They are not actual insurance contracts, insurer procedures, repair quotations or legal guidance. This notice is intentionally kept here in the README rather than repeated inside every searchable document.

## 6. Suggested ingestion pattern

1. Load PDFs from `rag_documents/`.
2. Assign document-level metadata using the manifest/document ID mapping.
3. Split each document into chunks while preserving its metadata.
4. Embed and index the chunks in Chroma.
5. At retrieval time, use metadata filters where appropriate (for example, restrict to `source_type=policy` for policy-wording questions).
6. Return source IDs and relevant excerpts with generated answers.

## 7. Data handling

All names and identifiers are fictional. Keep the example's access-control design in place: historical claim documents are marked for reviewer access in the manifest. In a real application, enforce access filters before retrieval and do not rely on prompt instructions alone.
