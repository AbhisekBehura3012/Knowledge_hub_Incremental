# KnowledgeHub — Intelligent Motor Claims Management

**Northstar Assurance** | AI-assisted Motor Claims Decision-Support Platform built with **Streamlit**, **FastAPI**, **LangGraph**, **Google Gemini**, **ChromaDB**, and **SQLite**.

---

## Business Problem

Motor claims teams work across fragmented policy PDFs, standard operating procedures (SOPs), and historical claim records. Manual cross-checking slows down claim triage, causes inconsistent preliminary repair estimates, makes missing evidence easy to overlook, and lacks a unified audit trail for report versions and reviewer decisions.

## Project Overview

KnowledgeHub streamlines preliminary motor claim assessment while keeping every coverage confirmation and claim decision under **authenticated human control**. It combines deterministic business rules (coverage eligibility and repair rate cards) with role-filtered RAG policy citations and multi-agent LangGraph orchestration.

---

## Key Features

- **Login-Free Customer Dashboard:** General motor insurance Q&A and approved synthetic demo claim lookups (e.g., `CLM-1004`) via isolated `X-Anon-Session` tokens.
- **Claim Officer Dashboard:** Claim lookup, AI-assisted draft `ClaimReport` generation, missing-evidence highlighting, policy citations, editing, and versioned submission.
- **Reviewer Dashboard:** Report review queue with **Approve**, **Reject**, and **Request changes** actions, mandatory comments, and a separate **Confirmed Coverage** decision (`Covered`, `Not Covered`, `Requires Further Review`).
- **Read-Only Finalized Reports:** Approved and rejected reports are locked in both the UI and FastAPI (`409 Conflict` on resubmission or duplicate decisions).
- **Persistent Workflows & Audit Trail:** Survives browser refreshes, logouts, and FastAPI restarts via SQLite checkpoints and `report_workflows` mapping.

---

## Three User Roles

| Role | Access | Primary Responsibilities |
| :--- | :--- | :--- |
| **Customer** | No login required (`X-Anon-Session`) | Ask general policy questions and inspect approved synthetic demo claims (`shared` RAG only) |
| **Claim Officer** | Authenticated Bearer token | Investigate claims, generate AI drafts, edit notes, submit & resubmit reports (`v1`–`v3`) |
| **Reviewer** | Authenticated Bearer token | Review evidence & citations, approve/reject/request changes, confirm coverage, inspect audit log |

---

## System Architecture

```mermaid
flowchart LR
    UI["Streamlit Frontend<br/>(Port 8501 • HTTP Client)"] -->|"REST + Bearer / X-Anon-Session"| API["FastAPI Backend<br/>(Port 8000 • Auth, RBAC, Guardrails)"]
    API -->|"helpdesk_graph / report_graph"| LG["LangGraph Orchestration<br/>(4 Agents + HITL Interrupts)"]
    LG -->|"Deterministic Checks"| TOOLS["JSON Tools & Rate Card<br/>(claims, policies, rules)"]
    LG -->|"Role-Filtered Retrieval"| RAG["ChromaDB Vector Store<br/>(19 Motor PDFs)"]
    LG -->|"LLM Reasoning"| GEM["Google Gemini<br/>(gemini-3.5-flash-lite)"]
    API <-->|"Checkpoints, Reports & Audit"| DB[("SQLite<br/>checkpoints.db & claims.db")]
```

---

## Four-Agent Architecture

1. **Supervisor (`src/agents/supervisor.py`):** Classifies intent, extracts `CLM-XXXX` / `POLICY-XXXX` IDs, and routes dynamically (capped at `MAX_SUPERVISOR_STEPS = 5`).
2. **Claim Specialist (`src/agents/claim_specialist.py`):** Runs deterministic JSON tools to evaluate coverage rules, flag missing evidence, and calculate indicative INR repair estimates.
3. **Policy Specialist (`src/agents/policy_specialist.py`):** Builds semantic queries from claim and policy context (`_build_retrieval_query`) and retrieves grounded policy/SOP wording.
4. **Coordinator (`src/agents/coordinator.py`):** Synthesizes grounded `FinalResponse` messages with citations or generates structured draft `ClaimReport` objects.

---

## RAG and ChromaDB

- **Corpus (`data/rag_documents/`):** 19 motor insurance PDFs (6 policies, 5 SOPs, 8 historical claims) indexed into `storage/chroma_db/`.
- **Role-Based Filtering (`src/retrieval/retriever.py`):** Customers only retrieve `shared` documents; Claim Officers and Reviewers can also access `claims_reviewer` documents.
- **Prompt-Injection Defense (`src/rag/answer_generator.py`):** Treats retrieved text as untrusted reference evidence and displays a clear warning when policy wording cannot be verified.

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | Streamlit (`src/frontend/app.py`), `requests` |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, HMAC-SHA256 Bearer & session tokens |
| **Orchestration** | LangGraph (`StateGraph`, `interrupt()`, `Command(resume=...)`, `SqliteSaver`) |
| **LLM & Vector Store** | Google Gemini (`langchain-google-genai`), ChromaDB (`langchain-chroma`) |
| **Persistence** | SQLite (`claims.db`, `checkpoints.db`) & structured JSON datasets |
| **Testing** | Pytest, FastAPI `TestClient`, Streamlit `AppTest` |

---

## Setup & Startup (Windows PowerShell)

1. **Install dependencies:**
   ```powershell
   cd KnowledgeHub
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **Configure `.env`** (copy from `.env.example`):
   - `GOOGLE_API_KEY` — Gemini API key
   - `AUTH_SECRET_KEY` — non-empty secret key for signing tokens
   - `KNOWLEDGEHUB_API_URL=http://127.0.0.1:8000`
3. **Start FastAPI Backend (Terminal 1):**
   ```powershell
   cd KnowledgeHub
   .\.venv\Scripts\python.exe -m uvicorn src.backend.app:app --reload --port 8000
   ```
   *(Docs: `http://127.0.0.1:8000/docs` • Health: `http://127.0.0.1:8000/health`)*
4. **Start Streamlit Frontend (Terminal 2):**
   ```powershell
   cd KnowledgeHub
   .\.venv\Scripts\python.exe -m streamlit run src/frontend/app.py --server.port 8501
   ```
   *(App: `http://localhost:8501`)*

---

## Testing Results

```powershell
cd KnowledgeHub
.\.venv\Scripts\python.exe -m pytest -v
```
- **Latest verified run:** **34 passed, 0 failed** (`66.49s`) covering agents, tools, guardrails, memory, SQLite checkpoints, FastAPI `TestClient`, LangGraph `report_graph`, Reviewer Confirmed Coverage, and Streamlit `AppTest`.
- Uses `MockGeminiLLM` and `OfflineTestEmbeddings` for deterministic offline execution.

---

## Known Limitations

- **Legacy Reports Without Checkpoints:** Historical reports created prior to `report_workflows` remain visible in the Reviewer queue (`has_checkpoint: false`) as read-only records and cannot be resumed via `report_graph`.
- **In-Memory Preferences:** `InMemoryStore` keeps customer preferences in RAM for the lifetime of the FastAPI process.
- **Local Deployment Scope:** SQLite storage and custom HMAC tokens are intended for local/single-instance demonstration rather than multi-instance production scaling.
- **Offline Test Mocks:** Automated Pytest runs use `MockGeminiLLM` and `OfflineTestEmbeddings` rather than live Gemini API calls.
