"""KnowledgeHub Motor Claims Management — Streamlit UI (FastAPI client)."""

import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("KNOWLEDGEHUB_API_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = (5, 60)

STATUS_COLORS = {
    "draft": "gray",
    "submitted_for_review": "blue",
    "under_review": "orange",
    "changes_requested": "orange",
    "approved": "green",
    "rejected": "red",
}

REPORT_STATUS_LABELS = {
    "draft": "Draft",
    "submitted_for_review": "Submitted For Review",
    "under_review": "Under Review",
    "changes_requested": "Changes Requested",
    "approved": "Report Approved",
    "rejected": "Report Rejected",
}

COVERAGE_STATUS_LABELS = {
    "covered": "Covered",
    "not_covered": "Not Covered",
    "needs_review": "Needs Review",
    "unknown": "Unknown",
}

CONFIRMED_COVERAGE_OPTIONS = {
    "Requires Further Review": "requires_further_review",
    "Covered": "covered",
    "Not Covered": "not_covered",
}

REPORT_APPROVAL_NOTE = (
    "Report approval confirms the assessment has been reviewed. "
    "It does not automatically confirm insurance coverage or authorize payment."
)


def api_request(method, path, *, json_body=None, params=None, token=None, extra_headers=None):
    """Send an HTTP request to the FastAPI backend and return a normalized result dict."""
    url = f"{API_BASE_URL}{path}"
    headers = dict(extra_headers or {})
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        resp = requests.request(
            method=method.upper(),
            url=url,
            json=json_body,
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.exceptions.ConnectionError:
        return {
            "ok": False,
            "status_code": None,
            "error": f"Cannot reach KnowledgeHub API at {API_BASE_URL}. Make sure the FastAPI server is running.",
        }
    except requests.exceptions.Timeout:
        return {
            "ok": False,
            "status_code": None,
            "error": "The backend request timed out. Please try again.",
        }
    except requests.exceptions.RequestException:
        return {
            "ok": False,
            "status_code": None,
            "error": "Network error while contacting the KnowledgeHub backend.",
        }

    data = None
    try:
        data = resp.json()
    except ValueError:
        data = None

    if 200 <= resp.status_code < 300:
        return {"ok": True, "status_code": resp.status_code, "data": data}

    detail = None
    if isinstance(data, dict):
        detail = data.get("detail") or data.get("message")
    if isinstance(detail, list):
        detail = "; ".join(str(item.get("msg", item)) if isinstance(item, dict) else str(item) for item in detail)
    error_msg = str(detail or f"Request failed with status {resp.status_code}.")

    if resp.status_code == 401 and token:
        st.session_state.pop("auth_token", None)
        st.session_state.pop("auth_user", None)

    return {"ok": False, "status_code": resp.status_code, "error": error_msg}


def show_status(status):
    label = REPORT_STATUS_LABELS.get(status, status.replace("_", " ").title())
    st.badge(label, color=STATUS_COLORS.get(status, "gray"))


def format_coverage(status):
    return COVERAGE_STATUS_LABELS.get(status, str(status).replace("_", " ").title())


def format_confirmed_coverage(confirmed_status, report_status=None):
    if confirmed_status == "covered":
        return "Confirmed Coverage: Covered"
    if confirmed_status == "not_covered":
        return "Confirmed Coverage: Not Covered"
    if confirmed_status == "requires_further_review" or report_status == "approved":
        return "Coverage: Further Review Required"
    return "Pending Reviewer Confirmation"


def show_confirmed_coverage_badge(confirmed_status, report_status=None):
    label = format_confirmed_coverage(confirmed_status, report_status)
    color_map = {
        "covered": "green",
        "not_covered": "red",
        "requires_further_review": "orange",
    }
    color = color_map.get(confirmed_status, "orange" if report_status == "approved" else "gray")
    st.badge(label, color=color)


def check_backend_health():
    res = api_request("GET", "/health")
    if not res["ok"]:
        st.error(res["error"], icon=":material/cloud_off:")
        return None
    return res["data"] or {}


def _render_staff_login(expected_roles, title, form_key):
    """Render a role-specific login form backed by FastAPI."""
    with st.container(border=True):
        st.markdown(f"##### {title}")
        st.caption("Sign in with your authorized Northstar Assurance staff credentials.")
        with st.form(form_key):
            username = st.text_input("Username", placeholder="Enter your staff username")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", type="primary", width="stretch"):
                res = api_request("POST", "/api/auth/login", json_body={"username": username, "password": password})
                if not res["ok"]:
                    st.error(res["error"])
                    return
                payload = res["data"]
                user = payload["user"]
                if user.get("role") not in expected_roles:
                    st.error(f"Account '{user['username']}' ({user['role']}) is not authorized for this dashboard.")
                    return
                st.session_state["auth_token"] = payload["access_token"]
                st.session_state["auth_user"] = user
                st.rerun()


def _ensure_anon_session():
    """Fetch and cache an isolated signed anonymous session token for this browser session."""
    tok = st.session_state.get("anon_session_token")
    if tok:
        return tok
    res = api_request("POST", "/api/chat/public/session")
    if res["ok"] and res.get("data"):
        tok = res["data"]["session_token"]
        st.session_state["anon_session_token"] = tok
        return tok
    return None


def render_customer_tab():
    anon_token = _ensure_anon_session()
    with st.container(border=True):
        st.markdown("##### Customer Claims & Policy Assistant")
        st.caption(
            "Ask general motor insurance questions or check synthetic demo claims (for example, `CLM-1004`)."
        )
        thread_id = (
            st.text_input("Conversation thread ID", value="public-001", key="public_thread_id").strip() or "public-001"
        )

    with st.container(border=True):
        st.markdown("##### Claims & policy conversation")
        anon_headers = {"X-Anon-Session": anon_token} if anon_token else {}
        if anon_token:
            hist_res = api_request("GET", f"/api/chat/public/{thread_id}/history", extra_headers=anon_headers)
        else:
            hist_res = {"ok": False, "error": "Unable to initialize anonymous session."}

        if not hist_res["ok"]:
            st.error(hist_res["error"])
            messages = []
        else:
            messages = (hist_res["data"] or {}).get("messages", [])

        if not messages:
            st.caption("Ask about a claim (for example, `Check claim CLM-1004`) or policy wording.")
        for msg in messages:
            role = "user" if msg.get("role") == "user" else "assistant"
            with st.chat_message(role):
                st.write(msg.get("content", ""))

        meta = st.session_state.get("last_turn_meta")
        if meta and meta.get("thread_id") == thread_id:
            if meta.get("citations"):
                st.caption(f"Policy & SOP citations: {', '.join(meta['citations'])}")
            if meta.get("errors"):
                st.warning(f"Notices: {'; '.join(meta['errors'])}")

    prompt = st.chat_input("Ask about a claim (e.g. CLM-1004) or motor policy coverage...")
    if prompt:
        if not anon_token:
            st.error("Anonymous session is unavailable. Please ensure the FastAPI backend is running.")
            return
        with st.chat_message("user"):
            st.write(prompt)
        with st.spinner("Checking claim records and policy wording..."):
            chat_res = api_request(
                "POST",
                "/api/chat/public",
                json_body={"message": prompt, "thread_id": thread_id},
                extra_headers=anon_headers,
            )
        if not chat_res["ok"]:
            st.error(chat_res["error"])
            return
        payload = chat_res["data"] or {}
        st.session_state["last_turn_meta"] = {
            "thread_id": thread_id,
            "citations": payload.get("citations", []),
            "errors": payload.get("errors", []),
        }
        st.rerun()


def render_officer_tab(token):
    claims_res = api_request("GET", "/api/claims", token=token)
    if not claims_res["ok"]:
        st.error(claims_res["error"])
        return

    claims = (claims_res["data"] or {}).get("claims", [])
    if not claims:
        st.warning("No claim records found.")
        return

    with st.expander("Registered claims dataset", expanded=True):
        st.dataframe(claims, hide_index=True, width="stretch")

    with st.container(border=True):
        st.markdown("##### Claim Investigation & Assessment Report")
        claim_ids = [c["claim_id"] for c in claims if "claim_id" in c]
        col1, col2 = st.columns([3, 1], vertical_alignment="bottom")
        selected_id = col1.selectbox("Select claim ID", claim_ids)
        selected_claim = next((c for c in claims if c.get("claim_id") == selected_id), {})
        if col2.button("Generate AI draft", key="gen_draft_btn", type="primary", width="stretch") and selected_id:
            with st.spinner("Running LangGraph report workflow..."):
                draft_res = api_request(
                    "POST",
                    "/api/reports/draft",
                    json_body={"claim_id": selected_id, "use_rag": True},
                    token=token,
                )
            if draft_res["ok"]:
                st.session_state["draft_report"] = draft_res["data"]
            else:
                st.error(draft_res["error"])

        draft = st.session_state.get("draft_report")
        if not draft or draft.get("claim_id") != selected_id:
            existing_res = api_request("GET", f"/api/reports/by-claim/{selected_id}", token=token)
            if existing_res["ok"] and existing_res["data"]:
                draft = existing_res["data"]
                st.session_state["draft_report"] = draft
        else:
            persisted_res = api_request("GET", f"/api/reports/by-claim/{selected_id}", token=token)
            if persisted_res["ok"] and persisted_res["data"]:
                draft = persisted_res["data"]
                st.session_state["draft_report"] = draft

        if draft and draft.get("claim_id") == selected_id:
            st.divider()
            rpt_status = draft.get("report_status", "draft")
            confirmed_cov = draft.get("confirmed_coverage_status")
            claim_status_label = str(selected_claim.get("claim_status", "unknown")).replace("_", " ").title()
            is_final_decision = rpt_status in {"approved", "rejected"}

            b1, b2 = st.columns([1, 2])
            with b1:
                show_status(rpt_status)
            with b2:
                if confirmed_cov in {"covered", "not_covered"}:
                    show_confirmed_coverage_badge(confirmed_cov, rpt_status)

            if is_final_decision:
                st.caption(f"**Review Process: Completed** | Claim Status: `{claim_status_label}`")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Claim ID", draft.get("claim_id", "N/A"))
                m2.metric("Policy Number", draft.get("policy_number") or "N/A")
                m3.metric("Indicative Repair Estimate (INR)", f"{draft.get('estimated_repair_inr', 0):,.2f}")
                m4.metric("Version", f"v{draft.get('report_version', 1)}")
                with st.expander("Assessment Details"):
                    st.write("**Preliminary Coverage:**", format_coverage(draft.get("coverage_status", "unknown")))
                    st.write("**Confirmed Coverage:**", format_confirmed_coverage(confirmed_cov, rpt_status))
                    st.write("**Claim Status:**", claim_status_label)
                    if rpt_status == "approved":
                        st.caption("Report approval confirms the assessment has been reviewed; it does not automatically confirm coverage or authorize payment.")
            else:
                st.caption(
                    f"Workflow stage: `{draft.get('workflow_status') or 'N/A'}` | Claim Status: `{claim_status_label}`"
                )
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Claim ID", draft.get("claim_id", "N/A"))
                m2.metric("Preliminary Coverage", format_coverage(draft.get("coverage_status", "unknown")))
                m3.metric("Indicative Repair Estimate (INR)", f"{draft.get('estimated_repair_inr', 0):,.2f}")
                m4.metric("Policy Number", draft.get("policy_number") or "N/A")

            with st.expander("Supporting evidence & policy citations"):
                st.write("**Evidence present:**", ", ".join(draft.get("evidence_present") or []) or "None")
                st.write("**Evidence missing:**", ", ".join(draft.get("evidence_missing") or []) or "None")
                st.write("**Supporting policy citations:**", ", ".join(draft.get("policy_citations") or []) or "None")
            if not draft.get("policy_citations"):
                st.warning(
                    "No verified policy citations were retrieved. Policy wording could not be verified; "
                    "review the deterministic preliminary coverage assessment separately."
                )

            finalized = is_final_decision or draft.get("workflow_status") in {"completed", "approved", "rejected"}
            can_submit = draft.get("workflow_status") == "officer_review" and not finalized

            summary = st.text_area(
                "Incident & assessment summary",
                value=draft.get("incident_summary", ""),
                height=100,
                disabled=finalized,
            )
            rec = st.text_input(
                "Officer recommendation",
                value=draft.get("officer_recommendation", ""),
                disabled=finalized,
            )
            notes = st.text_area(
                "Claim Officer notes",
                value=draft.get("officer_notes", ""),
                height=80,
                disabled=finalized,
            )

            if finalized:
                st.caption("This report is finalized and read-only; it cannot be edited or resubmitted.")
            elif draft.get("workflow_status") == "reviewer_review":
                st.caption("Submitted and currently awaiting Reviewer decision.")

            if st.button("Submit report for review", disabled=not can_submit, type="primary", width="stretch"):
                ver = (
                    draft.get("report_version", 1) + 1
                    if draft.get("report_status") == "changes_requested"
                    else draft.get("report_version", 1)
                )
                submit_payload = {
                    **draft,
                    "report_version": ver,
                    "incident_summary": summary,
                    "officer_recommendation": rec,
                    "officer_notes": notes,
                    "report_status": "submitted_for_review",
                    "is_demo": False,
                }
                sub_res = api_request("POST", "/api/reports/submit", json_body=submit_payload, token=token)
                if sub_res["ok"]:
                    submitted = (sub_res["data"] or {}).get("report", submit_payload)
                    submitted["workflow_status"] = (sub_res["data"] or {}).get("workflow_status", "reviewer_review")
                    submitted["thread_id"] = (sub_res["data"] or {}).get("thread_id", draft.get("thread_id"))
                    st.session_state["draft_report"] = submitted
                    st.success(f"Submitted {submitted['report_id']} v{submitted['report_version']} to Reviewer queue.")
                else:
                    st.error(sub_res["error"])


def render_reviewer_tab(token):
    reports_res = api_request("GET", "/api/reports", token=token)
    if not reports_res["ok"]:
        st.error(reports_res["error"])
        return

    reports = (reports_res["data"] or {}).get("reports", [])
    notice = st.session_state.pop("reviewer_notice", None)
    if notice:
        st.success(notice)
    with st.container(border=True):
        st.markdown("##### Submitted Reports Review Queue")
        if not reports:
            st.info("No reports have been submitted for review yet.", icon=":material/inbox:")
        else:
            st.dataframe(
                [
                    {
                        "Report ID": r["report_id"],
                        "Version": f"v{r.get('report_version', 1)}",
                        "Claim ID": r["claim_id"],
                        "Preliminary Coverage": format_coverage(r["coverage_status"]),
                        "Confirmed Coverage": format_confirmed_coverage(
                            r.get("confirmed_coverage_status"), r.get("report_status")
                        ),
                        "Indicative Repair Estimate (INR)": r["estimated_repair_inr"],
                        "Report Status": REPORT_STATUS_LABELS.get(
                            r.get("report_status", "unknown"), r.get("report_status", "unknown")
                        ),
                    }
                    for r in reports
                ],
                hide_index=True,
                width="stretch",
            )
            selected_id = st.selectbox("Select report to review", [r["report_id"] for r in reports])
            rpt = next((r for r in reports if r["report_id"] == selected_id), None)
            if rpt:
                st.divider()
                rpt_status = rpt.get("report_status", "draft")
                confirmed_cov = rpt.get("confirmed_coverage_status")

                c1, c2 = st.columns([3, 1])
                c1.markdown(
                    f"**{rpt['report_id']}** (v{rpt.get('report_version', 1)}) — Claim `{rpt['claim_id']}` | Policy `{rpt.get('policy_number')}`"
                )
                with c2:
                    show_status(rpt_status)

                if rpt_status == "approved" and confirmed_cov in {"covered", "not_covered"}:
                    show_confirmed_coverage_badge(confirmed_cov, rpt_status)

                rm1, rm2, rm3 = st.columns(3)
                rm1.metric("Preliminary Coverage", format_coverage(rpt.get("coverage_status", "unknown")))
                rm2.metric("Confirmed Coverage", format_confirmed_coverage(confirmed_cov, rpt_status))
                rm3.metric("Indicative Repair Estimate (INR)", f"{rpt.get('estimated_repair_inr', 0):,.2f}")

                st.write(f"**Incident summary:** {rpt.get('incident_summary')}")
                st.write(f"**Officer recommendation:** {rpt.get('officer_recommendation') or 'None'}")
                st.write(f"**Officer notes:** {rpt.get('officer_notes') or 'None'}")

                with st.expander("Evidence & policy citations", expanded=True):
                    st.write("**Evidence present:**", ", ".join(rpt.get("evidence_present") or []) or "None")
                    st.write("**Evidence missing:**", ", ".join(rpt.get("evidence_missing") or []) or "None")
                    st.write("**Supporting policy citations:**", ", ".join(rpt.get("policy_citations") or []) or "None")
                if not rpt.get("policy_citations"):
                    st.warning(
                        "No verified policy citations were retrieved. Policy wording could not be verified; "
                        "review the deterministic preliminary coverage assessment separately."
                    )

                finalized = rpt_status in {"approved", "rejected"}
                awaiting = rpt_status == "submitted_for_review"
                has_cp = rpt.get("has_checkpoint", True)
                disabled = finalized or not awaiting or not has_cp

                cov_choice_label = st.selectbox(
                    "Confirmed Coverage Decision",
                    list(CONFIRMED_COVERAGE_OPTIONS.keys()),
                    disabled=disabled,
                    key="rev_confirmed_cov",
                )
                confirmed_cov_val = CONFIRMED_COVERAGE_OPTIONS[cov_choice_label]
                comments = st.text_area("Mandatory reviewer comments", key="rev_comments", disabled=disabled)

                if finalized:
                    st.caption("This report version is finalized; duplicate decisions are blocked.")
                elif not has_cp:
                    st.caption("Legacy report without an active LangGraph checkpoint; read-only history.")
                elif not awaiting:
                    st.caption("Awaiting Claim Officer resubmission before another decision can be recorded.")

                cols = st.columns(3)
                for col, (label, val, btype) in zip(
                    cols,
                    [
                        ("Approve", "approved", "primary"),
                        ("Reject", "rejected", "secondary"),
                        ("Request changes", "request_changes", "secondary"),
                    ],
                ):
                    if col.button(label, disabled=disabled, type=btype, width="stretch", key=f"rev_{val}"):
                        if not comments.strip():
                            st.error("Reviewer comments are mandatory.")
                        else:
                            dec_payload = {
                                "report_version": rpt.get("report_version", 1),
                                "claim_id": rpt["claim_id"],
                                "decision": val,
                                "comments": comments.strip(),
                                "is_demo": False,
                            }
                            if val == "approved":
                                dec_payload["confirmed_coverage_status"] = confirmed_cov_val
                            dec_res = api_request(
                                "POST",
                                f"/api/reports/{rpt['report_id']}/decision",
                                json_body=dec_payload,
                                token=token,
                            )
                            if dec_res["ok"]:
                                st.session_state["reviewer_notice"] = (
                                    f"Recorded '{val}' on {rpt['report_id']} v{rpt.get('report_version', 1)}."
                                )
                                st.rerun()
                            else:
                                st.error(dec_res["error"])

    with st.expander("Decision history & audit trail"):
        audit_res = api_request("GET", "/api/audit", token=token)
        if not audit_res["ok"]:
            st.error(audit_res["error"])
        else:
            audit = (audit_res["data"] or {}).get("audit", [])
            if audit:
                st.dataframe(audit, hide_index=True, width="stretch")
            else:
                st.caption("No audit trail entries recorded yet.")


def main():
    st.set_page_config(
        page_title="KnowledgeHub | Motor Claims Management",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.html(
        """
        <style>
            .stApp { background-color: #F4F6F9; }
            .kh-header {
                background: linear-gradient(90deg, #0F2942 0%, #1B4268 100%);
                color: #FFF;
                padding: 1.1rem 1.5rem;
                border-radius: 12px;
                margin-bottom: 1rem;
                border-left: 6px solid #3B82F6;
                box-shadow: 0 2px 8px rgba(15, 41, 66, 0.12);
            }
            .kh-header h1 { margin: 0; font-size: 1.5rem; font-weight: 700; color: #FFF; }
            .kh-header p { margin: 0.25rem 0 0 0; font-size: 0.92rem; color: #CBD5E1; }
            [data-testid="stMetricValue"] { font-size: 1.35rem; }
        </style>
        <div class="kh-header"><h1>KnowledgeHub</h1><p>Northstar Assurance | Intelligent Motor Claims Management</p></div>
        """
    )

    health = check_backend_health()
    if health is not None and not health.get("google_api_key_configured", True):
        st.warning("GOOGLE_API_KEY is not set in `.env`. Live assistant queries are disabled.")

    auth_user = st.session_state.get("auth_user")
    auth_token = st.session_state.get("auth_token")
    role = auth_user.get("role") if auth_user else None

    if auth_user and auth_token:
        top_l, top_r = st.columns([5, 1], vertical_alignment="center")
        top_l.caption(f"Signed in as **{auth_user['username']}** (`{role}`)")
        if top_r.button("Sign out", width="stretch"):
            for key in ("auth_user", "auth_token", "draft_report", "last_turn_meta", "reviewer_notice"):
                st.session_state.pop(key, None)
            st.rerun()

    officer_label = "Claim Officer Dashboard" if role in {"claim_officer", "reviewer"} and auth_token else "Claim Officer Login"
    reviewer_label = "Reviewer Dashboard" if role == "reviewer" and auth_token else "Reviewer Login"
    nav_options = ["Customer Dashboard", officer_label, reviewer_label]
    default_nav = 1 if role == "claim_officer" else (2 if role == "reviewer" else 0)

    selected = st.radio(
        "Navigation",
        nav_options,
        index=default_nav,
        horizontal=True,
        label_visibility="collapsed",
        key="nav_section",
    )

    if selected == "Customer Dashboard":
        render_customer_tab()
    elif selected == officer_label:
        if role in {"claim_officer", "reviewer"} and auth_token:
            render_officer_tab(auth_token)
        else:
            _render_staff_login({"claim_officer", "reviewer"}, "Claim Officer Sign In", "officer_login_form")
    elif selected == reviewer_label:
        if role == "reviewer" and auth_token:
            render_reviewer_tab(auth_token)
        else:
            _render_staff_login({"reviewer"}, "Reviewer Sign In", "reviewer_login_form")


if __name__ == "__main__":
    main()
