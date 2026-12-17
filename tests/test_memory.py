"""Unit tests for SQLite checkpointing, long-term memory, and callbacks."""

from pathlib import Path
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

import main as app_main
from src.memory import (
    ConsoleObservabilityCallback,
    create_memory_store,
    get_customer_preferences,
    save_customer_preference,
)
from src.workflows import build_graph


def test_checkpoint_restoration_and_thread_isolation(tmp_path: Path, mock_llm):
    db_path = tmp_path / "checkpoints.db"

    with app_main.get_sqlite_checkpointer(db_path=db_path) as cp1:
        g1 = build_graph(checkpointer=cp1, llm=mock_llm)
        r1 = app_main.run_turn(g1, "Check POLICY-5001", "CUST-1", "thread-A", user_role="customer")
        assert len(r1["state"]["messages"]) == 2

    with app_main.get_sqlite_checkpointer(db_path=db_path) as cp2:
        g2 = build_graph(checkpointer=cp2, llm=mock_llm)
        r2 = app_main.run_turn(g2, "Follow-up on POLICY-5001", "CUST-1", "thread-A", user_role="customer")
        assert len(r2["state"]["messages"]) == 4

        r_other = app_main.run_turn(g2, "Check POLICY-5001", "CUST-2", "thread-B", user_role="customer")
        assert len(r_other["state"]["messages"]) == 2


def test_long_term_memory_customer_isolation():
    store = create_memory_store()
    assert save_customer_preference(store, "CUST-1", "preferred_contact", "email")["status"] == "ok"
    assert save_customer_preference(store, "CUST-1", "claim_decision", "approved")["status"] == "error"

    assert get_customer_preferences(store, "CUST-1") == {"preferred_contact": "email"}
    assert get_customer_preferences(store, "CUST-2") == {}


def test_callback_counters():
    cb = ConsoleObservabilityCallback()
    cb.on_chat_model_start({}, [[]])
    cb.on_llm_end(
        LLMResult(
            generations=[
                [
                    ChatGeneration(
                        message=AIMessage(
                            content="ok",
                            usage_metadata={"input_tokens": 20, "output_tokens": 22, "total_tokens": 42},
                        )
                    )
                ]
            ]
        )
    )
    cb.on_tool_start({}, "{}")
    cb.on_tool_end("done")
    cb.on_tool_error(RuntimeError("err"))

    assert cb.llm_starts == 1
    assert cb.llm_completions == 1
    assert cb.tool_starts == 1
    assert cb.tool_completions == 1
    assert cb.tool_errors == 1
    assert cb.total_tokens == 42
