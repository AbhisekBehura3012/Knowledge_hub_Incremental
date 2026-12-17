"""Console observability callback handler for LLM and tool execution."""

import time
from langchain_core.callbacks import BaseCallbackHandler


class ConsoleObservabilityCallback(BaseCallbackHandler):
    """Track LLM/tool counts, errors, latency, and token usage per turn without logging PII."""

    def __init__(self):
        self.llm_starts = self.llm_completions = self.llm_errors = 0
        self.tool_starts = self.tool_completions = self.tool_errors = 0
        self.total_tokens = 0
        self._turn_start = time.perf_counter()

    def on_llm_start(self, serialized, prompts, **kwargs):
        self.llm_starts += 1

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.llm_starts += 1

    def on_llm_end(self, response, **kwargs):
        self.llm_completions += 1
        llm_out = getattr(response, "llm_output", None) or {}
        usage = llm_out.get("token_usage") or llm_out.get("usage_metadata") or {}
        if isinstance(usage, dict) and "total_tokens" in usage:
            self.total_tokens += int(usage["total_tokens"] or 0)
            return
        for gen_list in getattr(response, "generations", None) or []:
            for gen in gen_list:
                meta = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
                if isinstance(meta, dict) and "total_tokens" in meta:
                    self.total_tokens += int(meta["total_tokens"] or 0)

    def on_llm_error(self, error, **kwargs):
        self.llm_errors += 1

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.tool_starts += 1

    def on_tool_end(self, output, **kwargs):
        self.tool_completions += 1

    def on_tool_error(self, error, **kwargs):
        self.tool_errors += 1

    @property
    def latency_ms(self):
        return round((time.perf_counter() - self._turn_start) * 1000, 1)

    def summary(self):
        return (
            f"[Observability] latency={self.latency_ms}ms | "
            f"llm={self.llm_starts}/{self.llm_completions} (err={self.llm_errors}) | "
            f"tools={self.tool_starts}/{self.tool_completions} (err={self.tool_errors}) | "
            f"tokens={self.total_tokens}"
        )

    def print_summary(self):
        print(self.summary())
