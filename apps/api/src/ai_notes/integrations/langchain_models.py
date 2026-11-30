"""Request-scoped LangChain model construction; disabled until route rollout."""

from dataclasses import dataclass

from langchain_openai import ChatOpenAI


@dataclass(frozen=True)
class LangChainModelConfig:
    provider: str
    model: str
    base_url: str
    timeout_seconds: float
    max_completion_tokens: int
    supports_vision: bool = False
    structured_output: str = "json_mode"
    context_window_tokens: int = 131_072
    tokens_per_minute: int | None = None
    requests_per_minute: int | None = None
    tokens_per_day: int | None = None
    requests_per_day: int | None = None
    disable_reasoning: bool = False


class LangChainModelFactory:
    """Build a fresh model for each credential-bearing provider attempt."""

    def create(
        self,
        *,
        config: LangChainModelConfig,
        api_key: str,
    ) -> ChatOpenAI:
        if config.structured_output not in {"json_schema", "function_calling", "json_mode"}:
            raise ValueError("Unsupported structured-output strategy.")
        extra_body: dict[str, object] | None = None
        if config.disable_reasoning and config.provider == "openrouter":
            extra_body = {"reasoning_effort": "none"}
        elif config.disable_reasoning and config.provider == "nvidia_nim":
            extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
        return ChatOpenAI(
            model=config.model,
            api_key=api_key,
            base_url=config.base_url,
            timeout=config.timeout_seconds,
            max_completion_tokens=config.max_completion_tokens,
            max_retries=0,
            temperature=0,
            use_responses_api=False,
            extra_body=extra_body,
            metadata={"provider": config.provider, "model": config.model},
        )
