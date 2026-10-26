# AI Kit

Application-neutral building blocks for projects that use OpenAI-compatible
chat-completions endpoints, local sentence-transformer embeddings, and
structure-aware document ingestion.

The package does not depend on FastAPI, SQLAlchemy, AI Notes database models,
or Google Drive. The consuming application owns prompts, response validation,
persistence, authorization, and domain workflows.

```python
from ai_kit import ChatProviderConfig, OpenAICompatibleJsonClient

client = OpenAICompatibleJsonClient(
    ChatProviderConfig(
        base_url="http://127.0.0.1:8080/v1",
        models=("qwen3-1.7b",),
        api_key="local",
        max_retries=0,
    )
)

response = await client.complete_json(
    messages=[{"role": "user", "content": "Return a JSON project summary."}]
)
```

Install the base transport or include local embedding support:

```bash
pip install ./packages/ai_kit
pip install './packages/ai_kit[ml]'
pip install './packages/ai_kit[document]'
```
