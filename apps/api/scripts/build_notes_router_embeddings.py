"""Create a local embedding artifact for AI Notes intent routing."""

import json
from pathlib import Path

GOLDEN_PATH = Path("apps/api/data/notes_assistant_router_golden.json")
MODEL_PATH = Path(".local/models/huggingface/BAAI-bge-small-en-v1.5")
OUTPUT_PATH = Path(".local/embeddings/notes-assistant-router.json")


def main() -> None:
    from sentence_transformers import SentenceTransformer

    if not MODEL_PATH.exists():
        raise SystemExit(f"Local embedding model is missing: {MODEL_PATH}")
    examples = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["examples"]
    model = SentenceTransformer(str(MODEL_PATH), local_files_only=True)
    vectors = model.encode(
        [str(example["text"]) for example in examples],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    records = [
        {"route": example["route"], "text": example["text"], "embedding": vector.tolist()}
        for example, vector in zip(examples, vectors, strict=True)
    ]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps({"records": records}, separators=(",", ":")), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
