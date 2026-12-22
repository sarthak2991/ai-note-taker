from ai_notes.core.config import Settings


def test_qa_post_rrf_cosine_threshold_defaults_to_point_six(
    monkeypatch,
) -> None:
    monkeypatch.delenv("AI_NOTES_QA_POST_RRF_COSINE_THRESHOLD", raising=False)

    assert Settings(_env_file=None).qa_post_rrf_cosine_threshold == 0.60


def test_qa_post_rrf_cosine_threshold_keeps_environment_override(
    monkeypatch,
) -> None:
    monkeypatch.setenv("AI_NOTES_QA_POST_RRF_COSINE_THRESHOLD", "0.82")

    assert Settings(_env_file=None).qa_post_rrf_cosine_threshold == 0.82
