# The things we want to test.
from areabrief.llm import MODEL, get_llm


# Checks that get_llm() picks the model we chose. It never calls OpenAI.
def test_get_llm_uses_pinned_model(monkeypatch):
    # Set a fake key just for this test, so no real key is needed.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert get_llm().model_name == MODEL
