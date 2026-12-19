"""ask_structured's temperature: passed through when given, left to the API when not."""

from google.genai import types
from pydantic import BaseModel

from ai_lab import llm
from ai_lab.llm import gemini
from tests.llm.fakes import RecordingModels, fake_response


class Ok(BaseModel):
    ok: bool


def ok_models() -> RecordingModels:
    return RecordingModels(fake_response([types.Part(text='{"ok": true}')]))


def test_temperature_reaches_the_gemini_config(install_models):
    models = ok_models()
    install_models(models)

    value, _ = gemini.ask_structured("q", Ok, temperature=0.0)

    assert value == Ok(ok=True)
    assert models.kwargs["config"].temperature == 0.0


def test_no_temperature_leaves_the_api_default(install_models):
    models = ok_models()
    install_models(models)

    gemini.ask_structured("q", Ok)

    assert models.kwargs["config"].temperature is None


def test_public_ask_structured_passes_temperature_to_gemini(install_models):
    models = ok_models()
    install_models(models)

    llm.ask_structured("q", Ok, temperature=0.0)

    assert models.kwargs["config"].temperature == 0.0
