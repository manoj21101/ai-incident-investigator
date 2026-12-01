from investigator import smoke
from investigator.llm.fake import FakeProvider


def run_smoke(monkeypatch, tmp_path, replies):
    monkeypatch.chdir(tmp_path)  # the cache directory lands inside tmp_path
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    provider = FakeProvider(replies)
    monkeypatch.setattr(smoke, "make_provider", lambda name: provider)
    return smoke.main(), provider


def test_smoke_passes_and_second_call_is_served_from_cache(monkeypatch, tmp_path, capsys):
    code, provider = run_smoke(monkeypatch, tmp_path, ['{"status": "ok", "answer": 42}'])
    out = capsys.readouterr().out
    assert code == 0 and len(provider.calls) == 1
    assert "cached=False" in out and "cached=True" in out
    assert "live provider requests used: 1" in out


def test_smoke_fails_on_wrong_answer(monkeypatch, tmp_path):
    code, _ = run_smoke(monkeypatch, tmp_path, ['{"status": "ok", "answer": 41}'])
    assert code == 1


def test_smoke_reports_provider_failure_without_crashing(monkeypatch, tmp_path, capsys):
    from investigator.llm.types import ProviderError

    code, _ = run_smoke(monkeypatch, tmp_path, [ProviderError("HTTP 401: bad key")])
    assert code == 1 and "HTTP 401" in capsys.readouterr().out


def test_smoke_asks_for_setup_when_env_is_missing(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert smoke.main() == 2
    assert "LLM_PROVIDER" in capsys.readouterr().out
