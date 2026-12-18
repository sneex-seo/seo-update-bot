"""kb.chat: параметри для нових і старих моделей OpenAI, повтор після 400."""
import kb


class Resp:
    def __init__(self, status, text="", content="ok"):
        self.status_code, self.text = status, text
        self._json = {"choices": [{"message": {"content": f" {content} "}}]}

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def capture(monkeypatch, responses):
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json)
        return responses.pop(0)

    monkeypatch.setattr(kb.requests, "post", fake_post)
    return calls


def test_default_model_is_luna(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    assert kb.answer_model() == "gpt-6-luna" and kb.SMALL_MODEL == "gpt-6-luna"


def test_new_model_gets_reasoning_none(monkeypatch):
    calls = capture(monkeypatch, [Resp(200)])
    assert kb.chat({"model": "gpt-6-luna", "temperature": 0, "messages": []}) == "ok"
    assert calls[0]["reasoning_effort"] == "none" and calls[0]["temperature"] == 0


def test_old_model_has_no_reasoning_param(monkeypatch):
    calls = capture(monkeypatch, [Resp(200)])
    kb.chat({"model": "gpt-4o", "temperature": 0, "messages": []})
    assert "reasoning_effort" not in calls[0]


def test_retry_without_rejected_params(monkeypatch):
    calls = capture(monkeypatch, [
        Resp(400, '{"error": {"message": "Unsupported value: \'temperature\' does not support 0"}}'),
        Resp(200, content="retry")])
    assert kb.chat({"model": "gpt-6-luna", "temperature": 0, "messages": []}) == "retry"
    assert "temperature" not in calls[1] and "reasoning_effort" not in calls[1]
