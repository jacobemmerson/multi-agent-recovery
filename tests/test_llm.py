from types import SimpleNamespace

from mar.llm import OpenAICompatibleClient


def _fake_openai(message, model="api-glm-5.3", fingerprint="fp"):
    fake = SimpleNamespace(last_kwargs=None)

    def create(**kwargs):
        fake.last_kwargs = kwargs
        return SimpleNamespace(
            model=model,
            system_fingerprint=fingerprint,
            usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}),
            choices=[SimpleNamespace(message=message)],
            model_dump=lambda: {"id": "x"},
        )

    fake.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
    return fake


def test_text_response_is_parsed():
    msg = SimpleNamespace(content="hello", tool_calls=None)
    client = OpenAICompatibleClient("api-glm-5.3", 0.0, 100, client=_fake_openai(msg))
    r = client.complete([{"role": "user", "content": "hi"}])
    assert r.content == "hello" and r.tool_calls == []
    assert r.model == "api-glm-5.3" and r.system_fingerprint == "fp"
    assert r.usage["total_tokens"] == 5


def test_tool_calls_are_parsed_and_arguments_decoded():
    tc = SimpleNamespace(id="c1", function=SimpleNamespace(name="get_weather", arguments='{"city": "SD"}'))
    msg = SimpleNamespace(content=None, tool_calls=[tc])
    client = OpenAICompatibleClient("m", 0.0, 100, client=_fake_openai(msg))
    r = client.complete([], tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {}}}])
    assert r.tool_calls == [{"id": "c1", "name": "get_weather", "args": {"city": "SD"}}]


def test_malformed_arguments_do_not_raise():
    tc = SimpleNamespace(id="c1", function=SimpleNamespace(name="f", arguments="{not json"))
    client = OpenAICompatibleClient("m", 0.0, 100, client=_fake_openai(SimpleNamespace(content=None, tool_calls=[tc])))
    call = client.complete([]).tool_calls[0]
    assert call["args"] == {} and "args_error" in call


def test_schema_is_sent_as_strict_json_schema():
    fake = _fake_openai(SimpleNamespace(content="{}", tool_calls=None))
    OpenAICompatibleClient("m", 0.0, 100, client=fake).complete([], schema={"type": "object", "properties": {}})
    rf = fake.last_kwargs["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert "tools" not in fake.last_kwargs


def test_real_client_is_built_with_a_request_timeout_and_retries(monkeypatch):
    import openai

    from mar.llm import REQUEST_TIMEOUT_SECONDS

    seen = {}
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: seen.update(kwargs) or "client")
    monkeypatch.setenv("BASE_URL", "http://x")
    monkeypatch.setenv("TRITONAI_API_KEY", "k")
    assert OpenAICompatibleClient("m").client == "client"
    assert seen["timeout"] == REQUEST_TIMEOUT_SECONDS == 120 and seen["max_retries"] == 3


def _raising_openai(error):
    def create(**kwargs):
        raise error

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _status_error(cls, status):
    import httpx

    response = httpx.Response(status, request=httpx.Request("POST", "http://x/chat/completions"))
    return cls(f"status {status}", response=response, body=None)


def test_transient_endpoint_failures_raise_endpoint_error():
    import httpx
    import openai
    import pytest

    from mar.llm import EndpointError

    request = httpx.Request("POST", "http://x/chat/completions")
    transient = [
        openai.APIConnectionError(request=request),
        openai.APITimeoutError(request=request),
        _status_error(openai.RateLimitError, 429),
        _status_error(openai.InternalServerError, 503),
    ]
    for error in transient:
        with pytest.raises(EndpointError) as raised:
            OpenAICompatibleClient("m", client=_raising_openai(error)).complete([])
        assert raised.value.__cause__ is error


def test_deterministic_api_errors_are_not_endpoint_errors():
    import openai
    import pytest

    error = _status_error(openai.BadRequestError, 400)
    with pytest.raises(openai.BadRequestError):
        OpenAICompatibleClient("m", client=_raising_openai(error)).complete([])


def test_auth_timeout_and_conflict_statuses_raise_endpoint_error():
    """An expired key mid-run must fail the cell so --resume reruns it, not become agent stage errors."""
    import openai
    import pytest

    from mar.llm import EndpointError

    failing = [
        _status_error(openai.AuthenticationError, 401),
        _status_error(openai.PermissionDeniedError, 403),
        _status_error(openai.APIStatusError, 408),
        _status_error(openai.ConflictError, 409),
    ]
    for error in failing:
        with pytest.raises(EndpointError) as raised:
            OpenAICompatibleClient("m", client=_raising_openai(error)).complete([])
        assert raised.value.__cause__ is error


def test_not_found_and_unprocessable_statuses_are_not_endpoint_errors():
    import openai
    import pytest

    for cls, status in ((openai.NotFoundError, 404), (openai.UnprocessableEntityError, 422), (openai.APIStatusError, 418)):
        with pytest.raises(cls) as raised:
            OpenAICompatibleClient("m", client=_raising_openai(_status_error(cls, status))).complete([])
        assert raised.value.status_code == status


def test_a_completion_without_choices_is_an_endpoint_error():
    """A 200 with no choices says nothing about the model, so the cell must error and --resume retry it."""
    import pytest

    from mar.llm import EndpointError

    for choices in ([], None):
        fake = _fake_openai(SimpleNamespace(content="unused", tool_calls=None))
        fake.chat.completions.create = lambda choices=choices, **kwargs: SimpleNamespace(
            model="m", system_fingerprint=None, usage=None, choices=choices, model_dump=lambda: {"id": "x"}
        )
        with pytest.raises(EndpointError):
            OpenAICompatibleClient("m", client=fake).complete([])
