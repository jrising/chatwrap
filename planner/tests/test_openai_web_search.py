from types import SimpleNamespace

from planner.tools.openai_web_search import (
    OpenAIWebSearchSettings,
    build_openai_web_search_tool,
)
from planner.types import ToolInvocation


class FakeResponses:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if self.error:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, response=None, error=None):
        self.responses = FakeResponses(response, error)


def invocation(**config):
    return ToolInvocation(
        operation_id="op-1",
        conversation_id="conversation-1",
        arguments={"query": "Current heat-health guidance"},
        config=config,
        context=None,
        provenance_requirements={},
    )


def response_with_source(*, snippet="Keep hydrated during heat events."):
    return {
        "id": "resp-1",
        "output_text": "The provider-generated summary.",
        "output": [
            {
                "type": "web_search_call",
                "action": {
                    "sources": [{
                        "url": "https://www.who.int/heat",
                        "title": "WHO heat guidance",
                        "snippet": snippet,
                    }]
                },
            },
            {
                "type": "message",
                "content": [{
                    "annotations": [{
                        "type": "url_citation",
                        "url": "https://www.who.int/heat",
                        "title": "WHO heat guidance",
                        "start_index": 0,
                        "end_index": 12,
                    }]
                }],
            },
        ],
    }


def test_returns_canonical_artifacts_and_exact_source_excerpt():
    client = FakeClient(response_with_source())
    tool = build_openai_web_search_tool(client)

    result = tool.fn(invocation())

    assert result.metadata["ok"] is True
    assert len(result.source_excerpts) == 1

    excerpt = result.source_excerpts[0]
    assert excerpt.text == "Keep hydrated during heat events."
    assert excerpt.locator == "https://www.who.int/heat"
    assert excerpt.provenance.source_id == "openai_web_search"
    assert excerpt.provenance.trust_level == "external"

    response_artifact = next(
        artifact for artifact in result.artifacts
        if artifact.kind == "web_search_response"
    )
    assert response_artifact.content["answer_text"] == (
        "The provider-generated summary."
    )
    assert response_artifact.provenance.trust_level == "external"


def test_model_answer_is_not_a_source_excerpt_without_retrieved_snippet():
    client = FakeClient(response_with_source(snippet=""))
    tool = build_openai_web_search_tool(client)

    result = tool.fn(invocation())

    assert result.metadata["ok"] is True
    assert result.source_excerpts == []
    assert any(
        artifact.kind == "web_search_response"
        and artifact.content["answer_text"] == "The provider-generated summary."
        for artifact in result.artifacts
    )


def test_hard_allowlist_cannot_be_broadened():
    client = FakeClient(response_with_source())
    tool = build_openai_web_search_tool(
        client,
        hard_allowed_domains=["www.who.int"],
    )

    tool.fn(invocation(allowed_domains=["example.com"]))

    request = client.responses.requests[0]
    filters = request["tools"][0]["filters"]
    assert filters["allowed_domains"] == ["www.who.int"]


def test_invalid_query_returns_failure_not_exception():
    client = FakeClient(response_with_source())
    tool = build_openai_web_search_tool(client)

    result = tool.fn(
        ToolInvocation(
            operation_id="op-1",
            conversation_id="conversation-1",
            arguments={"query": ""},
            config={},
        )
    )

    assert result.metadata["ok"] is False
    assert result.metadata["error_code"] == "invalid_arguments"


def test_provider_error_is_sanitized():
    client = FakeClient(error=RuntimeError("api key=super-secret"))
    tool = build_openai_web_search_tool(client)

    result = tool.fn(invocation())

    assert result.metadata["ok"] is False
    assert result.metadata["error_code"] == "provider_error"
    assert "super-secret" not in str(result.raw_output)


def test_raw_response_is_opt_in():
    raw = response_with_source()
    client = FakeClient(raw)
    tool = build_openai_web_search_tool(
        client,
        defaults=OpenAIWebSearchSettings(include_raw_results=False),
    )

    result = tool.fn(invocation())
    assert result.raw_output is None

    result = tool.fn(invocation(include_raw_results=True))
    assert result.raw_output["id"] == "resp-1"
