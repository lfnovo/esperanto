"""Score migration for rerankers that return bounded relevance scores."""

import json
import warnings

import httpx
import pytest

from esperanto import AIFactory
from esperanto.providers.reranker.base import RerankerModel


@pytest.fixture(params=["cohere", "jina", "voyage"])
def provider(request):
    return request.param


@pytest.mark.parametrize("normalize", [None, True, False])
async def test_provider_scores(provider, normalize, monkeypatch):
    docs = ["a", "b", "c"]
    order = [2, 0, 1]

    def respond(request):
        body = json.loads(request.content)
        assert "normalize_scores" not in body
        limit = body["top_k" if provider == "voyage" else "top_n"]
        scores = [0.91, 0.90, 0.89] if body["query"] == "q" else [0.02] * 3
        rows = [
            {"index": index, "relevance_score": score}
            for index, score in zip(order, scores)
        ]
        if len(body["documents"]) == 1:
            rows = [{"index": 0, "relevance_score": 0.02}]
        key = "data" if provider == "voyage" else "results"
        return httpx.Response(200, json={key: rows[:limit]})

    def clients(self):
        self.client = httpx.Client(transport=httpx.MockTransport(respond))
        self.async_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))

    monkeypatch.setattr(RerankerModel, "_create_http_clients", clients)
    config = {"api_key": "test"}
    if normalize is not None:
        config["normalize_scores"] = normalize

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        model = AIFactory.create_reranker(provider, "test", config=config)
        expected_warnings = int(normalize is None)
        assert len(caught) == expected_warnings
        if caught:
            assert caught[0].category is DeprecationWarning
            assert "3.0" in str(caught[0].message)
            assert "normalize_scores" in str(caught[0].message)
            assert caught[0].filename == __file__

        try:
            for response in (
                model.rerank("weak", ["a"]),
                await model.arerank("weak", ["a"]),
            ):
                assert response.results[0].relevance_score == (0.02 if normalize is False else 0.5)

            for query, limit, raw, scaled in [
                ("q", None, [0.91, 0.90, 0.89], [1.0, 0.5, 0.0]),
                ("q", 2, [0.91, 0.90], [1.0, 0.0]),
                ("q", 1, [0.91], [0.5]),
                ("tie", 2, [0.02, 0.02], [0.5, 0.5]),
            ]:
                for response in (
                    model.rerank(query, docs, top_k=limit),
                    await model.arerank(query, docs, top_k=limit),
                ):
                    rows = response.results
                    assert [r.index for r in rows] == order[:limit]
                    assert [r.document for r in rows] == [docs[i] for i in order[:limit]]
                    values = [r.relevance_score for r in rows]
                    assert values == (raw if normalize is False else pytest.approx(scaled))
        finally:
            model.client.close()
            await model.async_client.aclose()
        assert len(caught) == expected_warnings


def test_normalize_scores_requires_boolean(provider):
    with pytest.raises(TypeError, match="normalize_scores"):
        AIFactory.create_reranker(
            provider, "test", config={"api_key": "test", "normalize_scores": "false"}
        )
