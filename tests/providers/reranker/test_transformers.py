"""Comprehensive tests for universal Transformers reranker provider with 4-strategy architecture."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from esperanto.common_types.reranker import RerankResponse
from esperanto.providers.reranker.transformers import TransformersRerankerModel


@pytest.fixture(autouse=True)
def offline_device(monkeypatch):
    """Mocked loaders should work even when hardware detection is unavailable."""
    from esperanto.providers.reranker import transformers

    if transformers.torch is None:
        monkeypatch.setattr(TransformersRerankerModel, "_detect_device", lambda self: "cpu")


class TestTransformersRerankerStrategyDetection:
    """Test strategy detection logic."""

    def test_strategy_detection_qwen_models(self):
        """Test strategy detection for Qwen models (causal_lm)."""
        with patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True):
            reranker = object.__new__(TransformersRerankerModel)
            
            test_cases = [
                "Qwen/Qwen3-Reranker-4B",
                "Qwen/Qwen3-Reranker-0.6B",
                "Qwen/SomeOtherReranker"
            ]
            
            for model_name in test_cases:
                strategy = reranker._get_model_strategy(model_name)
                assert strategy == "causal_lm", f"Failed for {model_name}"

    def test_strategy_detection_cross_encoder_models(self):
        """Test strategy detection for CrossEncoder models (sentence_transformers)."""
        with patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True):
            reranker = object.__new__(TransformersRerankerModel)
            
            test_cases = [
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
                "cross-encoder/ms-marco-electra-base",
                "cross-encoder/anything-else"
            ]
            
            for model_name in test_cases:
                strategy = reranker._get_model_strategy(model_name)
                assert strategy == "sentence_transformers", f"Failed for {model_name}"

    def test_strategy_detection_baai_models(self):
        """Test strategy detection for BAAI models (sentence_transformers)."""
        with patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True):
            reranker = object.__new__(TransformersRerankerModel)
            
            test_cases = [
                "BAAI/bge-reranker-base",
                "BAAI/bge-reranker-large",
                "BAAI/bge-reranker-anything"
            ]
            
            for model_name in test_cases:
                strategy = reranker._get_model_strategy(model_name)
                assert strategy == "sentence_transformers", f"Failed for {model_name}"

    def test_strategy_detection_jina_models(self):
        """Test strategy detection for Jina models (sequence_classification)."""
        with patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True):
            reranker = object.__new__(TransformersRerankerModel)
            
            test_cases = [
                "jinaai/jina-reranker-v2-base-multilingual",
                "jinaai/jina-reranker-v1-base-en",
                "jinaai/jina-reranker-anything"
            ]
            
            for model_name in test_cases:
                strategy = reranker._get_model_strategy(model_name)
                assert strategy == "sequence_classification", f"Failed for {model_name}"

    def test_strategy_detection_mixedbread_models(self):
        """Test strategy detection for Mixedbread models (both v1 and v2)."""
        with patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True):
            reranker = object.__new__(TransformersRerankerModel)
            
            # v1 models -> sentence_transformers
            v1_cases = [
                "mixedbread-ai/mxbai-rerank-base-v1",
                "mixedbread-ai/mxbai-rerank-large-v1",
                "mixedbread-ai/mxbai-rerank-xsmall-v1"
            ]
            
            for model_name in v1_cases:
                strategy = reranker._get_model_strategy(model_name)
                assert strategy == "sentence_transformers", f"Failed for {model_name}"
            
            # v2 models -> mixedbread_v2
            v2_cases = [
                "mixedbread-ai/mxbai-rerank-base-v2",
                "mixedbread-ai/mxbai-rerank-large-v2"
            ]
            
            for model_name in v2_cases:
                strategy = reranker._get_model_strategy(model_name)
                assert strategy == "mixedbread_v2", f"Failed for {model_name}"

    @patch("esperanto.providers.reranker.transformers.AutoConfig")
    def test_strategy_detection_unsupported_model(self, mock_config):
        """Test that unsupported models raise appropriate error."""
        mock_config.from_pretrained.side_effect = OSError
        with patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True):
            reranker = object.__new__(TransformersRerankerModel)
            
            with pytest.raises(ValueError, match="Could not detect reranker strategy"):
                reranker._get_model_strategy("unsupported/random-model")


class TestTransformersRerankerCausalLMStrategy:
    """Test causal LM strategy (Qwen models)."""

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    @patch('esperanto.providers.reranker.transformers.torch')
    @patch('esperanto.providers.reranker.transformers.AutoTokenizer')
    @patch('esperanto.providers.reranker.transformers.AutoModelForCausalLM')
    def test_causal_lm_initialization(self, mock_model_class, mock_tokenizer_class, mock_torch):
        """Test initialization for causal LM strategy."""
        # Mock torch components
        mock_torch.cuda.is_available.return_value = False
        mock_torch.backends.mps.is_available.return_value = False
        
        # Mock tokenizer
        mock_tokenizer = Mock()
        mock_tokenizer.convert_tokens_to_ids.side_effect = lambda token: 100 if token == "yes" else 200
        mock_tokenizer.decode.return_value = "decoded_text"
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        # Mock model
        mock_model = Mock()
        mock_model_class.from_pretrained.return_value = mock_model
        
        # Create reranker instance
        reranker = TransformersRerankerModel(model_name="Qwen/Qwen3-Reranker-0.6B")
        
        # Verify strategy detection
        assert reranker.strategy == "causal_lm"
        
        # Verify Qwen-specific setup
        assert hasattr(reranker, 'token_true_id')
        assert hasattr(reranker, 'token_false_id')
        assert hasattr(reranker, 'prefix')
        assert hasattr(reranker, 'suffix')
        assert reranker.token_true_id == 100
        assert reranker.token_false_id == 200

    def test_format_instruction(self):
        """Test Qwen instruction formatting."""
        with patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True):
            reranker = object.__new__(TransformersRerankerModel)
            
            # Test with custom instruction
            formatted = reranker._format_instruction("Custom instruction", "test query", "test doc")
            expected = "<Instruct>: Custom instruction\n<Query>: test query\n<Document>: test doc"
            assert formatted == expected
            
            # Test with None instruction (default)
            formatted = reranker._format_instruction(None, "test query", "test doc")
            expected = "<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: test query\n<Document>: test doc"
            assert formatted == expected

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    def test_causal_lm_rerank_functionality(self):
        """Test reranking functionality for causal LM strategy."""
        with patch('esperanto.providers.reranker.transformers.torch'), \
             patch('esperanto.providers.reranker.transformers.AutoTokenizer'), \
             patch('esperanto.providers.reranker.transformers.AutoModelForCausalLM'):
            
            mock_tokenizer = Mock()
            mock_tokenizer.convert_tokens_to_ids.side_effect = lambda token: 100 if token == "yes" else 200
            mock_tokenizer.decode.return_value = "decoded_text"
            
            with patch('esperanto.providers.reranker.transformers.AutoTokenizer.from_pretrained', return_value=mock_tokenizer), \
                 patch('esperanto.providers.reranker.transformers.AutoModelForCausalLM.from_pretrained'):
                
                reranker = TransformersRerankerModel(model_name="Qwen/Qwen3-Reranker-0.6B")
                
                # Mock the scoring method
                with patch.object(reranker, '_score_all_pairs', return_value=[0.8, 0.3, 0.6]):
                    query = "What is machine learning?"
                    documents = [
                        "Machine learning is a subset of AI.",
                        "The weather is nice today.",
                        "Python is used in ML."
                    ]
                    
                    result = reranker.rerank(query, documents, top_k=2)
                    
                    assert isinstance(result, RerankResponse)
                    assert result.model == "Qwen/Qwen3-Reranker-0.6B"
                    assert len(result.results) == 2
                    assert result.results[0].document == documents[0]  # Highest score
                    assert result.results[1].document == documents[2]  # Second highest


class TestTransformersRerankerSentenceTransformersStrategy:
    """Test sentence transformers strategy (CrossEncoder, BAAI, Mixedbread v1)."""

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    @patch('esperanto.providers.reranker.transformers.SENTENCE_TRANSFORMERS_AVAILABLE', True)
    @patch('esperanto.providers.reranker.transformers.CrossEncoder')
    def test_sentence_transformers_initialization(self, mock_cross_encoder):
        """Test initialization for sentence transformers strategy."""
        mock_model = Mock()
        mock_cross_encoder.return_value = mock_model
        
        reranker = TransformersRerankerModel(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
        
        assert reranker.strategy == "sentence_transformers"
        assert reranker.model == mock_model
        mock_cross_encoder.assert_called_once_with("cross-encoder/ms-marco-MiniLM-L-6-v2", device=reranker.device)

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    @patch('esperanto.providers.reranker.transformers.SENTENCE_TRANSFORMERS_AVAILABLE', False)
    def test_sentence_transformers_not_available(self):
        """Test error when sentence_transformers is not available."""
        with pytest.raises(ImportError, match="sentence-transformers library not available"):
            TransformersRerankerModel(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    @patch('esperanto.providers.reranker.transformers.SENTENCE_TRANSFORMERS_AVAILABLE', True)
    @patch('esperanto.providers.reranker.transformers.CrossEncoder')
    def test_sentence_transformers_rerank_functionality(self, mock_cross_encoder):
        """Test reranking functionality for sentence transformers strategy."""
        # Mock CrossEncoder.rank() method response
        mock_model = Mock()
        mock_model.rank.return_value = [
            {'corpus_id': 0, 'score': 0.8},
            {'corpus_id': 2, 'score': 0.6},
            {'corpus_id': 1, 'score': 0.3}
        ]
        mock_cross_encoder.return_value = mock_model
        
        reranker = TransformersRerankerModel(model_name="BAAI/bge-reranker-base")
        
        query = "What is machine learning?"
        documents = [
            "Machine learning is a subset of AI.",
            "The weather is nice today.",
            "Python is used in ML."
        ]
        
        result = reranker.rerank(query, documents, top_k=2)
        
        assert isinstance(result, RerankResponse)
        assert result.model == "BAAI/bge-reranker-base"
        assert len(result.results) == 2
        
        # Verify CrossEncoder.rank was called correctly
        mock_model.rank.assert_called_once_with(query, documents)


class TestTransformersRerankerSequenceClassificationStrategy:
    """Test sequence classification strategy (Jina models)."""

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    @patch('esperanto.providers.reranker.transformers.AutoModelForSequenceClassification')
    @patch('esperanto.providers.reranker.transformers.AutoTokenizer')
    def test_sequence_classification_initialization(self, mock_tokenizer_class, mock_model_class):
        """Test initialization for sequence classification strategy."""
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_model_class.from_pretrained.return_value = mock_model
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        reranker = TransformersRerankerModel(model_name="jinaai/jina-reranker-v2-base-multilingual")
        
        assert reranker.strategy == "sequence_classification"
        assert reranker.model == mock_model
        assert reranker.tokenizer == mock_tokenizer

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    @patch('esperanto.providers.reranker.transformers.AutoModelForSequenceClassification')
    @patch('esperanto.providers.reranker.transformers.AutoTokenizer')
    def test_sequence_classification_rerank_functionality(self, mock_tokenizer_class, mock_model_class):
        """Test reranking functionality for sequence classification strategy."""
        # Mock model and tokenizer
        mock_model = Mock()
        torch = pytest.importorskip("torch")
        mock_model.compute_score.return_value = torch.tensor([0.8, 0.3, 0.6])
        mock_tokenizer = Mock()
        mock_model_class.from_pretrained.return_value = mock_model
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        reranker = TransformersRerankerModel(model_name="jinaai/jina-reranker-v2-base-multilingual")
        
        query = "What is machine learning?"
        documents = [
            "Machine learning is a subset of AI.",
            "The weather is nice today.",
            "Python is used in ML."
        ]
        
        result = reranker.rerank(query, documents, top_k=2)
        
        assert isinstance(result, RerankResponse)
        assert result.model == "jinaai/jina-reranker-v2-base-multilingual"
        assert len(result.results) == 2
        
        # Verify compute_score was called with correct pairs
        expected_pairs = [[query, doc] for doc in documents]
        mock_model.compute_score.assert_called_once_with(expected_pairs, max_length=1024)


class TestTransformersRerankerMixedbreadV2Strategy:
    """Test mixedbread v2 strategy."""

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    @patch('esperanto.providers.reranker.transformers.MXBAI_AVAILABLE', True)
    def test_mixedbread_v2_initialization(self):
        """Test initialization for mixedbread v2 strategy."""
        with patch('esperanto.providers.reranker.transformers.MxbaiRerankV2') as mock_mxbai:
            mock_model = Mock()
            mock_mxbai.return_value = mock_model
            
            reranker = TransformersRerankerModel(model_name="mixedbread-ai/mxbai-rerank-base-v2")
            
            assert reranker.strategy == "mixedbread_v2"
            assert reranker.model == mock_model
            mock_mxbai.assert_called_once_with("mixedbread-ai/mxbai-rerank-base-v2")

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    def test_mixedbread_v2_not_available(self):
        """Test error when mxbai-rerank library is not available."""
        with patch("esperanto.providers.reranker.transformers.MXBAI_AVAILABLE", False):
            with pytest.raises(ImportError, match=r"esperanto\[transformers\]"):
                TransformersRerankerModel(model_name="mixedbread-ai/mxbai-rerank-base-v2")

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    @patch('esperanto.providers.reranker.transformers.MXBAI_AVAILABLE', True)
    def test_mixedbread_v2_rerank_functionality(self):
        """Test reranking functionality for mixedbread v2 strategy."""
        with patch('esperanto.providers.reranker.transformers.MxbaiRerankV2') as mock_mxbai:
            mock_model = Mock()
            mock_model.rank.return_value = [
                SimpleNamespace(corpus_id=0, score=0.8),
                SimpleNamespace(corpus_id=2, score=0.6),
                SimpleNamespace(corpus_id=1, score=0.3),
            ]
            mock_mxbai.return_value = mock_model
            
            reranker = TransformersRerankerModel(model_name="mixedbread-ai/mxbai-rerank-large-v2")
            
            query = "What is machine learning?"
            documents = [
                "Machine learning is a subset of AI.",
                "The weather is nice today.",
                "Python is used in ML."
            ]
            
            result = reranker.rerank(query, documents, top_k=2)
            
            assert isinstance(result, RerankResponse)
            assert result.model == "mixedbread-ai/mxbai-rerank-large-v2"
            assert len(result.results) == 2
            
            # Verify rank was called correctly
            mock_model.rank.assert_called_once_with(
                query, documents, return_documents=True, top_k=len(documents)
            )


class TestTransformersRerankerUniversalFunctionality:
    """Test universal functionality across all strategies."""

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    def test_models_property_includes_all_strategies(self):
        """Test that models property includes representatives from all strategies."""
        with patch('esperanto.providers.reranker.transformers.torch'), \
             patch('esperanto.providers.reranker.transformers.AutoTokenizer'), \
             patch('esperanto.providers.reranker.transformers.AutoModelForCausalLM'):
            
            mock_tokenizer = Mock()
            mock_tokenizer.convert_tokens_to_ids.side_effect = lambda token: 100 if token == "yes" else 200
            mock_tokenizer.decode.return_value = "decoded_text"
            
            with patch('esperanto.providers.reranker.transformers.AutoTokenizer.from_pretrained', return_value=mock_tokenizer), \
                 patch('esperanto.providers.reranker.transformers.AutoModelForCausalLM.from_pretrained'):
                
                reranker = TransformersRerankerModel(model_name="Qwen/Qwen3-Reranker-4B")
                models = reranker.models
                
                model_ids = [m.id for m in models]
                
                # Check representatives from each strategy
                assert "Qwen/Qwen3-Reranker-4B" in model_ids  # causal_lm
                assert "cross-encoder/ms-marco-MiniLM-L-6-v2" in model_ids  # sentence_transformers
                assert "BAAI/bge-reranker-base" in model_ids  # sentence_transformers
                assert "jinaai/jina-reranker-v2-base-multilingual" in model_ids  # sequence_classification
                assert "mixedbread-ai/mxbai-rerank-base-v2" in model_ids  # mixedbread_v2

                # Model type is None when not explicitly provided by the API
                assert all(model.type is None for model in models)

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    def test_async_rerank_functionality(self):
        """Test async rerank method."""
        with patch('esperanto.providers.reranker.transformers.torch'), \
             patch('esperanto.providers.reranker.transformers.AutoTokenizer'), \
             patch('esperanto.providers.reranker.transformers.AutoModelForCausalLM'):
            
            mock_tokenizer = Mock()
            mock_tokenizer.convert_tokens_to_ids.side_effect = lambda token: 100 if token == "yes" else 200
            mock_tokenizer.decode.return_value = "decoded_text"
            
            with patch('esperanto.providers.reranker.transformers.AutoTokenizer.from_pretrained', return_value=mock_tokenizer), \
                 patch('esperanto.providers.reranker.transformers.AutoModelForCausalLM.from_pretrained'):
                
                reranker = TransformersRerankerModel(model_name="Qwen/Qwen3-Reranker-4B")
                
                # Mock the sync rerank method
                mock_result = RerankResponse(
                    results=[],
                    model="Qwen/Qwen3-Reranker-4B",
                    usage=None
                )
                
                with patch.object(reranker, 'rerank', return_value=mock_result) as mock_rerank:
                    import asyncio
                    
                    async def test_async():
                        result = await reranker.arerank("test", ["doc1", "doc2"])
                        return result
                    
                    result = asyncio.run(test_async())
                    
                    assert result == mock_result
                    mock_rerank.assert_called_once()

    def test_provider_property(self):
        """Test provider property."""
        with patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True):
            reranker = object.__new__(TransformersRerankerModel)
            assert reranker.provider == "transformers"

    def test_default_model(self):
        """Test default model property.""" 
        with patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True):
            reranker = object.__new__(TransformersRerankerModel)
            assert reranker._get_default_model() == "Qwen/Qwen3-Reranker-4B"

    def test_transformers_not_available(self):
        """Test handling when transformers library is not available."""
        with patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', False):
            with pytest.raises(ImportError, match="Transformers library not installed"):
                TransformersRerankerModel(model_name="any-model")

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    def test_langchain_integration(self):
        """Test LangChain integration works."""
        with patch('esperanto.providers.reranker.transformers.torch'), \
             patch('esperanto.providers.reranker.transformers.AutoTokenizer'), \
             patch('esperanto.providers.reranker.transformers.AutoModelForCausalLM'):
            
            mock_tokenizer = Mock()
            mock_tokenizer.convert_tokens_to_ids.side_effect = lambda token: 100 if token == "yes" else 200
            mock_tokenizer.decode.return_value = "decoded_text"
            
            with patch('esperanto.providers.reranker.transformers.AutoTokenizer.from_pretrained', return_value=mock_tokenizer), \
                 patch('esperanto.providers.reranker.transformers.AutoModelForCausalLM.from_pretrained'):
                
                reranker = TransformersRerankerModel(model_name="Qwen/Qwen3-Reranker-4B")
                
                # Test that to_langchain returns a wrapper
                langchain_reranker = reranker.to_langchain()
                assert langchain_reranker is not None
                assert hasattr(langchain_reranker, 'compress_documents')


@pytest.fixture
def stub_reranker():
    with (
        patch("esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE", True),
        patch.object(TransformersRerankerModel, "_load_model"),
    ):
        reranker = TransformersRerankerModel(model_name="local/checkpoint", device="cpu")
    reranker.model = Mock()
    return reranker


@pytest.mark.parametrize("method", ["rerank", "arerank"])
@pytest.mark.parametrize(
    "strategy",
    ["sentence_transformers", "sequence_classification", "causal_lm", "mixedbread_v2"],
)
async def test_error_handling_in_score_all_pairs(stub_reranker, method, strategy):
    error = RuntimeError("scoring failed")
    stub_reranker.strategy = strategy
    stub_reranker.model.rank.side_effect = error
    stub_reranker.model.compute_score.side_effect = error
    stub_reranker._process_inputs = Mock(side_effect=error)
    handlers = logging.getLogger().handlers.copy()
    with patch("logging.warning") as warning, pytest.raises(RuntimeError) as exc:
        if method == "arerank":
            await stub_reranker.arerank("q", ["a", "b"])
        else:
            stub_reranker.rerank("q", ["a", "b"])
    assert exc.value.__cause__ is error
    assert "local/checkpoint" in str(exc.value)
    assert strategy in str(exc.value)
    warning.assert_not_called()
    assert logging.getLogger().handlers == handlers


@pytest.mark.parametrize(
    "indices", [[None, 1], [-1, 1], [0, 2], [0, 0], [1], [False, 1]]
)
def test_mixedbread_invalid_indices(stub_reranker, indices):
    stub_reranker.strategy = "mixedbread_v2"
    stub_reranker.model.rank.return_value = [
        SimpleNamespace(score=0.5)
        if idx is None
        else SimpleNamespace(index=idx, score=0.5)
        for idx in indices
    ]
    with pytest.raises(RuntimeError, match="mixedbread_v2") as exc:
        stub_reranker.rerank("q", ["a", "b"])
    assert isinstance(exc.value.__cause__, ValueError)


def test_mixedbread_rank_result_index(stub_reranker):
    stub_reranker.strategy = "mixedbread_v2"
    stub_reranker.model.rank.return_value = [
        SimpleNamespace(index=1, score=0.9),
        SimpleNamespace(index=0, score=0.1),
    ]
    result = stub_reranker.rerank("q", ["a", "b"])
    assert [(r.index, r.relevance_score) for r in result.results] == [
        (1, 1.0),
        (0, 0.0),
    ]


@pytest.mark.parametrize("scores", [[0.1], [0.2, float("nan")]])
def test_invalid_score_vector(stub_reranker, scores):
    stub_reranker.strategy = "sequence_classification"
    stub_reranker.model.compute_score.return_value = scores
    with pytest.raises(RuntimeError, match="sequence_classification"):
        stub_reranker.rerank("q", ["a", "b"])


def test_generic_sequence_classifier_uses_cross_encoder():
    with (
        patch("esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE", True),
        patch(
            "esperanto.providers.reranker.transformers.SENTENCE_TRANSFORMERS_AVAILABLE",
            True,
        ),
        patch("esperanto.providers.reranker.transformers.AutoConfig") as config,
        patch("esperanto.providers.reranker.transformers.CrossEncoder") as encoder,
    ):
        config.from_pretrained.return_value.architectures = [
            "BertForSequenceClassification"
        ]
        encoder.return_value.rank.return_value = [
            {"corpus_id": 1, "score": 0.8},
            {"corpus_id": 0, "score": 0.2},
        ]
        model = TransformersRerankerModel(model_name="local/bert", device="cpu")
        result = model.rerank("q", ["a", "b"])
    encoder.assert_called_once_with("local/bert", device="cpu")
    assert [(r.index, r.relevance_score) for r in result.results] == [
        (1, 1.0),
        (0, 0.0),
    ]


def test_jina_without_compute_score_fails_at_load():
    with (
        patch("esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE", True),
        patch(
            "esperanto.providers.reranker.transformers.AutoModelForSequenceClassification"
        ) as loader,
        patch("esperanto.providers.reranker.transformers.AutoTokenizer"),
    ):
        loader.from_pretrained.return_value = Mock(spec=["to", "eval"])
        with pytest.raises(
            ValueError, match="jinaai/jina-reranker-v2.*trust_remote_code"
        ):
            TransformersRerankerModel(
                model_name="jinaai/jina-reranker-v2", device="cpu"
            )


class TestTransformersRerankerInputValidation:
    """Test input validation across all strategies."""

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    def test_input_validation(self):
        """Test input validation works correctly."""
        with patch('esperanto.providers.reranker.transformers.torch'), \
             patch('esperanto.providers.reranker.transformers.AutoTokenizer'), \
             patch('esperanto.providers.reranker.transformers.AutoModelForCausalLM'):
            
            mock_tokenizer = Mock()
            mock_tokenizer.convert_tokens_to_ids.side_effect = lambda token: 100 if token == "yes" else 200
            mock_tokenizer.decode.return_value = "decoded_text"
            
            with patch('esperanto.providers.reranker.transformers.AutoTokenizer.from_pretrained', return_value=mock_tokenizer), \
                 patch('esperanto.providers.reranker.transformers.AutoModelForCausalLM.from_pretrained'):
                
                reranker = TransformersRerankerModel(model_name="Qwen/Qwen3-Reranker-4B")
                
                # Test empty query
                with pytest.raises(ValueError, match="Query cannot be empty"):
                    reranker.rerank("", ["doc1"])
                
                # Test empty documents
                with pytest.raises(ValueError, match="Documents list cannot be empty"):
                    reranker.rerank("query", [])
                
                # Test invalid top_k
                with pytest.raises(ValueError, match="top_k must be positive"):
                    reranker.rerank("query", ["doc1"], top_k=0)

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True)
    def test_model_name_validation(self):
        """Test model name validation for security."""
        with patch('esperanto.providers.reranker.transformers.torch'), \
             patch('esperanto.providers.reranker.transformers.AutoTokenizer'), \
             patch('esperanto.providers.reranker.transformers.AutoModelForCausalLM'):
            
            # Test path traversal attempt
            with pytest.raises(ValueError, match="Invalid model name format"):
                TransformersRerankerModel(model_name="../malicious/model")
            
            # Test invalid characters
            with pytest.raises(ValueError, match="Model name contains invalid characters"):
                TransformersRerankerModel(model_name="model@name")
            
            # Test suspicious patterns (semicolon gets caught as invalid character first)
            with pytest.raises(ValueError, match="Model name contains invalid characters"):
                TransformersRerankerModel(model_name="model;rm -rf /")

    @patch('esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE', True) 
    def test_trust_remote_code_parameter(self):
        """Test trust_remote_code parameter handling."""
        with patch('esperanto.providers.reranker.transformers.AutoModelForSequenceClassification') as mock_model_class, \
             patch('esperanto.providers.reranker.transformers.AutoTokenizer'):
            
            mock_model = Mock()
            Mock() 
            mock_model_class.from_pretrained.return_value = mock_model
            
            # Test default (False)
            TransformersRerankerModel(model_name="jinaai/jina-reranker-v2-base-multilingual")
            
            # Verify trust_remote_code=False was used
            mock_model_class.from_pretrained.assert_called_with(
                "jinaai/jina-reranker-v2-base-multilingual",
                dtype="auto",
                trust_remote_code=False,
                cache_dir=None
            )
            
            # Test explicit True
            mock_model_class.reset_mock()
            TransformersRerankerModel(
                model_name="jinaai/jina-reranker-v2-base-multilingual",
                trust_remote_code=True
            )
            
            # Verify trust_remote_code=True was used
            mock_model_class.from_pretrained.assert_called_with(
                "jinaai/jina-reranker-v2-base-multilingual", 
                dtype="auto",
                trust_remote_code=True,
                cache_dir=None
            )


def _environ():
    """os.environ without TOKENIZERS_PARALLELISM, which the reranker sets on purpose."""
    import os

    return {k: v for k, v in os.environ.items() if k != "TOKENIZERS_PARALLELISM"}


class TestTransformersRerankerCacheDir:
    """cache_dir reaches every loader and leaves os.environ alone."""

    @patch("esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE", True)
    @patch(
        "esperanto.providers.reranker.transformers.SENTENCE_TRANSFORMERS_AVAILABLE",
        True,
    )
    @patch("esperanto.providers.reranker.transformers.CrossEncoder")
    def test_cross_encoder_gets_cache_folder(self, mock_cross_encoder):
        environ = _environ()
        TransformersRerankerModel(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
            device="cpu",
            cache_dir="/tmp/esperanto-cache",
        )

        mock_cross_encoder.assert_called_once_with(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            device="cpu",
            cache_folder="/tmp/esperanto-cache",
        )
        assert _environ() == environ

    @patch("esperanto.providers.reranker.transformers.TRANSFORMERS_AVAILABLE", True)
    @patch("esperanto.providers.reranker.transformers.MXBAI_AVAILABLE", True)
    @patch("esperanto.providers.reranker.transformers.MxbaiRerankV2")
    def test_mixedbread_v2_gets_cache_dir(self, mock_mxbai):
        environ = _environ()
        TransformersRerankerModel(
            model_name="mixedbread-ai/mxbai-rerank-base-v2",
            device="cpu",
            cache_dir="/tmp/esperanto-cache",
        )

        mock_mxbai.assert_called_once_with(
            "mixedbread-ai/mxbai-rerank-base-v2",
            cache_dir="/tmp/esperanto-cache",
            tokenizer_kwargs={"cache_dir": "/tmp/esperanto-cache"},
        )
        assert _environ() == environ
