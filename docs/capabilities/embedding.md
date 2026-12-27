# Embedding Models

## Overview

Embedding models convert text into high-dimensional vectors that capture semantic meaning. These vectors enable similarity search, clustering, classification, and other vector-based operations essential for modern AI applications.

## Common Use Cases

- **Semantic Search**: Find documents similar to a query based on meaning
- **Recommendation Systems**: Match users with relevant content
- **Clustering & Classification**: Group similar texts, categorize documents
- **Retrieval-Augmented Generation (RAG)**: Provide context to LLMs

## Interface

### Creating an Embedding Model

```python
from esperanto.factory import AIFactory

# Basic usage
embedder = AIFactory.create_embedding(
    provider="openai",
    model_name="text-embedding-3-small"
)

# With configuration
embedder = AIFactory.create_embedding(
    provider="jina",
    model_name="jina-embeddings-v3",
    config={
        "timeout": 60.0,
        "embed_batch_size": 32
    }
)
```

### Core Methods

#### `embed(texts)`

Synchronous embedding generation.

```python
texts = [
    "Machine learning is a subset of AI",
    "Deep learning uses neural networks"
]

vectors = embedder.embed(texts)
```

#### `aembed(texts)`

Asynchronous embedding generation (identical interface to `embed`).

```python
vectors = await embedder.aembed(texts)
```

## Parameters

### Common Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `timeout` | float | 60.0 (`openai-compatible`: 120.0) | Request timeout in seconds |
| `embed_batch_size` | int | Provider maximum | Texts to send per API request. Clamped to the provider's ceiling; values ≤ 0 raise `ValueError`. See [Automatic Batching](#automatic-batching). |

### Automatic Batching

Embedding providers cap how many texts a single request may contain (OpenAI 2048,
Voyage 1000, Cohere/OpenRouter 96, Mistral 64, Google 250, Vertex 25, …). Esperanto
**batches automatically**: `embed()` / `aembed()` split a large input into
sequential requests under the provider's limit and concatenate the results in
input order, so the same code works when you switch providers. Empty input makes
zero API calls.

Lower the batch size per model with `config={"embed_batch_size": N}` (e.g. to stay
under a token budget). `N` is clamped to the provider maximum — you can never
exceed the API's hard limit — and `N <= 0` raises `ValueError`. Local providers
with no cap (Ollama) send everything in one request unless you set a size.

An [OpenAI-compatible profile](../providers/openai-compatible.md#multi-modality-profiles)
can declare `max_embed_batch_size=32` (or another positive integer) for an
endpoint with a smaller limit. Without this field the adapter keeps its
2048-text ceiling. `embed_batch_size` can still lower the effective batch size,
but cannot exceed the profile's ceiling.

### Input Format

```python
# List of strings
texts = ["First text", "Second text", "Third text"]

# Single string (automatically converted to list)
text = "Single text to embed"
```

## Response Structure

Both `embed()` and `aembed()` return a list of vectors (`List[List[float]]`).

```python
vectors = embedder.embed(["First text", "Second text"])
first_vector = vectors[0]
```

OpenAI, OpenAI-compatible, Azure, Jina, Mistral, OpenRouter and Voyage must
return one row per input in each batch. Esperanto uses the rows' zero-based
`index` fields to restore input order. If all rows omit `index`, it keeps
the response order. A wrong row count or missing, duplicate, non-integer or
out-of-range indices in an indexed batch raise `RuntimeError`.

## Task-Aware Embeddings

Esperanto supports task-specific optimization through one setting. Some providers support it natively, and Transformers emulates it. The others ignore it.

### Available Task Types

```python
from esperanto.common_types.task_type import EmbeddingTaskType

# Task types
EmbeddingTaskType.RETRIEVAL_QUERY        # Search queries
EmbeddingTaskType.RETRIEVAL_DOCUMENT     # Documents to store
EmbeddingTaskType.SIMILARITY             # General text similarity
EmbeddingTaskType.CLASSIFICATION         # Text classification
EmbeddingTaskType.CLUSTERING             # Document clustering
EmbeddingTaskType.CODE_RETRIEVAL         # Code search
EmbeddingTaskType.QUESTION_ANSWERING     # Q&A optimization
EmbeddingTaskType.FACT_VERIFICATION      # Fact checking
```

### Using Task Types

```python
embedder = AIFactory.create_embedding(
    provider="jina",
    model_name="jina-embeddings-v3",
    config={
        "task_type": EmbeddingTaskType.RETRIEVAL_QUERY
    }
)

# Or per-request
query_vector = embedder.embed(
    ["What is machine learning?"],
    task_type=EmbeddingTaskType.RETRIEVAL_QUERY
)
```

### Provider Support

| Feature | Native Support | Emulated Support |
|---------|---------------|------------------|
| Task Types | Jina, Google, Vertex, Voyage, Cohere | Transformers |
| Late Chunking | Jina | Transformers |
| Truncate at Max Length | Jina | Transformers |
| Output Dimensions | All API providers (the model must support it) | Transformers |

→ **See [Task-Aware Embeddings Guide](../advanced/task-aware-embeddings.md)** for detailed information.

## Advanced Features

### Output Dimensions

Control vector size for some providers:

```python
embedder = AIFactory.create_embedding(
    provider="jina",
    model_name="jina-embeddings-v3",
    config={"output_dimensions": 512}  # Default: 1024
)
```

**Supported**: API providers forward this setting, and the model must support custom dimensions. Transformers reduces or pads the vectors locally.

### Late Chunking

Improve long-context embeddings:

```python
embedder = AIFactory.create_embedding(
    provider="jina",
    model_name="jina-embeddings-v3",
    config={"late_chunking": True}
)
```

Jina handles late chunking natively. With `late_chunking=True`, Transformers
splits each text locally and averages its chunk vectors, returning one vector
per input in the original order. An inconsistent vector count raises
`RuntimeError`.

If you previously embedded multiple texts at a time with Transformers and
late chunking enabled, earlier versions could mix chunks across documents.
[Check existing indexes and re-embed affected documents](../providers/transformers.md#late-chunking)
using the original texts, model and settings.

With Jina and Transformers, `late_chunking` and `truncate_at_max_length` can also
be given in one call, where they win over `config`:

```python
vectors = embedder.embed(texts, late_chunking=False)
```

### Unsupported Options

Only Jina and Transformers support `late_chunking` and
`truncate_at_max_length`. With any other provider, turning one on emits a
`UserWarning` that names the provider and the option, because the vectors may be
computed without it. `False` emits nothing. `None` means "not given": in a call,
the value in `config` still applies. Esperanto 3.0 will raise an error instead,
so remove the option or switch provider.

## Provider Selection

→ **See [Provider Comparison](../providers/README.md)** for detailed comparison and selection guide.

### Quick Provider Guide

- **OpenAI**: Industry standard, excellent quality, broad compatibility
- **Jina**: Advanced features (task types, late chunking, dimensions control)
- **Google**: Native task type support, competitive pricing
- **Voyage**: Specialized for retrieval, strong performance
- **Transformers** supports local embedding and late chunking without API calls.
- **Azure**: Enterprise compliance, private deployment
- **Ollama**: Local models, simple setup

## Examples

### Basic Embedding

```python
from esperanto.factory import AIFactory

embedder = AIFactory.create_embedding("openai", "text-embedding-3-small")

texts = [
    "Esperanto is a universal AI interface",
    "Machine learning models process data"
]

vectors = embedder.embed(texts)

print(f"Generated {len(vectors)} vectors")
print(f"Vector dimension: {len(vectors[0])}")
```

### Task-Optimized Search

```python
from esperanto.common_types.task_type import EmbeddingTaskType

# Embed documents
doc_embedder = AIFactory.create_embedding(
    "jina", "jina-embeddings-v3",
    config={"task_type": EmbeddingTaskType.RETRIEVAL_DOCUMENT}
)

documents = [
    "Python is a programming language",
    "JavaScript is used for web development",
    "Java is popular for enterprise applications"
]

doc_vectors = doc_embedder.embed(documents)

# Embed query
query_embedder = AIFactory.create_embedding(
    "jina", "jina-embeddings-v3",
    config={"task_type": EmbeddingTaskType.RETRIEVAL_QUERY}
)

query = ["Which language is best for web development?"]
query_vector = query_embedder.embed(query)

# Compute similarity (cosine similarity, etc.)
# ...
```

### Async Batch Processing

```python
embedder = AIFactory.create_embedding(
    "voyage", "voyage-2",
    config={"embed_batch_size": 50}
)

large_corpus = [...]  # Many documents

# Process asynchronously
vectors = await embedder.aembed(large_corpus)
```

### Dimensionality Control

```python
# Standard dimensions (1024)
embedder_full = AIFactory.create_embedding(
    "jina", "jina-embeddings-v3"
)

# Reduced dimensions (faster, less storage)
embedder_small = AIFactory.create_embedding(
    "jina", "jina-embeddings-v3",
    config={"output_dimensions": 256}
)

text = ["Sample text for embedding"]

full_vector = embedder_full.embed(text)
small_vector = embedder_small.embed(text)

print(f"Full: {len(full_vector[0])} dims")
print(f"Small: {len(small_vector[0])} dims")
```

## Similarity Computation

Esperanto returns raw vectors. Use standard libraries for similarity:

```python
import numpy as np

def cosine_similarity(vec1, vec2):
    """Compute cosine similarity between two vectors."""
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# Example
embedder = AIFactory.create_embedding("openai", "text-embedding-3-small")

texts = ["AI and machine learning", "Artificial intelligence research"]
response = embedder.embed(texts)

vec1 = response[0]
vec2 = response[1]

similarity = cosine_similarity(vec1, vec2)
print(f"Similarity: {similarity:.4f}")
```

## Advanced Topics

- **Task-Aware Embeddings**: [docs/advanced/task-aware-embeddings.md](../advanced/task-aware-embeddings.md)
- **Transformers Advanced Features**: [docs/advanced/transformers-features.md](../advanced/transformers-features.md)
- **Timeout Configuration**: [docs/advanced/timeout-configuration.md](../advanced/timeout-configuration.md)
- **Resource Management**: [docs/advanced/connection-resource-management.md](../advanced/connection-resource-management.md)

## See Also

- [Provider Setup Guides](../providers/README.md)
- [Reranking Models](./reranking.md)
- [Language Models](./llm.md)
