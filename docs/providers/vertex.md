# Vertex AI

## Overview

Vertex AI is Google Cloud's enterprise AI platform, providing access to Gemini models, embeddings, and text-to-speech capabilities with enterprise-grade security and scalability.

**Supported Capabilities:**

| Capability | Supported | Notes |
|------------|-----------|-------|
| Language Models (LLM) | ✅ | Gemini 3.8 Flash, Gemini 3.5 Flash-Lite |
| Embeddings | ✅ | text-embedding-004, text-multilingual-embedding-002 |
| Reranking | ❌ | Not available |
| Speech-to-Text | ❌ | Not available |
| Text-to-Speech | ✅ | Multi-speaker support, multiple voices |

**Official Documentation:** https://cloud.google.com/vertex-ai/docs

## Prerequisites

### Account Requirements
- Google Cloud account with billing enabled
- Vertex AI API enabled in your project
- Service account with appropriate permissions, or access to Application
  Default Credentials (ADC) or the `gcloud` CLI

### Getting Started
1. Create a Google Cloud Project at https://console.cloud.google.com
2. Enable the Vertex AI API
3. Create a service account with Vertex AI User role
4. Download the service account key JSON file, or authenticate with
   `gcloud auth application-default login`
5. Note your project ID and preferred location (region)

## Environment Variables

Cloud Text-to-Speech can require a quota project when using local user credentials.
Esperanto forwards the quota project supplied by Google credentials as
`x-goog-user-project` on native chat, embedding and speech requests.
Set [the quota project](https://docs.cloud.google.com/docs/quotas/set-quota-project)
separately from the resource project when needed. The caller needs the
`serviceusage.services.use` permission on the quota project.

`GOOGLE_CLOUD_QUOTA_PROJECT` works both with `google-auth` (via user ADC
credentials) and with the `gcloud` CLI fallback. When no `google-auth`
credentials object is loaded, Esperanto sends a nonempty
`GOOGLE_CLOUD_QUOTA_PROJECT` as `x-goog-user-project`. When `google-auth`
credentials are loaded, the header comes only from
`credentials.quota_project_id`.

```bash
# Optional: use a service-account key or another ADC source
GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account-key.json"

# Vertex AI project configuration (required)
VERTEX_PROJECT="your-project-id"

# Optional for user ADC or the gcloud CLI fallback. Use a project authorized for quota and billing.
# GOOGLE_CLOUD_QUOTA_PROJECT="your-quota-project-id"

# Optional: applies to language and embedding models; see "Default location" below
# VERTEX_LOCATION="global"
```

**Variable Priority:**
1. Direct parameters in config dictionary
2. Environment variables (`GOOGLE_APPLICATION_CREDENTIALS`, `VERTEX_PROJECT`, `VERTEX_LOCATION`)
3. Application Default Credentials, then the `gcloud` CLI as a last resort

**Default location:** without `vertex_location` or `VERTEX_LOCATION`, language
models use `global` and embedding models use `us-central1`. With `global` you
cannot control or know which region processes a request, so set the location when
that matters, and check that it serves your model.

**Endpoint by location:** language and embedding models pick the host
[Google documents](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/locations)
for the location, and `to_langchain()` sends requests to the same URL:

| `vertex_location` or `VERTEX_LOCATION` | Endpoint |
|---|---|
| A region, such as `us-central1` | `https://us-central1-aiplatform.googleapis.com/v1` |
| `global` | `https://aiplatform.googleapis.com/v1` |
| `us` or `eu` (multi-region) | `https://aiplatform.us.rep.googleapis.com/v1`, `https://aiplatform.eu.rep.googleapis.com/v1` |

Set `base_url` to use a proxy or gateway instead. It replaces the whole endpoint,
version included; `projects/.../locations/...` is still appended. Not every model
is available in every location.

When `google-auth` is installed, an invalid `GOOGLE_APPLICATION_CREDENTIALS`
setting raises an ADC error. Correct the file path or its contents to keep using
those credentials. To use the default ADC search instead, unset the variable;
if ADC fails, Esperanto warns and tries the `gcloud` CLI. Without `google-auth`,
Esperanto skips ADC and tries `gcloud` even when the variable is set.

## Quick Start

### Via Factory (Recommended)

```python
from esperanto.factory import AIFactory

# Language model
model = AIFactory.create_language("vertex", "gemini-3.8-flash")

# Embedding model
embedder = AIFactory.create_embedding("vertex", "text-embedding-004")

# Text-to-speech
speaker = AIFactory.create_text_to_speech("vertex", "default")
```

### Direct Instantiation

```python
from esperanto.providers.llm.vertex import VertexLanguageModel
from esperanto.providers.embedding.vertex import VertexEmbeddingModel
from esperanto.providers.tts.vertex import VertexTextToSpeechModel

# Language model
llm = VertexLanguageModel(
    model_name="gemini-3.8-flash",
    config={
        "vertex_project": "your-project-id",
        "vertex_location": "global",
        "credentials_file": "/path/to/service-account-key.json"
    }
)

# Embedding model
embedder = VertexEmbeddingModel(
    model_name="text-embedding-004",
    vertex_project="your-project-id",
    vertex_location="us-east5"
)

# Text-to-speech (without vertex_project, the project is read from the environment)
tts = VertexTextToSpeechModel(
    model_name="default",
    vertex_project="your-project-id"
)
```

## Capabilities

### Language Models (LLM)

Gemini accepts `system`, `user`, `assistant` and `tool` roles. Other roles
raise `ValueError`. Multiple system instructions are joined in order with a
blank line. Keep the assistant tool calls in history and pass their IDs as
`tool_call_id` so Esperanto can match each result to the correct function.
Keep each call's `metadata` as well: Gemini 3 and later need the thought signature
in it ([details](../features/tool-calling.md#google-gemini)).

A safety stop returns `finish_reason="content_filter"`, including a final
chunk without text. If Gemini blocks the prompt before generating a candidate,
the call raises `RuntimeError` with the block reason. For streams, handle this
error while iterating.

**Available Models:**
- **gemini-3.8-flash** - Current stable Flash, fast and capable
- **gemini-3.5-flash-lite** - Lowest cost and latency

**Configuration:**

```python
from esperanto.factory import AIFactory

model = AIFactory.create_language(
    "vertex",
    "gemini-3.8-flash",
    config={
        "temperature": 0.7,           # Randomness (0.0 - 2.0)
        "max_tokens": 8000,           # Maximum response length
        "top_p": 0.9,                 # Nucleus sampling
        "streaming": True,            # Enable streaming
        "structured": {"type": "json"}, # JSON mode
        "vertex_project": "your-project-id",
        "vertex_location": "global"
    }
)
```

**Example - Basic Chat:**

```python
from esperanto.factory import AIFactory

# Create model
model = AIFactory.create_language("vertex", "gemini-3.8-flash")

# Chat completion
messages = [
    {"role": "user", "content": "Explain cloud computing in simple terms."}
]

response = model.chat_complete(messages)
print(response.choices[0].message.content)
```

**Example - Streaming:**

```python
# Synchronous streaming
for chunk in model.chat_complete(messages, stream=True):
    print(chunk.choices[0].delta.content, end="", flush=True)

# Async streaming
import asyncio

async def stream_async():
    async for chunk in await model.achat_complete(messages, stream=True):
        print(chunk.choices[0].delta.content, end="", flush=True)

asyncio.run(stream_async())
```

**Example - JSON Mode:**

```python
model = AIFactory.create_language(
    "vertex",
    "gemini-3.8-flash",
    config={"structured": {"type": "json"}}
)

messages = [{
    "role": "user",
    "content": "List three cloud services with their descriptions as JSON"
}]

response = model.chat_complete(messages)
# Response will be valid JSON
```

**Example - Schema Mode (`json_schema`):**

```python
from pydantic import BaseModel

class ServiceInfo(BaseModel):
    service: str
    category: str

model = AIFactory.create_language(
    "vertex",
    "gemini-3.8-flash",
    config={
        "structured": {
            "type": "json_schema",
            "schema": ServiceInfo,
        }
    }
)

response = model.chat_complete([{"role": "user", "content": "Return one cloud service"}])
print(response.content)      # raw JSON string
print(response.structured)   # validated ServiceInfo
```

**Schema mode note:** In Esperanto v1, `json_schema` mode is currently non-streaming (`stream=True` raises `ValueError`).

### Embeddings

**Available Models:**

| Model | Dimensions | Best For |
|-------|------------|----------|
| **text-embedding-004** | 768 | Latest, highest quality |
| **text-multilingual-embedding-002** | 768 | Multilingual content |

**Configuration:**

```python
from esperanto.factory import AIFactory

model = AIFactory.create_embedding(
    "vertex",
    "text-embedding-004",
    config={
        "timeout": 60.0
    }
)
```

**Example - Basic Embeddings:**

```python
from esperanto.factory import AIFactory

# Create embedding model
model = AIFactory.create_embedding("vertex", "text-embedding-004")

# Generate embeddings
texts = ["Cloud computing is scalable", "Enterprise AI solutions"]
response = model.embed(texts)

# Access embeddings
for i, vector in enumerate(response):
    print(f"Text {i}: {len(vector)} dimensions")
```

**Example - Task Type and Dimensions:**

```python
from esperanto.factory import AIFactory
from esperanto.common_types.task_type import EmbeddingTaskType

model = AIFactory.create_embedding(
    "vertex",
    "text-embedding-004",
    config={
        "task_type": EmbeddingTaskType.RETRIEVAL_QUERY,
        "output_dimensions": 256,
    }
)
```

**Example - Multilingual Embeddings:**

```python
# Use multilingual model for international content
model = AIFactory.create_embedding("vertex", "text-multilingual-embedding-002")

texts = [
    "Hello, world!",           # English
    "Bonjour le monde!",       # French
    "Hola, mundo!",            # Spanish
    "こんにちは世界!"            # Japanese
]

response = model.embed(texts)
print(f"Generated {len(response)} multilingual embeddings")
```

**Example - Batch Processing:**

```python
# Process large batches efficiently
model = AIFactory.create_embedding("vertex", "text-embedding-004")

# Large document corpus
documents = [f"Document {i} content..." for i in range(1000)]

# Process in batches (Vertex handles batching automatically)
response = model.embed(documents)
print(f"Processed {len(response)} document embeddings")
```

### Text-to-Speech

**Configuration:**

```python
from esperanto.factory import AIFactory

speaker = AIFactory.create_text_to_speech(
    "vertex",
    "default",
    config={
        "timeout": 300.0  # 5 minutes timeout
    }
)
```

**Example - Basic Speech Generation:**

```python
from esperanto.factory import AIFactory

# Create text-to-speech model
model = AIFactory.create_text_to_speech("vertex", "default")

# Generate speech
response = model.generate_speech(
    text="Welcome to Vertex AI Text-to-Speech!",
    voice="en-US-Wavenet-D",
    output_file="greeting.mp3"
)

print(f"Generated {len(response.audio_data)} bytes of audio")
```

**Example - Voice Customization:**

```python
# Professional male voice
response = model.generate_speech(
    text="Welcome to our enterprise platform.",
    voice="en-US-Wavenet-D",  # Professional male
    output_file="professional.mp3"
)

# Natural female voice
response = model.generate_speech(
    text="Thank you for choosing our service.",
    voice="en-US-Wavenet-F",  # Natural female
    output_file="natural.mp3"
)
```

**Example - Multi-Speaker Conversations:**

Vertex AI TTS supports creating dialogues with different voices for each speaker:

```python
# Define conversation with speaker names
conversation_text = """
Alice: Good morning! How is the cloud migration going?
Bob: Great progress! We've moved 80% of our workloads to Vertex AI.
Alice: That's excellent. What about the AI models?
Bob: All deployed on Vertex AI with automatic scaling.
"""

# Configure speakers with different voices
speaker_configs = [
    {"speaker": "Alice", "voice": "en-US-Wavenet-F"},  # Female voice
    {"speaker": "Bob", "voice": "en-US-Wavenet-D"}     # Male voice
]

# Generate multi-speaker audio
response = model.generate_multi_speaker_speech(
    text=conversation_text,
    speaker_configs=speaker_configs,
    output_file="conversation.mp3"
)

print(f"Generated multi-speaker dialogue with {len(speaker_configs)} voices")
```

**Example - Async Multi-Speaker:**

```python
async def create_enterprise_dialogue():
    model = AIFactory.create_text_to_speech("vertex", "default")

    interview_text = """
    Interviewer: Tell us about Vertex AI's capabilities.
    Expert: Vertex AI provides enterprise-grade machine learning at scale.
    Interviewer: What makes it different from other platforms?
    Expert: Integrated security, compliance, and Google Cloud's infrastructure.
    """

    speaker_configs = [
        {"speaker": "Interviewer", "voice": "en-US-Wavenet-A"},
        {"speaker": "Expert", "voice": "en-US-Wavenet-D"}
    ]

    response = await model.agenerate_multi_speaker_speech(
        text=interview_text,
        speaker_configs=speaker_configs,
        output_file="enterprise_interview.mp3"
    )

    return response
```

**Available Voices:**

Vertex AI provides multiple voice options:
- **en-US-Wavenet-A**: Male, professional
- **en-US-Wavenet-B**: Male, warm
- **en-US-Wavenet-C**: Female, professional
- **en-US-Wavenet-D**: Male, authoritative
- **en-US-Wavenet-F**: Female, natural
- **en-US-Neural2-A**: Neural male voice
- **en-US-Neural2-C**: Neural female voice
- Plus many more regional and language-specific voices

## Advanced Features

### Enterprise Security

Vertex AI provides enterprise-grade security features:

```python
# Use service account with minimal permissions
model = AIFactory.create_language(
    "vertex",
    "gemini-3.8-flash",
    config={
        "vertex_project": "production-project",
        "vertex_location": "us",
        "credentials_file": "/secure/path/service-account.json"
    }
)

response = model.chat_complete(messages)
```

### Regional Deployment

The `us` and `eu` multi-regions keep ML processing in the United States or the
European Union. An endpoint alone does not guarantee data residency: read
[Google's page](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/locations),
which also lists the models each location serves.

```python
# EU processing
eu_model = AIFactory.create_language(
    "vertex",
    "gemini-3.8-flash",
    config={
        "vertex_project": "eu-project",
        "vertex_location": "eu"  # EU multi-region
    }
)

# US processing
us_model = AIFactory.create_language(
    "vertex",
    "gemini-3.8-flash",
    config={
        "vertex_project": "us-project",
        "vertex_location": "us"  # US multi-region
    }
)
```

### Timeout Configuration

Customize request timeouts:

```python
# LLM with custom timeout
model = AIFactory.create_language(
    "vertex",
    "gemini-3.8-flash",
    config={"timeout": 180.0}  # 3 minutes
)

# Embedding with custom timeout
embedder = AIFactory.create_embedding(
    "vertex",
    "text-embedding-004",
    config={"timeout": 120.0}  # 2 minutes
)
```

### LangChain Integration

Convert to LangChain models. Uses `ChatGoogleGenerativeAI` from `langchain-google-genai` with Vertex AI project/location routing:

```python
from esperanto.factory import AIFactory

model = AIFactory.create_language("vertex", "gemini-3.8-flash")
langchain_model = model.to_langchain()

# Use with LangChain
response = langchain_model.invoke("Hello!")
print(response.content)
```

When `structured` is set, `to_langchain()` forwards Gemini-native structured params (`response_mime_type`, and `response_schema` for `json_schema` mode).

## Region Availability

**Language models:** use `global` when the processing region does not matter. Use
the `us` or `eu` multi-region to keep processing in the United States or the
European Union. These are the pay-as-you-go locations Google lists
for [`gemini-3.8-flash`](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-8-flash);
check that page before you use a single region.

**Regions for embedding models:**
- **us-central1** - Iowa, USA (lowest latency for US)
- **us-east5** - Ohio, USA
- **europe-west1** - Belgium
- **europe-west4** - Netherlands
- **asia-southeast1** - Singapore
- **asia-northeast1** - Tokyo

**Choosing a Region:**
- Consider where the data may be processed
- Choose regions close to your users for lower latency
- Check Vertex AI pricing by region
- Ensure your required models are available in the region

## Troubleshooting

### Common Errors

**Authentication Error:**
```
Error: Could not load credentials
```
**Solution:** Install `google-auth` to use ADC. If `google.auth.default()` fails with `GOOGLE_APPLICATION_CREDENTIALS` set, correct the credential configuration. With the variable unset, Esperanto warns and tries `gcloud auth application-default print-access-token`, preserving the ADC error if that also fails. Without `google-auth`, Esperanto tries the CLI directly. Use `credentials_file` / `credentials_path` for an explicit service-account key.

Async Vertex calls refresh credentials outside the event loop. Concurrent calls on the same model share one refresh, so an expired token does not serialize unrelated application tasks or trigger duplicate refreshes.

**Permission Error:**
```
Error: Permission denied
```
**Solution:** Ensure your service account has the "Vertex AI User" role in the project.

**Project Not Found:**
```
Error: Project not found
```
**Solution:** Verify `VERTEX_PROJECT` is set correctly and the project exists.

**Region Not Available:**
```
Error: Model not available in region
```
**Solution:** Check in [Google's table](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/locations) if the location you set serves your model. Current Gemini models may be available only in `global`, `us` and `eu`. The API reports this case as "Publisher model ... was not found".

**API Not Enabled:**
```
Error: Vertex AI API not enabled
```
**Solution:** Enable the Vertex AI API in your Google Cloud Console.

**Quota Exceeded:**
```
Error: Quota exceeded
```
**Solution:** Check your quotas in Google Cloud Console and request increases if needed.

### Best Practices

1. **Use Service Accounts:** Always use service accounts with minimal required permissions.

2. **Regional Selection:** Choose regions based on processing location and latency requirements.

3. **Credentials Security:** Store service account keys securely and use environment variables.

4. **Project Organization:** Use separate projects for development, staging, and production.

5. **Monitor Usage:** Use Google Cloud Console to monitor API usage and costs.

6. **Timeout Configuration:** Set appropriate timeouts based on your use case.

7. **Error Handling:** Implement proper error handling for production applications.

## Cost Optimization

### Cost-Effective Strategies

**Use Appropriate Models:**
```python
# A Flash model costs less than a Pro model
model = AIFactory.create_language("vertex", "gemini-3.8-flash")
```

**Batch Embeddings:**
```python
# Process in larger batches for better efficiency
model = AIFactory.create_embedding("vertex", "text-embedding-004")

# Batch processing is more cost-effective
large_batch = [f"Document {i}" for i in range(1000)]
response = model.embed(large_batch)
```

**Monitor and Budget:**
- Set up billing alerts in Google Cloud Console
- Use Cloud Monitoring to track API usage
- Implement request caching where appropriate
- Consider committed use discounts for high volume

## Use Cases

### Enterprise RAG Systems

```python
# Secure enterprise knowledge base
embedder = AIFactory.create_embedding("vertex", "text-embedding-004")
llm = AIFactory.create_language(
    "vertex",
    "gemini-3.8-flash",
    config={"vertex_location": "your-location"},  # where processing is allowed
)

# Embed company documents
documents = ["Company policy 1", "Product documentation", "Training materials"]
doc_embeddings = embedder.embed(documents)

# Query
query = "What is our remote work policy?"
response = llm.chat_complete([{"role": "user", "content": query}])
```

### Multilingual Support

```python
# Global application with multilingual content
embedder = AIFactory.create_embedding("vertex", "text-multilingual-embedding-002")
llm = AIFactory.create_language("vertex", "gemini-3.8-flash")

# Handle multiple languages seamlessly
texts = {
    "en": "Welcome to our platform",
    "fr": "Bienvenue sur notre plateforme",
    "de": "Willkommen auf unserer Plattform",
    "ja": "私たちのプラットフォームへようこそ"
}

embeddings = embedder.embed(list(texts.values()))
```

### EU Processing

```python
eu_llm = AIFactory.create_language(
    "vertex",
    "gemini-3.8-flash",
    config={
        "vertex_project": "eu-project",
        "vertex_location": "eu"  # EU multi-region
    }
)

response = eu_llm.chat_complete(messages)
```

## See Also

- [Language Models Guide](../capabilities/llm.md)
- [Embeddings Guide](../capabilities/embedding.md)
- [Text-to-Speech Guide](../capabilities/text-to-speech.md)
- [Google Provider](./google.md)
- [Azure Provider](./azure.md)
