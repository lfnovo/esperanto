# Connection Resource Management
## HTTP Client Management

By default, Esperanto providers that use HTTP connections (LLM, Embedding, Reranker, STT, TTS) create their synchronous and asynchronous HTTP clients separately on first use. Default clients receive the configured timeout and SSL settings; clients supplied by the caller retain their own settings. Use explicit cleanup to release connections promptly.

### Default Behavior (Automatic Cleanup)

When a model is destroyed, its synchronous client is closed as a best effort:

```python
from esperanto.factory import AIFactory

# The synchronous client is created when the first request is made
model = AIFactory.create_language("openai", "gpt-4")
response = model.chat_complete(messages)

# The synchronous client is eventually closed when model is destroyed
```
> Automatic cleanup cannot close an asynchronous client. Use `async with` or
> `await model.aclose()` in the event loop that used it.


### Explicit Resource Management

For long-running applications, web servers, or when you want explicit control, use one of these methods:

#### Option 1: Context Manager (Recommended)

Use Python's context manager for automatic cleanup:

**Synchronous:**
```python
from esperanto.factory import AIFactory

# Sync context manager
with AIFactory.create_language("openai", "gpt-4") as model:
    response = model.chat_complete(messages)
    # Client is automatically closed when exiting the context
```

**Asynchronous:**
```python
import asyncio
from esperanto.factory import AIFactory

async def main():
    # Async context manager
    async with AIFactory.create_language("openai", "gpt-4") as model:
        response = await model.achat_complete(messages)
        # Both clients, if created, are closed when exiting the context

asyncio.run(main())
```

**Benefits:**
- ✅ Automatic cleanup even if exceptions occur
- ✅ Works with both sync and async code
- ✅ Pythonic

#### Option 2: Manual Close

Explicitly close clients when done:

**Synchronous:**
```python
from esperanto.factory import AIFactory

model = AIFactory.create_language("openai", "gpt-4")
try:
    response = model.chat_complete(messages)
finally:
    model.close()  # Close sync client
```

**Asynchronous:**
```python
import asyncio
from esperanto.factory import AIFactory

async def main():
    model = AIFactory.create_language("openai", "gpt-4")
    try:
        response = await model.achat_complete(messages)
    finally:
        await model.aclose()  # Close both clients that were created

asyncio.run(main())
```

**Closing Both Clients:**
```python
import asyncio
from esperanto.factory import AIFactory
async def main():
    model = AIFactory.create_language("openai", "gpt-4")
    # Use both sync and async methods
    response = model.chat_complete(messages)
    async_response = await model.achat_complete(messages)
    # Close both clients in the event loop that used the async client
    await model.aclose()
asyncio.run(main())
```

`close()` closes only an existing synchronous client. If an asynchronous
client is still open, it emits a `ResourceWarning` directing callers to
`aclose()`. Explicit `close()` and `aclose()` propagate cleanup failures.
They do not create a client solely to close it.
Finish concurrent requests before closing a model, and do not access or replace
its clients or call its close methods concurrently with cleanup.

### Injected Client Ownership

Assigning a client to `model.client` or `model.async_client` does not change
its configuration, but the model's cleanup still acts on the assigned client.
`close()` and `with model:` close the assigned synchronous client and warn if
the assigned asynchronous client is open. `aclose()` and `async with model:`
close both assigned clients. If a client is shared with other models or callers,
closing one model can therefore close a client they still use; coordinate their
lifetimes accordingly.

Replacing an assigned client does not close the previous client. The caller is
responsible for managing the previous client's lifetime.

### LangChain Client Ownership

For providers that pass HTTP clients to LangChain, conversions from the same
Esperanto model reuse a separate client pair. Closing the Esperanto model does
not close that pair: LangChain models may outlive it. Applications should
manage the lifetime of the LangChain clients independently. They are available
on the LangChain model as `http_client` and `http_async_client`; because every
conversion from the same model shares them, close them only after the last of
those LangChain models is done.

**Benefits**:
- ✅ Clear, well-defined
- ✅ Support for **connection resource re-use** for huge amount of requests

### When to Use Explicit Management

Use explicit resource management in these scenarios:

**Long-running applications:**
```python
# Web server or daemon
from esperanto.factory import AIFactory

class AIService:
    def __init__(self):
        self.model = AIFactory.create_language("openai", "gpt-4")

    def process(self, messages):
        return self.model.chat_complete(messages)

    def shutdown(self):
        self.model.close()  # Explicitly close when shutting down
```

**Multiple model instances:**
```python
# Create and manage multiple models
models = [
    AIFactory.create_language("openai", "gpt-4"),
    AIFactory.create_embedding("jina", "jina-embeddings-v3"),
    AIFactory.create_reranker("jina", "jina-reranker-v2-base-multilingual", config={"normalize_scores": False})
]

try:
    # Use models...
    pass
finally:
    # Clean up all models
    for model in models:
        model.close()
```

**Note:** Transformers provider (local models) does not use HTTP clients and manages resources in another way.
