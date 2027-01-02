`to_langchain()` now sets `stream_usage=True` on the built-in `xai` and
`minimax` profiles so `.stream()` and `.astream()` return `usage_metadata`.
Other OpenAI-compatible profiles and custom `openai-compatible` endpoints
still default off; opt in with `supports_stream_usage=True` on
`OpenAICompatibleProfile` or `langchain_model.stream_usage = True`. (#554)
