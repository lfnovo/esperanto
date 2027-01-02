---
id: D-026
title: "Multi-speaker speech uses native dialogue models"
status: active
refines: ["D-001", "D-024"]
pairs_with: ["D-002", "D-006", "D-010", "D-014", "D-022", "D-023"]
---

# D-026: Multi-speaker speech uses native dialogue models

## Context
A line such as “Read warmly” can be a valid direction for a text-based model or a malformed turn for a model that requires speaker labels. A shared parser can discard that line or reject a script the model understands. See [discussion #454](https://github.com/lfnovo/esperanto/discussions/454) and [Gradium #367](https://github.com/lfnovo/esperanto/pull/367).

## Decision
Only native dialogue models implement the independent `MultiSpeakerTTS` ABC. Callers check `isinstance(model, MultiSpeakerTTS)`. `AIFactory.create_multi_speaker_text_to_speech()` selects a provider's dialogue default when the model is omitted and rejects unsupported providers or models. All calls use the instance's model.

- **Script.** `generate_multi_speaker_speech` and `agenerate_multi_speaker_speech` take `script: Sequence[SpeechTurn | FreeText]` and `speaker_configs`. Preserve the order and inline markup of every `SpeechTurn(speaker, text)`. Callers may interleave optional `FreeText(text)` anywhere in the script.
- **Rendering.** Gemini concatenates the elements in order into a single prompt, joining them with newlines. Render each turn as `Speaker: text` and insert each `FreeText` value verbatim. ElevenLabs and Gradium synthesize only the turns. When they skip `FreeText`, log once per call at `INFO` with the provider name and number of skipped elements. Omit script content from the log. Raise `ValueError` before synthesis if the model has no usable input.
- **Validation.** Shared validation raises `ValueError` for blank turns, unknown speakers, duplicate speaker identifiers, fewer than two configured speakers or more than the model's `max_speakers` (`None` means unknown).
- **Output.** Return one mixed `AudioResponse` with `content_type` matching the bytes. Omit `output_format` to use the provider default. Honor common format names such as `wav` and `mp3` through native support or raise a clear error.
- **Metadata.** Reserve only `request_id` for the provider's request identifier and `timestamps` for native timing data. Omit unavailable keys. Other extras, including `silent_speakers`, remain provider-specific under [D-010](D-010-per-item-metadata.md).

## Alternatives considered
A universal script grammar, even with strict and lenient modes, forces a choice between rejecting recoverable mistakes and dropping content. Structured turns give callers explicit speaker attribution without that ambiguity. Concatenating single-speaker calls loses conversational context and hides extra requests. Automatic splitting can interrupt exchanges, and transcoding adds dependencies and processing costs.

## Consequences
Put all dialogue that must be spoken in `SpeechTurn`. Use `FreeText` only for context the provider may ignore. Text-based models decide how to interpret it and may read it aloud.

During deprecation under [D-023](D-023-deprecate-before-removing.md), preserve legacy positional and `text=` string calls with their original provider-specific handling. Emit a `DeprecationWarning` directing callers to the structured `script` argument.

Each call represents one dialogue generation. Providers document hard limits, recommendations, markup and metadata. Callers handle escaping untrusted text, splitting long scripts, stitching audio and transcoding. Defer isolated tracks until a second provider needs the same abstraction.
