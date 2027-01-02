# Reviewing a pull request

What blocks a merge, for people and bots alike. Judge by the active [decisions](decisions/INDEX.md), then [ARCHITECTURE.md](ARCHITECTURE.md), then [AGENTS.md](AGENTS.md), and name the rule in the finding. A preference with no rule behind it does not block.

## Severity
<!-- shared: same text in every lfnovo repository -->

| Level | Use it for |
|---|---|
| **P1, blocks** | A bug you can demonstrate with an input and its wrong result; a broken public contract; an active decision contradicted; a leaked secret; an acceptance criterion missing without a reason |
| **P2, fix or answer** | A missing test for changed behaviour; a sibling path left out; docs that contradict the code |
| **P3, optional** | Wording, style, naming. One comment for all of them |

## Every finding

- **One comment per root cause**, listing every place it appears. If a second fix lands on the same spot, question the design instead of asking for a third patch.
- **Proof.** Give the input, the result and the expected result. A claim about an external API links to its official docs; without a link, ask a question.
- **After a fix, read the whole diff again.** "Addressed" is a claim: check it in the code.
- An old bug the PR reveals: ask for it here if it is small and of the same kind, otherwise open an issue.
- When a finding repeats across PRs, say which document or check would have prevented it.
<!-- /shared -->

## What gets missed here

- **The same fix in the other paths:** sync, async, streaming, `to_langchain()`, sibling providers, Azure and the OpenAI-compatible class ([what a change reaches](ARCHITECTURE.md#what-your-change-reaches)).
- **Data lost in silence:** an option dropped, a `0`, `""` or `False` treated as "not given", an empty response returned as success.
- **When an error happens.** Moving it from the call to the constructor, or the reverse, changes behaviour for users. So does changing its type.
- **The request itself.** A test that mocks the response and never checks what was sent does not prove the change.
- **Limits:** batch size, the minimum version of a dependency, timeouts.

## Decisions that matter most

- [D-001](decisions/D-001-provider-parity.md): a feature works across providers, not on one.
- [D-002](decisions/D-002-graceful-degradation.md): what a provider cannot do raises a clear error.
- [D-003](decisions/D-003-model-quirks-vs-unsupported.md): a parameter one model rejects is adjusted with a warning.
- [D-011](decisions/D-011-unsupported-fields-stay-none.md): a field the provider did not return stays `None`.
- [D-014](decisions/D-014-common-response-types.md): no provider object reaches the caller.
- [D-021](decisions/D-021-adapters-carry-configuration.md): `to_langchain()` carries the whole configuration.
- [D-022](decisions/D-022-sync-and-async.md): sync and async return the same result.
- [D-023](decisions/D-023-deprecate-before-removing.md): deprecate before removing.
- [D-024](decisions/D-024-shared-behaviour-in-base-class.md): shared behaviour lives in the base class.
- [D-025](decisions/D-025-base-install-reaches-provider-apis.md): no provider SDK.

## Changelog

Entries are fragments in [`changelog.d/`](changelog.d/README.md). A missing fragment for a change users can notice is a P2, and so is an edit to `CHANGELOG.md` outside a release PR. A wrong type, or text that is not a single bullet, is a P3. Ask for **Breaking** only when working code has to change; a fix that restores the documented behaviour is not breaking.
