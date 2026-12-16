---
id: D-023
title: "Deprecate before removing"
status: active
---

# D-023: Deprecate before removing

## Context
Applications depend on Esperanto's public interface and pin it loosely. Removing a method, a parameter or a default behaviour without notice breaks them on an ordinary upgrade.

## Decision
Anything removed from the public interface is first deprecated: it keeps working and emits a `DeprecationWarning` that names the replacement, for at least one minor release. Removal happens only in a major release, and the changelog lists it under "Deprecated" when announced and under "Removed" when it goes.

## Alternatives considered
- Remove in the next release with a changelog note: rejected, users find out when their application breaks.
- Never remove: rejected, the interface would carry every past mistake.
