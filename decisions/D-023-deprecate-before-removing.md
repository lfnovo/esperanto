---
id: D-023
title: "Deprecate before removing"
status: active
---

# D-023: Deprecate before removing

## Context
Applications depend on Esperanto's public interface and pin it loosely. Removing a method, a parameter or a default behaviour without notice breaks them on an ordinary upgrade.

Not every observable behaviour is part of that interface. Log output, warnings, performance and side effects a library should not have can change without breaking a correct application, and putting them behind a deprecation cycle keeps the defect for a whole minor release while adding the warning noise the fix is meant to remove.

## Decision
A change that would make a correct application fail on an ordinary upgrade is deprecated first: a removed or renamed method, parameter, field, environment variable, configuration key or extra, a changed signature or return type, or a changed default argument value. The old form keeps working and emits a `DeprecationWarning` that names the replacement, for at least one minor release. Removal happens only in a major release, and the changelog lists it under "Deprecated" when announced and under "Removed" when it goes.

Behaviour outside that contract, such as log output, warnings, timing and process-wide side effects, may change in a minor release. The changelog lists it under "Changed" and says how to get the old behaviour back.

## Alternatives considered
- Remove in the next release with a changelog note: rejected, users find out when their application breaks.
- Never remove: rejected, the interface would carry every past mistake.
- Deprecate any observable behaviour change: rejected, it would hold library-hygiene fixes, such as not configuring logging on import (#378), for a full minor release with no way to warn usefully.
