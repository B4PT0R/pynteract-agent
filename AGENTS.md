# Py engineering guide

## Product intent

Py is an AI agent that inhabits a real, persistent Pynteract session. The
Python process is not an incidental tool runner: its namespace, execution
history, streams, display hooks, and event loop are Py's working environment
and the user's shared workspace.

Keep the implementation small and legible. Compose Pynteract and The Framework rather than reimplementing an agent.
The Framework owns model turns, context, canonical sessions and tool protocol;
Py owns the Shell attachment and native Python calls.
Presentation is part of implementation quality: keep naming, formatting,
module structure, and abstraction level homogeneous across a change.

## Core invariants

- The user and Py operate on the same `pynteract.Shell` and live objects.
  Root conversational turns use the shared namespace; programmatic and nested
  turns have a child scope linked to the calling globals.
- The agent is available as `py` in that namespace; do not install extra aliases.
- Use context-adaptive public methods: ask, call/__call__, compact, close, etc.
  Calls follow the active turn, then the executing Shell cell, then fall back
  to asyncio-loop detection. The a-prefixed names remain compatibility
  entrypoints. Both native paths share one workflow, never a nested event-loop
  bridge.
- Direct nested turns stay in the same thread/task and sync/async mode. Only
  structured `py.gather` branches may run model turns concurrently; their tools
  run on the joining task, and branch outcomes join only on success. Nested
  transcripts stay out of parent history; only outcome messages join it. Reject
  independent concurrent turns/compaction/closure; queueing belongs to the host.
- Backend failures raise exceptions; they are not successful-looking text results.
- `%py` and `%%py` send text to the same agent without creating duplicate
  history entries.
- Ordinary user cells become contextual history, including their observable
  output or failure.
- Python executed through `run_python_code` is represented by the Responses
  custom-tool call and output. Do not also record it as a user cell.
- Responses API output items are replayable history items; retain their
  structure instead of flattening everything into prose.
- Emit generated text promptly as application events, without implicit stdout/stderr.
  Keep Python output on Pynteract's capture/hooks and terminal presentation opt-in.
- Keep the runtime UI-agnostic: terminal and notebook integrations should be
  adapters around the same agent and shell semantics.

## Design guidance

- Treat the Responses stream as a private transport. Translate it into a small,
  intentional application event vocabulary; never pass raw backend events to
  application handlers.
- Use `modict` consistently for JSON-shaped payloads and their validation,
  conversion, and runtime metadata.
- Keep callables and other runtime-only state outside JSON payloads; `modict`
  metadata is suitable for attaching a callable to a tool declaration.
- Put behavior on a meaningful class when it belongs to that class's data or
  invariants. Do not accumulate orphan domain helpers at module level.
- Do not introduce classes prospectively or merely to avoid a function. Every
  class must own meaningful data, behavior, invariants, or lifecycle.
- Make dependencies injectable so behavior can be tested without network
  access or authentication.
- Bound tool loops and captured output. Failures should become clear events or
  tool observations rather than corrupting the session.
- Preserve extension points in Pynteract: compose existing hooks when possible
  instead of silently replacing them.

## Tests

- Put durable public/runtime contracts in `tests/general/`.
- Put exploratory interaction scenarios and evolving design checks in
  `tests/agentic/`.
- Test the complete loop with deterministic fake Responses streams before
  relying on live-model tests.
- Never require credentials or network access for the default test suite. Keep
  the autouse authentication/HTTP blocker in tests/conftest.py effective. Inject
  sync and async clients independently; missing a fake must fail closed.
- Promote an agentic test to `general` once it expresses an intentional stable
  contract; prune experiments that no longer inform the design.

## Completion standard

A change is complete when it compiles, its focused tests pass, the full local
suite passes, and a representative Pynteract interaction has been exercised.
For stream/history work, inspect the resulting history structure as well as the
visible output: both are part of the product.
