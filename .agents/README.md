# Agent Configuration

These files turn the project workflow in `AGENTS.md` into portable role
definitions. They are prompts and delegation contracts for an orchestrator;
they are not automatically loaded by Codex or another model runtime unless
that runtime is configured to discover `.agents/manifest.yaml`.

## Invocation

The orchestrator should read `manifest.yaml`, select the applicable roles, and
pass each role its referenced prompt plus the shared requirements and handoff
state. Helpers communicate with their senior role, not directly with the
orchestrator.

The repository's `AGENTS.md` remains the source of truth for project-specific
execution rules.

## Model selection policy

The senior design, implementation, and testing roles are fail-closed. Before
creating any of these agents, the orchestrator must resolve the exact model ID
from the runtime catalog and require `gpt-6-luna`. If it is unavailable, or if
the runtime reports a different selected model, the workflow must stop. Astra,
Sol, or any other model is not an allowed fallback.

The `fallback: deny` entries in `manifest.yaml` are configuration evidence;
the orchestrator or its delegation wrapper must enforce them with the shared
`model_gate.py` check.
