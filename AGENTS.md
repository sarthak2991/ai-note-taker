# AGENTS.md

## Project Execution Rules

These rules define how work should be handled in this project.

### 1. Analyze First

Before making changes, analyze the task and identify:
- the requested outcome,
- the likely files involved,
- constraints, risks, and dependencies,
- whether the task is documentation-only or a coding task.

### 2. Read `docs/ARCHITECTURE.md` First

Always read the relevant parts of `docs/ARCHITECTURE.md` using grep before starting implementation work.

Expected purpose of `docs/ARCHITECTURE.md`:
- provide a quick flow chart of the files in this folder,
- list each file name,
- include 2-3 lines describing the purpose of the code in each file.

If `docs/ARCHITECTURE.md` is missing:
- call that out clearly in the work log,
- proceed cautiously with local code inspection,
- avoid making architecture assumptions that are not supported by the repository.

### 3. Preserve Architecture Quality

After understanding the project structure:
- preserve reusability across the codebase,
- follow SOLID principles where relevant,
- prefer small, composable changes over tightly coupled implementations,
- avoid duplicate logic when an existing abstraction can be extended safely.
- add logging statements describing what happened in 4-5 words so that can be used in debugging on cloud or hosted platforms. Every log emitted for a household-scoped action must include `household_id` and normalized `actor_email` as structured fields or stable `key=value` fields; propagate that context through API, domain, gateway, worker, and external-adapter logs. Logs without a household/user scope must declare `scope=system` and use an available request, job, or operation correlation ID. Never log tokens, credentials, full invoice contents, or inventory payloads merely to provide correlation.
- use the project `.venv` for runtime, tests, model training, and local ML dependencies; do not create a separate virtual environment unless the user explicitly asks for one.

### 4. Split Work Into Subtasks

When possible, break the task into smaller subtasks before implementation.

Typical subtask breakdown:
1. understand the request and affected architecture,
2. identify files to update,
3. implement the smallest safe change,
4. add or update tests,
5. verify behavior and review results.

### 5. Write Tests For Coding Tasks

For coding tasks, add tests that cover the basic functionality of the change.

For UI changes, read `docs/UI_REFERENCE.md` before editing. Preserve existing approved surfaces unless the requirement changes them. After implementation, update that document with the requested change, the actual change, affected screens, and any remaining difference. UI coding agents own this comparison and documentation update. Choose focused UI verification appropriate to the change; there is no mandatory Playwright-first pause.

Testing expectations:
- prefer focused tests close to the changed behavior,
- cover the main success path first,
- add regression coverage when fixing a bug,
- avoid skipping tests unless there is a documented reason.

If the task is documentation-only or configuration-only and no meaningful automated test applies:
- state that no code-path test was applicable,
- still validate the change through lightweight verification where possible.

### 6. Run And Log Verification Steps

Run relevant checks after the change and log:
- the commands executed,
- the test results,
- any failures, warnings, or follow-up actions.

If tests fail:
1. return to subtask breakdown,
2. isolate the failing area,
3. revise the implementation or tests,
4. rerun verification,
5. repeat until the change is stable or a blocker is identified.

### 7. Update State Flow Diagram

After testing and verification are complete, update the visual application state flow diagram so it stays aligned with the current project behavior.

The diagram should show:
- the user's path through the application,
- how frontend, API, domain, worker, persistence, and external services interact,
- how features such as authentication, household setup, inventory changes, expiry inference, alerts, invitations, and shopping lists work together,
- both the rendered visual intent and a pasteable Mermaid.js diagram that can be copied into an online Mermaid visualizer.

If the task is documentation-only or does not change runtime behavior:
- update the diagram when the documented behavior changes,
- otherwise state that the current state flow diagram remains accurate.

### 8. Keep Plan Files Navigable

When creating or modifying `.md` plan files:
- keep a `Plan Navigation Graph` near the top of the file,
- show the major sections as a Mermaid graph,
- include a quick line map with section names and current line numbers,
- update the graph and line map in the same change whenever headings move, sections are added, or sections are removed,
- use the graph and line map first when reading plan files so agents can jump to relevant sections instead of scanning the whole document.

## Default Workflow

For each task, follow this sequence:
1. analyze the task first,
2. read relevant part of `docs/ARCHITECTURE.md` using grep,
3. understand and preserve the architecture,
4. split the work into subtasks if possible,
5. write tests for basic functionality when it is a coding task,
6. run and log verification steps,
7. update the visual state flow diagram when behavior or documented flow changes,
8. update any affected plan-file navigation graph and quick line map,
9. if tests fail, return to step 4 and iterate.
10. Stage the files after changes.
11. Do not run the local Qwen model for testing. Run another local model only when the user
    explicitly requests it; do not download a model merely for verification.

## Agent workflow

### Invocation rules

For every request that requires a code, test, UI, configuration, or runtime
behavior change, the invoking orchestrator must load `.agents/manifest.yaml`
and the referenced role prompt files before implementation. Use the workflow
roles defined there rather than treating the role descriptions below as
informational only.

The requirements noter, senior designer, senior implementation agent, and
senior testing agent must be used for new feature work unless the orchestrator
records why a role is not applicable. Debugging work must still use the
requirements noter and the relevant implementation and testing roles; the
designer may be skipped only when the change is a localized, well-understood
fix. Documentation-only, explanation, review, and status requests do not
invoke these roles unless the user explicitly asks for delegation.

Before implementation, the orchestrator must present or record the
requirements, design, implementation plan, and testing plan. It must enforce
the manifest's helper limits, keep helpers reporting to their senior role, and
complete the final requirements gate after verification. If the current
runtime cannot invoke subagents, state that limitation and follow the role
workflow directly in the main agent; do not claim that delegation occurred.

The main orchestrator receives the user request, chooses the technology, resolves conflicts, and reviews requirements, design, implementation plan, testing plan, implementation code, test code, and the final requirements gate. It presents requirements notes, design, implementation plan, and testing plan at review breakpoints.

- Requirements noter: produce a concise shared requirements record for the orchestrator and three senior agents. Use GPT-6 medium.
- Senior designer: evaluate requirements and propose a design, using up to two researcher helpers for exploration and tradeoffs. Use GPT-6 Luna high; helpers use GPT-6 Luna medium.
- Senior implementation agent: draft an implementation plan before coding, then implement it; use up to two helpers for separable work. Use GPT-6 Luna high; helpers use GPT-6 Luna medium.
- Senior testing agent: design the testing flow from requirements and design, then delegate test implementation to up to two helpers. Use GPT-6 Luna high; helpers use GPT-6 Luna medium.

Use GPT-6 Sol light for the main orchestrator on debugging tasks and GPT-6 Sol medium for new feature tasks. Helpers communicate only with their own senior agent; senior agents report through the orchestrator. Implementation and testing may proceed in parallel after design and interface decisions are reviewed, subject to the stated plan breakpoints. The invoking agent tracks unfinished work and retriggers GPT-6 agents when a short run ends, preserving the shared requirements and current handoff state. The senior designer, implementation, and testing roles require the exact runtime model ID `gpt-6-luna` with high reasoning effort. Before each spawn, resolve that exact ID from the runtime model catalog and verify the selected model; if it is unavailable or a different model is selected, stop the workflow. No model fallback is permitted for these roles. Use the shared `.agents/model_gate.py` check and record the requested and selected model when the gate rejects a spawn.
