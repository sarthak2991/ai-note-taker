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

For UI creation, changes, and removal (CRUD), create, update, or delete the corresponding Playwright UI tests first. For running the test stop and provide the command(with a flag to write the output in a file. Read the results from this one in next call). Halt after writing them so the expected behavior can be reviewed before implementing the UI. Once UI implementation is authorized and completed, always run the relevant Playwright tests against the externally managed Expo app on port 8081; if they fail, correct the UI and rerun until they pass or a blocker is identified. Preserve approved page designs unless a change is explicitly requested.

Stop and handoff: after writing the UI tests, run them, record expected failures and setup issues, and stop before implementing the UI. Hand off the results for review and await authorization to proceed.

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
