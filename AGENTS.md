# AGENTS.md

Instructions for AI coding agents (Codex, GitHub Copilot, Cursor, and others).

**Read [`CLAUDE.md`](CLAUDE.md) in full before doing anything in this repository.** It is
the single source of truth for commands, architecture, and the rules of this research
code (no silent fallbacks, fair comparison, code fidelity). Everything in it applies to
every agent, whatever its name says. Do not duplicate its content here — edit
`CLAUDE.md` when the rules change.

## Task playbooks (skills)

Step-by-step procedures live in `.claude/skills/<name>/SKILL.md`. If your tool does not
load them automatically, open the matching file and follow it when the task fits:

| task | read first |
|---|---|
| add or port a robot navigation method (RL, MPC, reactive, IL) | [`.claude/skills/add-robot-policy/SKILL.md`](.claude/skills/add-robot-policy/SKILL.md) |
| add a pedestrian (crowd) behavior model | [`.claude/skills/add-pedestrian-policy/SKILL.md`](.claude/skills/add-pedestrian-policy/SKILL.md) |
| add an episode layout / dataset replay source | [`.claude/skills/add-scenario/SKILL.md`](.claude/skills/add-scenario/SKILL.md) |
| prove a change is behavior-preserving (same eval before and after) | [`.claude/skills/regression-check/SKILL.md`](.claude/skills/regression-check/SKILL.md) |
| verify any code change before reporting it done | [`.claude/skills/smoke-test/SKILL.md`](.claude/skills/smoke-test/SKILL.md) |

When a skill is added or renamed under `.claude/skills/`, update this table.
