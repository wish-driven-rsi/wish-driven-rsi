# Exploratory model swap: r5-qwen14b vs r3-pilot

Exploratory, not preregistered. Run model: `Qwen/Qwen3-14B-AWQ`; baseline model: `Qwen/Qwen3-8B-AWQ`. 100 paired tasks, sample indices [0, 1, 2] (3 per task in both runs); paired task-level bootstrap (2000 resamples, seed 20261121, shared indices, 95% percentile intervals, no multiplicity correction).

## Per-condition pass@1 and the model difference (r5-qwen14b minus r3-pilot)

| condition | r3-pilot | r5-qwen14b | difference (pp) | 95% CI (pp) |
| --- | --- | --- | --- | --- |
| B1 | 0.663 | 0.657 | -0.7 | [-7.3, +6.0] |
| H0 | 0.543 | 0.533 | -1.0 | [-7.3, +5.3] |
| H2 | 0.540 | 0.583 | +4.3 | [-1.0, +10.3] |
| H3 | 0.550 | 0.517 | -3.3 | [-10.3, +3.3] |
| DISCARD | 0.527 | 0.493 | -3.3 | [-10.7, +4.0] |

## Contrasts within each run and their change (r5-qwen14b minus r3-pilot)

| contrast | r3-pilot (pp) | 95% CI | r5-qwen14b (pp) | 95% CI | change (pp) | 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| B1-H0 | +12.0 | [+4.7, +19.3] | +12.3 | [+4.3, +20.3] | +0.3 | [-7.3, +8.0] |
| H2-H0 | -0.3 | [-6.0, +5.3] | +5.0 | [-1.3, +11.7] | +5.3 | [-1.3, +12.3] |
| H3-H0 | +0.7 | [-6.0, +7.3] | -1.7 | [-9.7, +6.3] | -2.3 | [-10.3, +6.0] |
| H3-DISCARD | +2.3 | [-4.7, +9.3] | +2.3 | [-6.3, +10.7] | -0.0 | [-8.7, +9.0] |

## Held fixed

- seed: equal (`20261121`)
- sample_indices: equal (`[0, 1, 2]`)
- levels_tasks_sha256: equal (`"bdf4c367f530c05b49646cd80b69096db969b8af988b0309dae251d689c38efa"`)
- turn_cap: equal (`12`)
- question_budget: equal (`5`)
- smoothing: equal (`{"model": "Qwen/Qwen3-8B-AWQ", "records": 600, "sha256": "98cb4b444bbb5ec8dfd99a5188901a0a95f1c38bbf03ca31f1c9e6549c06111f"}`)
- detector: equal (`{"sha256": "fed78a9363bbd21515f61b7c51614000da0f8c006026a802a932fc37515443a5"}`)
- generator_settings: equal (`{"enable_thinking": false, "temperature": 0.7, "tool_mode": "text", "top_p": 0.95}`)
- task_keys: 100 run tasks, all in the baseline's 100
- harness source hash equal: False (informational only)

## Notes

- Exploratory, not preregistered: no decision rule or multiplicity correction.
- Task-level means average each task's samples; pass_at_1 is used as recorded (the pilot convention), so a capped unit keeps its final-workspace outcome.
- The generator endpoint also serves the stakeholder simulator and the H3 self-check, so the swap changes those roles too; the smoothed wishes and the detector are held fixed.
- Both runs are restricted to the run's tasks and to the sample indices the run completed for every condition and task (paired by task and sample index) before any statistic is computed.
