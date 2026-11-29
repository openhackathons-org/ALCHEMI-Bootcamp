# Validated results: One out, one in
Run on NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (98 GB), 28 Nov 2026, nvalchemi-toolkit 77d3c9e, default data.

## 🧪 Try it: fuse NVT and NVE
Default data: trajectories: 3,874 trajectories, 26 velocity draws for each of 149 molecular complexes of 10 to 33 atoms; NCIA250 set of the NCI Atlas (Jan Řezáč and contributors, CC BY 4.0)
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| trajectories | 3874 | | `helpers.visualize_stage_changes(stage_trace)`, line "trajectories" |
| earliest step of the move to NVE | 100 | MD steps | same output, line "earliest switch, NVT to NVE" |
| latest step of the move to NVE | 600 | MD steps | same output, line "latest switch, NVT to NVE" |
| trajectories that left NVT at its step cap of 600 without passing the rule | 5 | trajectories | step check `python -m helpers.agent07 check fused`, its note line |
A correct run shows: every trajectory moves to NVE on its own step; the earliest move is near `window` = 100 MD steps and the latest at most the step cap `nvt_steps` = 600.
Expect differences: the latest step depends on the random forces of NVT, and a few trajectories can leave NVT at its step cap of 600 without passing the rule.

## 🧪 Try it: refill the batch
Default data: trajectories: 3,874 trajectories, 26 velocity draws for each of 149 molecular complexes of 10 to 33 atoms; NCIA250 set of the NCI Atlas (Jan Řezáč and contributors, CC BY 4.0)
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| finished | 3874 | trajectories | `helpers.visualize_refill(completed, trajectories)`, line "finished 3874, admitted inflight 2804" |
| admitted after the first batch | 2804 | trajectories | same line, "admitted inflight" |
| in the first batch | 1070 | trajectories | finished minus admitted inflight, from the same line |
A correct run shows: all 3,874 trajectories finish, and most of them entered after the first batch was full.
Expect differences: "finished" is always 3,874. The admitted count depends on `max_batch_size` and on when trajectories finish.

## 🧪 Try it: run it in stages
Default data: trajectories: 3,874 trajectories, 26 velocity draws for each of 149 molecular complexes of 10 to 33 atoms; NCIA250 set of the NCI Atlas (Jan Řezáč and contributors, CC BY 4.0)
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| groups | 3 | | `helpers.visualize_staged(staged_batches, trajectories)`, line "groups 3, finished 3874 of 3874" |
| finished | 3874 | trajectories | same line |
A correct run shows: three groups within the capacity of the setup cell, and every trajectory finishes both stages.
Expect differences: the number of groups follows from the capacity and stays 3.

## 3. Compare the three routes
Default data: trajectories: 3,874 trajectories, 26 velocity draws for each of 149 molecular complexes of 10 to 33 atoms; NCIA250 set of the NCI Atlas (Jan Řezáč and contributors, CC BY 4.0)
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| `staged_seconds` | 49.5 | s | `helpers.visualize_routes(...)`, line "staged_seconds 49.5 s, fused_seconds 51.1 s, inflight_seconds 33.4 s" |
| `fused_seconds` | 51.1 | s | same line |
| `inflight_seconds` | 33.4 | s | same line |
| staged over refill | 1.48 | | staged_seconds divided by inflight_seconds, from the same line |
| fused over refill | 1.53 | | fused_seconds divided by inflight_seconds, from the same line |
A correct run shows: every route finishes all 3,874 trajectories. In four exclusive runs on this GPU, refill was the shortest route (34.3 s, 34.3 s, 34.7 s, 33.4 s) and staged and fused were close to each other (49.7 s and 51.3 s, 49.8 s and 50.7 s, 49.2 s and 52.9 s, and 49.5 s and 51.1 s in this run).
Expect differences: the times, their ratios and the order of the routes can differ with the GPU and its load.

## 🧪 Try it: relax, then MD
Default data: trajectories: 3,874 trajectories, 26 velocity draws for each of 149 molecular complexes of 10 to 33 atoms; NCIA250 set of the NCI Atlas (Jan Řezáč and contributors, CC BY 4.0)
| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| earliest step of the move to MD | 6 | steps | `helpers.visualize_stage_changes(relax_md_trace)`, line "earliest switch, relaxation to MD" |
| latest step of the move to MD | 189 | steps | same output, line "latest switch, relaxation to MD" |
A correct run shows: the relaxations end at very different steps, from a few steps to under 200.
Expect differences: the steps depend on the relaxation method and its force threshold that the agent chooses; the wide spread should remain.
