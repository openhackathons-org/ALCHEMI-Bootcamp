# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Result helpers of Agent 07, One out, one in: one ``visualize_<what it shows>`` per result.

``helpers.agent07`` re-exports them, so a notebook calls ``helpers.visualize_<...>(...)``.
Each prints one plain line (or a few) with the numbers it shows. Every line and column name
is in ``_LINES`` below.
"""

from __future__ import annotations

import sys

import pandas as pd
import torch

__all__ = [
    "visualize_refill",
    "visualize_routes",
    "visualize_stage_changes",
    "visualize_staged",
]

# Which pair of stages a trace describes, by the name the notebook gives it, and the word for
# the steps of its first stage.
_TRACE_STAGES = {
    "stage_trace": ("NVT", "NVE", "MD steps"),
    "relax_md_trace": ("relaxation", "MD", "steps"),
}

# Every line and column name a view shows the learner.
_LINES = {
    "trace_count": "trajectories",
    "trace_first": "earliest switch, {a} to {b}",
    "trace_last": "latest switch, {a} to {b}",
    "trace_steps": "after {n} {steps}",
    "trace_apart": "first ahead of the last",
    "trace_apart_steps": "by {n} {steps}",
    "trace_same": "Unexpected: every trajectory switched at the same step.",
    "col_route": "Route",
    "col_finished": "Finished",
    "col_admitted": "Admitted inflight",
    "col_seconds": "Elapsed [s]",
    "col_groups": "Groups",
    "col_of": "Of",
    "route_staged": "Run in stages",
    "route_fused": "Fused stages",
    "route_refill": "Fused stages + refill",
    "not_recorded": "not recorded",
    "line_refill": "finished {finished}, admitted inflight {admitted}",
    "line_staged": "groups {groups}, finished {finished} of {total}",
    "line_routes": "staged_seconds {staged:.1f} s, fused_seconds {fused:.1f} s, inflight_seconds {inflight:.1f} s",
    "unexpected_finished": "Unexpected: the routes did not finish the same number of trajectories.",
    "unexpected_admitted": "Unexpected: no trajectory entered after the first batch was full.",
    "unexpected_staged": "Unexpected: {n} of {total} trajectories are in staged_batches.",
}


class _Table(pd.DataFrame):
    """A DataFrame that shows without its 0, 1, 2 index column."""

    @property
    def _constructor(self):
        return _Table

    def _repr_html_(self) -> str:
        return self.to_html(index=False)

    def __repr__(self) -> str:
        return self.to_string(index=False)


def _batches(result) -> list:
    """The finished batches of a route: a sink with ``read()``, one batch, or a list of batches."""

    if hasattr(result, "read"):
        return [result.read()]
    if isinstance(result, (list, tuple)):
        return list(result)
    return [result]


def _ids(result) -> torch.Tensor:
    """The ``simulation_id`` of every finished trajectory of a route, on the host."""

    batches = _batches(result)
    for batch in batches:
        if not hasattr(batch, "simulation_id"):
            raise TypeError(
                "expected the finished batches of a route (a list of Batch, or a store with read()), "
                f"got {type(batch).__name__}"
            )
    if not batches:
        return torch.zeros(0, dtype=torch.long)
    return torch.cat([b.simulation_id.reshape(-1).cpu() for b in batches])


def _notebook_name(value) -> str | None:
    """The name the calling notebook (or step file) gives ``value``."""

    frame = sys._getframe(2)
    while frame is not None:
        if frame.f_globals.get("__name__") != __name__:
            for name in _TRACE_STAGES:
                if frame.f_globals.get(name) is value:
                    return name
        frame = frame.f_back
    return None


def visualize_stage_changes(stage_trace, stages: tuple[str, ...] | None = None) -> None:
    """Print when trajectories moved from the first stage to the second.

    Takes ``stage_trace`` (step 1) or ``relax_md_trace`` (Try it: relax, then MD).
    Prints four lines: "trajectories <count>", "earliest switch, <a> to <b>  after <n> <steps>",
    "latest switch, <a> to <b>  after <n> <steps>" and "first ahead of the last  by <n> <steps>".

    ``stage_trace`` has one row per trajectory (in ``simulation_id`` order) and
    two integer columns: the MD step of the move to the second stage and the MD
    step at which the trajectory finished, both counted from the trajectory's
    own first step. The stage names follow the notebook's name for the trace
    (``stage_trace``: NVT to NVE; ``relax_md_trace``: relaxation to MD), or
    ``stages`` when given: two names, and optionally the word for the steps.
    """

    if stages is None:
        stages = _TRACE_STAGES.get(_notebook_name(stage_trace), ("first stage", "second stage"))
    stages = (*stages, "steps")[:3]
    trace = torch.as_tensor(stage_trace).detach().cpu()
    if trace.ndim != 2 or trace.shape[1] != 2:
        raise ValueError(
            "stage_trace must have one row per trajectory and two columns, "
            f"got {tuple(trace.shape)}"
        )
    a, b, steps = stages
    switch = trace[:, 0]
    first, last = int(switch.min()), int(switch.max())
    rows = [
        (_LINES["trace_count"], str(trace.shape[0])),
        (_LINES["trace_first"].format(a=a, b=b), _LINES["trace_steps"].format(n=first, steps=steps)),
        (_LINES["trace_last"].format(a=a, b=b), _LINES["trace_steps"].format(n=last, steps=steps)),
        (_LINES["trace_apart"], _LINES["trace_apart_steps"].format(n=last - first, steps=steps)),
    ]
    width = max(len(label) for label, _ in rows) + 4
    for label, value in rows:
        print(f"{label:<{width}}{value}")
    if first == last:
        print(_LINES["trace_same"])


def _admitted_inflight(completed):
    """Trajectories that entered after the first active batch, as the store recorded it."""

    return getattr(completed, "admitted_inflight", None)


def visualize_refill(completed, trajectories) -> pd.DataFrame:
    """Return the count of finished trajectories and of late entries.

    Takes ``completed`` (the store of the refill step) and ``trajectories``. Prints one line,
    "finished <n>, admitted inflight <m>", and returns the same two numbers as a table.

    The late entries are counted by the store: the finished trajectories that
    were not in the first active batch.
    """

    ids = _ids(completed)
    admitted = _admitted_inflight(completed)
    if admitted == 0 and len(trajectories) > 0:
        print(_LINES["unexpected_admitted"])
    finished = int(torch.unique(ids).numel())
    admitted = _LINES["not_recorded"] if admitted is None else admitted
    print(_LINES["line_refill"].format(finished=finished, admitted=admitted))
    return _Table([{_LINES["col_finished"]: finished, _LINES["col_admitted"]: admitted}])


def visualize_staged(staged_batches, trajectories) -> pd.DataFrame:
    """Return the number of groups of the staged run and how many trajectories finished.

    Takes ``staged_batches`` and ``trajectories``. Prints one line,
    "groups <g>, finished <n> of <total>", and returns the same numbers as a table.
    """

    ids = _ids(staged_batches)
    finished, total = int(torch.unique(ids).numel()), len(trajectories)
    if finished != total:
        print(_LINES["unexpected_staged"].format(n=finished, total=total))
    print(_LINES["line_staged"].format(groups=len(_batches(staged_batches)), finished=finished, total=total))
    return _Table(
        [
            {
                _LINES["col_groups"]: len(_batches(staged_batches)),
                _LINES["col_finished"]: finished,
                _LINES["col_of"]: total,
            }
        ]
    )


def visualize_routes(*, staged, fused, inflight) -> pd.DataFrame:
    """Return one row per route: finished, admitted inflight and seconds.

    Takes ``staged=(staged_batches, staged_seconds)``, ``fused=(fused_batches, fused_seconds)``
    and ``inflight=(completed, inflight_seconds)``. Prints one line,
    "staged_seconds <s> s, fused_seconds <s> s, inflight_seconds <s> s", then returns the table.

    Each argument is ``(result, seconds)``: the finished batches (a list of
    ``Batch``) for ``staged`` and ``fused``, the store for ``inflight``. A route
    without refill admits nothing after its first batch by construction.
    """

    rows = []
    for name, (result, seconds), refill in (
        (_LINES["route_staged"], staged, False),
        (_LINES["route_fused"], fused, False),
        (_LINES["route_refill"], inflight, True),
    ):
        ids = _ids(result)
        admitted = _admitted_inflight(result)
        if admitted is None:
            admitted = _LINES["not_recorded"] if refill else 0
        rows.append(
            {
                _LINES["col_route"]: name,
                _LINES["col_finished"]: int(torch.unique(ids).numel()),
                _LINES["col_admitted"]: admitted,
                _LINES["col_seconds"]: round(float(seconds), 1),
            }
        )
    table = _Table(rows)
    if table[_LINES["col_finished"]].nunique() != 1:
        print(_LINES["unexpected_finished"])
    if rows[2][_LINES["col_admitted"]] == 0:
        print(_LINES["unexpected_admitted"])
    print(_LINES["line_routes"].format(staged=float(staged[1]), fused=float(fused[1]), inflight=float(inflight[1])))
    return table
