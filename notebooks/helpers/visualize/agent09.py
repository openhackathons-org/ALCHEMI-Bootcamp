# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Result helpers of Agent 09, Small-batch distilled: each is named ``visualize_<what it shows>``.

Every helper draws its figure or table and prints one plain line with the
numbers, so the line is also in the cell's plain-text output. Its docstring
says which names it takes and what it prints. The notebook calls them through
``helpers.agent09`` (``helpers.visualize_<...>(...)``); the words are in
``helpers.agent09_views``, the numbers come from ``helpers.agent09``.
"""

from __future__ import annotations

from .. import agent09_views as _views

__all__ = [
    "visualize_errors",
    "visualize_loss",
    "visualize_speed",
    "visualize_stability",
    "visualize_store",
    "visualize_structure",
    "visualize_student_vs_teacher",
]


def _from_core(name: str):
    """A function of ``helpers.agent09``, looked up when called (that module imports this one)."""

    def call(*args, **kwargs):
        from .. import agent09 as core

        return getattr(core, name)(*args, **kwargs)

    call.__name__ = name
    return call


score = _from_core("score")
errors_by_kind = _from_core("errors_by_kind")
still_liquid = _from_core("still_liquid")
follows_teacher = _from_core("follows_teacher")
partial_rdfs = _from_core("partial_rdfs")
_bin_centres = _from_core("_bin_centres")
compare_on_frames = _from_core("compare_on_frames")
compare_speed = _from_core("compare_speed")
loss_points = _from_core("loss_points")
store_fields = _from_core("store_fields")


def _show_line(text: str) -> None:
    """Show a result line as Markdown and print the same line, so it is also in the cell's plain-text output."""

    from IPython.display import Markdown, display

    display(Markdown(text))
    print(text)


def visualize_loss(loss_history) -> None:
    """Plot the training loss against the step, with one line giving the first, a middle and the last logged loss.

    The middle point is the logged step nearest step 200 in a run longer than 400 steps, otherwise the
    middle logged step.

    ``loss_history`` is a list of losses in the order of training, or of ``(step, loss)`` pairs.

    Takes ``ft_loss_history`` or ``loss_history``. Prints the first, a middle and the last logged loss with their steps.
    """

    import numpy as np

    steps, losses = loss_points(loss_history)
    _views.show(_views.build_loss_figure(steps, losses), _views.LABELS["loss"]["alt"])
    if steps[-1] > _views.LOSS_MIDDLE_MIN_RUN:
        middle = int(np.argmin(np.abs(steps - _views.LOSS_MIDDLE_STEP)))
    else:
        middle = len(steps) // 2
    _show_line(_views.LOSS_LINE.format(
        first=losses[0], first_step=steps[0], middle=losses[middle], middle_step=steps[middle],
        last=losses[-1], last_step=steps[-1],
    ))


def visualize_store(path) -> None:
    """Show what a Zarr store holds: the structures, the atoms, and one row per field.

    Takes ``labeled_path``. Prints the number of structures and atoms and the saved field names.
    """

    from IPython.display import HTML, display

    labels = _views.LABELS["store"]
    sizes, rows = store_fields(path)
    _show_line(_views.STORE_LINE.format(
        structures=sizes["system"], atoms=sizes["atom"], fields=", ".join(row[0] for row in rows)
    ))
    display(HTML(_views.html_table(labels["headers"], rows)))


def visualize_errors(test_path, base_model, finetuned_model=None, student_model=None) -> None:
    """Score the models against DFT on the held-out frames: a table by frame kind, and one line.

    Plot a histogram of the force error (model minus DFT, per component) for the published and the fine-tuned model. The
    table has one row per frame kind and one for all held-out frames; per model
    the energy error (root mean square over frames, meV/atom) and the force
    error (root mean square over components, eV/Å).

    Takes ``test_path``, ``base_model`` and optionally ``finetuned_model`` and ``student_model``. Prints the energy and force errors on all held-out frames: published against fine-tuned, or the student between the two.
    """

    from IPython.display import HTML, display

    labels = _views.LABELS["errors"]
    models = {"published": base_model}
    if finetuned_model is not None:
        models["finetuned"] = finetuned_model
    if student_model is not None:
        models["student"] = student_model
    scores = {key: score(model, test_path) for key, model in models.items()}
    if student_model is None:
        _views.show(
            _views.build_error_histogram_figure(
                [(labels[key], s["reference_forces"], s["model_forces"]) for key, s in scores.items()]
            ),
            labels["alt"],
        )
    rows = errors_by_kind(test_path, scores)
    keys = list(models)
    headers = [labels["frames_kind"], labels["count"]]
    headers += [labels[k] for k in keys] * 2
    groups = [(labels["energy"], len(keys)), (labels["force"], len(keys))]
    table = [
        [kind, row["frames"], *[f"{row[k]['energy']:.1f}" for k in keys], *[f"{row[k]['force']:.3f}" for k in keys]]
        for kind, row in rows.items()
    ]
    display(HTML(_views.html_table(headers, table, groups)))
    line = _views.errors_line(rows, keys)
    if line:
        _show_line(line)


def visualize_stability(student_frames_path, stability=None) -> None:
    """Show whether each copy of the student's run is still liquid: one row per density, and one line.

    Per density: the copies, the target and the mean temperature (K), the
    shortest interatomic distance (Å), the mean squared displacement at the end
    (Å²) and how many copies are still liquid (see ``still_liquid``).

    Takes ``student_frames_path`` and ``stability``. Prints how many copies are still liquid, overall and per density, and whether StabilityMonitor found a divergence.
    """

    from IPython.display import HTML, display

    import numpy as np

    verdict = still_liquid(student_frames_path, stability)
    labels = _views.LABELS["stability"]
    table = []
    for density in sorted({r["density"] for r in verdict["rows"]}):
        group = [r for r in verdict["rows"] if r["density"] == density]
        liquid = (
            labels["of"].format(done=sum(r["liquid"] for r in group), total=len(group))
            if verdict["judged"] else labels["not_judged"]
        )
        table.append([
            f"{density:g}", len(group), f"{group[0]['target_K']:.0f}",
            f"{np.mean([r['mean_T_K'] for r in group]):.0f}", f"{min(r['shortest_A'] for r in group):.2f}",
            f"{np.mean([r['msd_end_A2'] for r in group]):.1f}", liquid,
        ])
    display(HTML(_views.html_table(labels["headers"], table)))
    _show_line(_views.stability_line(verdict))


def visualize_structure(teacher_rdf, student_rdf, labeled_path=None, student_frames_path=None) -> None:
    """Draw the two radial distributions and judge whether the student's structure follows the teacher's.

    ``teacher_rdf`` and ``student_rdf`` are Toolkit ``RadialDistribution``
    curves over all pairs, with the same bins. With both store paths the helper
    adds the curve of each pair of elements (Si-Si, Si-C, C-C) from the same
    stores. A table gives each curve's Jensen-Shannon divergence and highest peaks;
    one line reads the result (see ``follows_teacher``).

    Takes ``teacher_rdf``, ``student_rdf``, ``labeled_path`` and ``student_frames_path``. Prints the divergence over all pairs and the highest peak of each curve, teacher and student.
    """

    from IPython.display import HTML, display

    labels = _views.LABELS["structure"]
    partials = {}
    if labeled_path is not None and student_frames_path is not None:
        partials = partial_rdfs(labeled_path, student_frames_path, teacher_rdf.r_max, teacher_rdf.counts.numel())
    verdict = follows_teacher(teacher_rdf, student_rdf, partials)
    curves = [(labels["total"], _bin_centres(teacher_rdf).numpy(), teacher_rdf.g_r.numpy(), student_rdf.g_r.numpy())]
    for name, (teacher, student) in partials.items():
        curves.append((labels["pairs"][name], _bin_centres(teacher).numpy(), teacher.g_r.numpy(), student.g_r.numpy()))
    _views.show(_views.build_structure_figure(curves), labels["alt"])
    names = {"total": labels["total"], **labels["pairs"]}
    display(HTML(_views.html_table(
        labels["headers"], [[names[n], f"{js:.1e}", f"{t:.2f}", f"{s:.2f}"] for n, js, t, s in verdict["rows"]]
    )))
    _show_line(_views.structure_line(verdict))


def visualize_student_vs_teacher(student_frames_path, teacher_model) -> None:
    """Plot a histogram of the student's force error against the teacher on the student's own frames (per component).

    The teacher computes every frame of ``student_frames_path``; one point is
    one atom in one frame, the length of its force (eV/Å). The table gives the
    frames, the mean teacher force, the student's mean force error (the length
    of the difference vector) and the root mean square difference of the
    energies per atom (meV/atom). One line under the table reads the comparison.

    Takes ``student_frames_path`` and ``finetuned_model``. Prints the student's mean force difference from the teacher and the energy difference (root mean square).
    """

    from IPython.display import HTML, display

    result = compare_on_frames(student_frames_path, teacher_model)
    labels = _views.LABELS["student"]
    _views.show(
        _views.build_student_error_histogram_figure(result["student_components"], result["teacher_components"]),
        labels["alt"],
    )
    gap = result["energy_gap"]
    display(HTML(_views.html_table(
        [labels["frames"], labels["mean_force"], labels["mean_error"], labels["energy_gap"]],
        [[result["frames"], f"{result['mean_teacher_force']:.2f}", f"{result['mean_error']:.2f}",
          "n/a" if gap is None else f"{gap:.0f}"]],
    )))
    _show_line(_views.student_line(result["mean_error"], result["mean_teacher_force"], gap or float("nan")))


def visualize_speed(teacher_model, student_model, starts) -> None:
    """Time the same short MD of the cells in ``starts`` with each model; show MD steps per second and the ratio.

    The line under the figure also gives the number of weights of each model, counted from the models.

    Takes ``finetuned_model``, ``student_model`` and ``test_starts``. Prints MD steps per second of each model, their ratio, how they were timed, and the weights of each model.
    """

    result = compare_speed(teacher_model, student_model, starts)
    result["teacher_weights"] = sum(p.numel() for p in teacher_model.parameters())
    result["student_weights"] = sum(p.numel() for p in student_model.parameters())
    _views.show(
        _views.build_speed_figure(result["teacher_steps_per_s"], result["student_steps_per_s"]),
        _views.LABELS["speed"]["alt"],
    )
    _show_line(_views.speed_line(result))
