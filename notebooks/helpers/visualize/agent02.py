# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Visualization helpers of Agent 02, Many molecules, one batch: every function named visualize_<what it shows>.

Re-exported from ``helpers.agent02``, so a notebook calls ``helpers.visualize_<...>(...)``.
"""

from __future__ import annotations

import contextlib
import warnings
from pathlib import Path

from ase import Atoms

from .. import agent02_text as T

__all__ = [
    "visualize_batch_rows",
    "visualize_build_routes",
    "visualize_energy_and_forces",
    "visualize_fields",
    "visualize_store",
]


_STYLE = Path(__file__).resolve().parents[3] / "shared" / "alchemi-figure.mplstyle"
DISPLAY_PX = 920


@contextlib.contextmanager
def _course_style():
    """The course figure style (Open Sans, 920 px wide) for everything drawn inside."""

    import matplotlib.pyplot as plt

    from ..common import register_course_fonts

    register_course_fonts()  # before the style names the course font
    with plt.style.context(str(_STYLE)):
        yield


def _show(figure, alt: str) -> None:
    """Show a figure as one picture, at most 920 px wide, with alt text."""

    from base64 import b64encode
    from html import escape
    from io import BytesIO

    import matplotlib.pyplot as plt
    from IPython.display import HTML, display

    buffer = BytesIO()
    with _course_style():
        figure.savefig(buffer, format="png", dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    payload = b64encode(buffer.getvalue()).decode("ascii")
    display(
        HTML(
            f'<img src="data:image/png;base64,{payload}" alt="{escape(alt, quote=True)}" '
            f'style="display:block;box-sizing:border-box;width:100%;max-width:{DISPLAY_PX}px;'
            'height:auto;margin:0">'
        )
    )

# ---------------------------------------------------------------------------
# The views of the results cells (the words are in agent02_text.py)
# ---------------------------------------------------------------------------
def _tensor_of(value):
    import torch

    return value.detach() if isinstance(value, torch.Tensor) else None


def _first_values(tensor, count: int = 3) -> str:
    flat = tensor.reshape(-1)[:count].cpu().tolist()
    shown = ", ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in flat)
    return shown + (", …" if tensor.numel() > count else "")


def _html_table(headers: list[str], rows: list[list[str]]) -> str:
    from html import escape

    head = "".join(f"<th style='text-align:left'>{escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td style='text-align:left'>{escape(str(c))}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _unit(name: str, dtype) -> str:
    """The unit of a field: from the table of units, and 1 for counts and labels."""

    import torch

    if name in T.UNITS:
        return T.UNITS[name]
    return T.UNIT_DIMENSIONLESS if dtype in (torch.int32, torch.int64, torch.int16, torch.int8, torch.bool) else "-"


def _atoms_of(data) -> Atoms:
    from ..viewers import _data_to_atoms

    return _data_to_atoms(data)


def _show_structure_card(atoms: Atoms) -> None:
    """Show one structure as a rotatable 3D view."""

    from IPython.display import display

    from .. import viewers_three

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # IPython suggests IFrame for the viewer's srcdoc
        display(viewers_three.show_structure_three(atoms))


def _field_rows(data) -> list[list[str]]:
    """One row of the field table for each field that is set, and for the two the model call fills in."""

    levels = {
        level: set(data.__dict__.get(f"__{level}_keys__", ()))
        for level in ("node", "edge", "system")
    }
    rows = []
    for name in sorted(levels["node"] | levels["edge"] | levels["system"]):
        tensor = _tensor_of(getattr(data, name, None))
        level = next(lv for lv in ("node", "edge", "system") if name in levels[lv])
        if tensor is not None:
            rows.append(
                [name, str(tuple(tensor.shape)), _unit(name, tensor.dtype), T.LEVEL_NAMES[level], _first_values(tensor), str(tensor.device)]
            )
        elif name in ("forces", "energy"):
            shape = (data.num_nodes, 3) if name == "forces" else (1, 1)
            rows.append([name, str(shape), T.UNITS[name], T.LEVEL_NAMES[level], T.NOT_SET, T.NO_DEVICE])
    return rows


def visualize_fields(data) -> None:
    """Show the fields of one AtomicData: a rotatable molecule and a field table.

    Takes: one ``AtomicData``, for example ``caffeine_data``.
    The table lists the fields that are set and, as "not set yet", the two the model call fills in:
    ``forces`` (one row per atom) and ``energy`` (one row for the whole molecule).
    Prints: the atom count, the fields with one value per atom and those with one for the whole
    molecule, each with its shape, and the device.
    """

    from IPython.display import HTML, display

    _show_structure_card(_atoms_of(data))
    rows = _field_rows(data)
    display(HTML(_html_table(T.FIELD_HEADERS, rows)))

    def listed(owner):
        return ", ".join(f"{r[0]} {r[1]}" + (" (not set yet)" if r[4] == T.NOT_SET else "") for r in rows if r[3] == owner)

    print(T.FIELDS_LINE.format(atoms=data.num_nodes, per_atom=listed(T.LEVEL_NAMES["node"]),
                               per_structure=listed(T.LEVEL_NAMES["system"]), device=data.positions.device))


def _formulas(batch) -> list[str]:
    numbers = batch.atomic_numbers.cpu().numpy()
    counts = batch.num_nodes_per_graph.cpu().tolist()
    out, start = [], 0
    for count in counts:
        out.append(Atoms(numbers=numbers[start : start + count]).get_chemical_formula())
        start += count
    return out


def _lesson_names() -> dict[str, str]:
    """Chemical formula -> molecule name, for the five lesson molecules and the default phenacetin."""

    from ..agent02 import MOLECULES, _build_molecule, _read_saved

    names = {_build_molecule(name).get_chemical_formula(): name for name in MOLECULES}
    names[_read_saved("phenacetin").get_chemical_formula()] = "phenacetin"
    return names


def _batch_rows_inputs(batch) -> dict:
    """Plain lists describing the rows of a batch, for the rows figure and its table."""

    formulas = _formulas(batch)
    names = _lesson_names()
    return {
        "labels": [names.get(f, f) for f in formulas],
        "counts": [int(n) for n in batch.num_nodes_per_graph.cpu().tolist()],
        "batch_idx": [int(i) for i in batch.batch_idx.cpu().tolist()],
        "symbols": [Atoms(numbers=[int(z)]).get_chemical_symbols()[0] for z in batch.atomic_numbers.cpu().tolist()],
    }


def visualize_batch_rows(batch) -> None:
    """Show how the atom rows of a batch belong to the molecules: one coloured strip per molecule.

    Takes: a ``Batch``, for example ``batch`` or ``my_batch``.
    Prints: the number of structures, the atom rows in all, the atoms per molecule in batch order
    (a lesson molecule or phenacetin by name, any other by its formula), and the device.
    """

    from ..batch_rows_figure import draw_batch_rows

    inputs = _batch_rows_inputs(batch)
    counts = ", ".join(f"{name} {n}" for name, n in zip(inputs["labels"], inputs["counts"]))
    line = T.BATCH_ROWS_LINE.format(structures=batch.num_graphs, rows=batch.num_nodes, counts=counts, device=batch.device)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Glyph .* missing from font", category=UserWarning)  # subscripts of a formula label
        _show(draw_batch_rows(**inputs), line)  # the printed line is the alt text
    print(line)


def _column_named(frame, word: str):
    """The first column of a table whose name contains the word; None when there is none."""

    return next((c for c in frame.columns if word in str(c).lower()), None)


def _build_size_line(frame) -> str | None:
    """The line that gives the size of the timing batch, when the table has a structures and an atoms column."""

    import pandas as pd

    structures, atoms, runs = (_column_named(frame, word) for word in ("structures", "atoms", "runs"))
    if structures is None or atoms is None:
        return None
    first = frame.iloc[0]
    text = T.BUILD_SIZE_LINE.format(structures=int(first[structures]), atoms=int(first[atoms]))
    count = first[runs] if runs is not None else None
    if pd.api.types.is_number(count) and count >= 1 and int(count) == count:  # a count of timed builds, not a time
        text += T.BUILD_REPEATS_PART.format(runs=int(count))
    return text + "."


_OTHER_FIELD_WORDS = ("mass", "categor", "veloc", "charge", "cell", "pbc", "momen")  # fields beyond positions and atomic numbers


def _tensor_route_fields_are_named(frame, tensor_row) -> bool:
    """True when the table says that the route from tensors carries positions and atomic numbers only.

    A fields column says so when it lists exactly those two. Without a fields column, the route's name
    says so when it names positions and atomic numbers and no other field.
    """

    fields = _column_named(frame, "field")
    if fields is not None:
        listed = str(tensor_row[fields]).replace(",", " ").split()
        return set(listed) == set(T.PROVISIONAL_TENSOR_FIELDS)
    words = " ".join(str(v).lower() for v in tensor_row.values if isinstance(v, str))
    return "position" in words and "atomic" in words and not any(w in words for w in _OTHER_FIELD_WORDS)


def _build_time(seconds: float) -> str:
    return f"{1e3 * seconds:.1f} ms" if seconds < 1 else f"{seconds:.2f} s"


def visualize_build_routes(build_table) -> None:
    """Show the build_table of the build-routes Try it: the three routes, their times, what each tells you, the order check and the API.

    Takes: ``build_table``, a pandas DataFrame or a list of rows with one row per route and a column of times.
    Prints: the time of each route and the order check.
    """

    import pandas as pd
    from IPython.display import HTML, Markdown, display

    from ..agent02_checks import BUILD_ORDER, build_route_order

    verdict = build_route_order(build_table)
    if verdict["status"] == "unnamed":
        display(Markdown(T.CHECK_LINES["table_unnamed"].split(": ", 1)[1]))
        return
    frame = pd.DataFrame(build_table)
    size_line = _build_size_line(frame)
    if size_line is not None:
        display(Markdown(size_line))
    fields_are_named = _tensor_route_fields_are_named(frame, frame.iloc[verdict["rows"]["tensors"]])
    rows = []
    for role in BUILD_ORDER:
        label, meaning = T.BUILD_ROUTE_TEXT[role]
        if role == "tensors" and fields_are_named:
            label += T.BUILD_TENSOR_FIELDS_MARK.format(words=T.PROVISIONAL_TENSOR_FIELDS_WORDS)
        shown = _build_time(verdict["times"][role])
        if role in verdict["marked"]:
            shown += T.BUILD_UNEXPECTED_MARK
        rows.append([label, shown, meaning])
    display(HTML(_html_table(T.BUILD_HEADERS, rows)))
    usual = verdict["status"] == "usual"
    order = T.BUILD_ORDER_USUAL if usual else T.BUILD_ORDER_UNEXPECTED
    display(Markdown(f"{T.BUILD_ORDER_LINE}: {order}"))
    display(Markdown(T.BUILD_API_BOX))
    times = ", ".join(f"{T.BUILD_ROUTE_TEXT[role][0]} {_build_time(verdict['times'][role])}" for role in BUILD_ORDER)
    print(T.BUILD_ROUTES_LINE.format(times=times, order=f"{T.BUILD_ORDER_LINE.split(': ', 1)[1]}: {order}"))


def _largest_forces(forces, batch_idx, n_structures: int):
    """The largest force magnitude on an atom, for each structure of a batch."""

    import torch

    norms = forces.detach().float().norm(dim=1)  # per-atom force magnitude
    owner = batch_idx.to(norms.device)
    return torch.zeros(n_structures, device=norms.device).scatter_reduce(0, owner, norms, reduce="amax", include_self=False)


def visualize_energy_and_forces(batch, energy, forces) -> None:
    """Show one row per molecule: atoms, energy in eV and largest force in eV/Å (the largest per-atom vector norm).

    Takes: ``batch``, ``energy`` (one row per structure) and ``forces`` (one row per atom).
    Prints: the shapes of ``energy`` and ``forces``, then the energy and largest force of each molecule.
    """

    from IPython.display import HTML, display

    counts = batch.num_nodes_per_graph.cpu().tolist()
    largest = _largest_forces(forces, batch.batch_idx, len(counts))
    rows = [
        [i, formula, counts[i], f"{energy.reshape(-1)[i].item():.3f}", f"{largest[i].item():.3f}"]
        for i, formula in enumerate(_formulas(batch))
    ]
    display(HTML(_html_table(T.RESULTS_HEADERS, rows)))
    names = _batch_rows_inputs(batch)["labels"]
    print(T.RESULTS_LINE.format(energy_shape=tuple(energy.shape), forces_shape=tuple(forces.shape), rows="; ".join(f"{names[r[0]]} {r[3]}, {r[4]}" for r in rows)))


_STORE_LEVELS = {"atom": "node", "edge": "edge", "system": "system"}  # a level as the store names it -> as AtomicData names it


def visualize_store(store_path, batch=None, loaded_batch=None) -> None:
    """Show what a Zarr store holds; with both batches, whether what was read back equals what was saved.

    Takes: ``store_path``; optionally ``batch`` (what was saved) and ``loaded_batch`` (what was read back).
    Without batches it lists the structures of the store with their energy and largest force.
    Prints: the structures and atoms in the store, its fields with their shapes, and with both batches
    "read back equals saved" or "read back differs from saved".
    """

    from IPython.display import HTML, Markdown, display
    from nvalchemi.data.datapipes import AtomicDataZarrReader

    reader = AtomicDataZarrReader(str(store_path))
    sizes = reader.level_sizes()
    display(Markdown(T.STORE_COUNT.format(structures=sizes["system"], atoms=sizes["atom"])))
    if batch is None and loaded_batch is None:
        _show_store_structures(store_path)
        return
    rows = [
        [
            name,
            T.LEVEL_NAMES.get(_STORE_LEVELS.get(field.level, ""), field.level),
            str((sizes.get(field.level, "?"), *field.row_shape)),
            _unit(name, field.dtype),
            str(field.dtype).replace("torch.", ""),
        ]
        for name, field in sorted(reader.schema().items())
    ]
    display(HTML(_html_table(T.STORE_HEADERS, rows)))
    verdict = ""
    if batch is not None and loaded_batch is not None:
        from ..agent02_checks import compare_saved_and_read

        same = compare_saved_and_read(batch, loaded_batch)["same"]
        verdict = T.STORE_EQUAL if same else T.STORE_DIFFERS
        display(Markdown(verdict))
    fields = ", ".join(f"{r[0]} {r[2]}" for r in rows)
    print(T.STORE_LINE.format(structures=sizes["system"], atoms=sizes["atom"], fields=fields, verdict=verdict).rstrip("; "))


def _show_store_structures(store_path) -> None:
    """One row per structure of a store: atoms, energy and largest force."""

    from IPython.display import HTML, display
    from nvalchemi.data.datapipes import AtomicDataZarrReader, Dataset

    dataset = Dataset(AtomicDataZarrReader(str(store_path)), device="cpu")
    loaded = dataset.load_batches([list(range(len(dataset)))])[0]
    counts = loaded.num_nodes_per_graph.cpu().tolist()
    largest = _largest_forces(loaded.forces, loaded.batch_idx, len(counts))
    rows = [[i, counts[i], f"{loaded.energy.reshape(-1)[i].item():.3f}", f"{largest[i].item():.3f}"] for i in range(len(counts))]
    display(HTML(_html_table(T.STORE_PER_STRUCTURE_HEADERS, rows)))
