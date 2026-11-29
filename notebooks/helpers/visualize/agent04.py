# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Result helpers of Agent 04, Made to order: each shows one result and prints its numbers in one line.

The notebook calls them as ``helpers.visualize_<...>(...)`` after
``from helpers import agent04 as helpers``. The figures and tables are drawn
by ``helpers.agent04_plots``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .. import agent04_plots as _plots

__all__ = [
    "visualize_conformers",
    "visualize_scan_structures",
    "visualize_interaction_curves",
    "visualize_ncia_accuracy",
    "visualize_single_molecule_check",
]


def visualize_interaction_curves(scan_labels: Sequence[Mapping[str, Any]], **energies: Any) -> None:
    """Plot the interaction energy E(AB) - E(A) - E(B) along the three pair scans, one line per model.

    Takes ``scan_labels`` from ``helpers.load_nci_scans()`` and one or more
    energies as keywords: ``base=base_energy``, ``d3=d3_energy``,
    ``composed=composed_energy``, ``no_d3=no_d3_energy`` (each (90, 1) or (90,),
    in eV, in the loader's order). The CCSD(T)/CBS references are drawn as open
    circles. With ``base`` and ``no_d3`` and no ``d3``, the plot also shows the
    bare MLIP with D3, which this helper computes with Toolkit's D3 term.

    Prints one line: each model's mean absolute error against the reference in
    kcal/mol, over the 30 scan points and, in brackets, per pair.
    """

    data = _plots.interaction_curves_data(scan_labels, **energies)
    _plots._show(lambda: _plots.build_interaction_figure(data), _plots.ALT_TEXTS["curves"])
    print(_plots.curves_summary(data))


def visualize_ncia_accuracy(ncia_energy: Any) -> None:
    """Plot predicted against CCSD(T)/CBS interaction energy for the 205 NCIA pairs.

    Takes ``ncia_energy``, shape (615, 1) in eV, AB, A, B per pair in the order of
    ``helpers.load_ncia()``; the references are ``helpers.load_ncia_references()``.

    Prints one line: the mean absolute error of ``ncia_energy`` in kcal/mol, beside
    that of the bare AIMNet2, which the helper computes.
    """

    data = _plots.ncia_accuracy_data(ncia_energy)
    _plots._show(lambda: _plots.build_ncia_figure(data), _plots.ALT_TEXTS["ncia"])
    bare = _plots.mae(_plots.interaction_kcal(_plots.bare_ncia_energy()), data["reference"])
    print(_plots.SUMMARY_LINES["ncia"].format(n=len(data["reference"]), mae=data["mae"], bare=bare))


def visualize_single_molecule_check(aimnet_model: Any, composed_model: Any) -> None:
    """Show a table for ethanol: the largest force on an atom with four models, and O-H after relaxing.

    Takes ``aimnet_model`` (the bare AIMNet2) and ``composed_model``; builds the
    D3-only and electrostatics-only variants from them with Toolkit pieces.

    Prints one line: the four largest forces in eV/Å and the two O-H lengths in Å.
    """

    data = _plots.single_molecule_check_data(aimnet_model, composed_model)
    _plots._show(lambda: _plots.build_single_molecule_table(data), _plots.ALT_TEXTS["ethanol"])
    print(_plots.ethanol_summary(data))


def visualize_conformers(
    conformer_batch: Any,
    relaxed_conformers: Any,
    conformer_energy: Any,
    basin_rule: Mapping[str, Any] | Callable[[np.ndarray], int] | None = None,
) -> None:
    """Show the Ramachandran map of the conformer search and a viewer of the lowest-energy conformer.

    Takes ``conformer_batch`` (the starts), ``relaxed_conformers`` (the same
    conformers after relaxing, same order) and ``conformer_energy`` ((n,) or
    (n, 1), in eV, same order). Grey open circles are the starts, green dots the
    relaxed end points, open diamonds published minima. ``basin_rule`` sets how
    end points are counted as basins; see ``agent04_plots.count_basins``.

    Prints one line: the energy of the highest relaxed conformer above the lowest,
    in kcal/mol.
    """

    from IPython.display import display

    from ..viewers_three import show_molecule_three

    data = _plots.conformers_data(conformer_batch, relaxed_conformers, conformer_energy, basin_rule)
    _plots._show(lambda: _plots.build_conformers_figure(data), _plots.ALT_TEXTS["conformers"])
    display(show_molecule_three(data["lowest_atoms"]))
    print(_plots.conformers_summary(data))
    if _plots.SHOW_RANKING:
        _plots._show(lambda: _plots.build_ranking_table(data), _plots.ALT_TEXTS["ranking"])


_SCAN_FRAME_MS = 400  # ms per scan point: ten separations play in about four seconds

# Under each card: the closest contact between the two molecules and its change from the reference
# geometry, in angstrom, following the slider (the numbers glide between scan points as the atoms do).
_SCAN_READOUT_JS = """(function(){
var data=__CONTACTS__,root=document.getElementById('root');
function start(){
  var cards=root.querySelectorAll('.av-card'),slider=root.querySelector('.av-slider');
  if(!slider||cards.length<data.length){requestAnimationFrame(start);return;}
  var outs=[].map.call(cards,function(card){var r=document.createElement('div');r.className='av-readout';
    r.innerHTML='<span class="av-muted">d_min</span> <b></b> <span class="av-muted">\u00c5</span>'
      +'<span style="display:inline-block;width:18px"></span>'
      +'<span class="av-muted">\u0394d_min</span> <b></b> <span class="av-muted">\u00c5</span>';
    card.appendChild(r);return r.querySelectorAll('b');});
  var last=null;
  (function tick(){
    var u=Math.max(0,Math.min(+slider.value,data[0].length-1));
    if(u!==last){last=u;var i=Math.floor(u),j=Math.min(i+1,data[0].length-1),t=u-i;
      data.forEach(function(rows,k){var d=rows[i][0]+(rows[j][0]-rows[i][0])*t,e=rows[i][1]+(rows[j][1]-rows[i][1])*t;
        outs[k][0].textContent=d.toFixed(2);outs[k][1].textContent=(e>0.004?'+':e<-0.004?'\u2212':'')+Math.abs(e).toFixed(2);});}
    requestAnimationFrame(tick);})();
}
start();})();"""


def visualize_scan_structures(scan_structures: Sequence[Any], scan_labels: Sequence[Mapping[str, Any]]) -> None:
    """Play the three molecular pairs of the scans as they are pulled apart, one card per pair.

    Takes ``scan_structures`` and ``scan_labels`` from ``helpers.load_nci_scans()``.
    Shows the ten AB geometries of each pair in the course viewer
    (``shared/alchemi-viewer``, the player of lessons 06 and 08): three light
    cards side by side, the pair's name on each, one Play button and one
    slider for the three cards, with eased motion between the scan points.
    Under each card: the closest contact between the two molecules, d_min, and
    its change from the reference geometry, in angstrom, as in the Core player.
    The pairs are grouped by ``helpers.module02.nci_scan_player_data``.

    Prints: nothing.
    """

    import warnings
    from html import escape

    import pandas as pd
    from IPython.display import HTML, display

    from .. import agent06_views, module02, viewers

    rows = []
    for label in scan_labels:
        for fragment in ("AB", "A", "B"):
            index = int(label[f"idx_{fragment.lower()}"])
            rows.append({
                "system_name": str(label["system_name"]),
                "scale": float(label["scale"]),
                "fragment": fragment,
                "graph_index": index,
                "natoms": len(scan_structures[index]),
            })
    trajectories, fragment_a_sizes, scales = module02.nci_scan_player_data(scan_structures, pd.DataFrame(rows))
    names = list(trajectories)
    frames = {
        "positions": [[atoms.get_positions() for atoms in trajectories[name]] for name in names],
        "numbers": [trajectories[name][0].get_atomic_numbers() for name in names],
    }
    # the closest contact between the two molecules at every scan point, and its change from the
    # reference geometry (scale 1), as the Core player reads them out
    reference = int(np.argmin(np.abs(np.asarray(scales, dtype=float) - 1.0)))
    contacts, pairs = [], []
    for name in names:
        lines = [viewers._closest_interfragment_contact(atoms, fragment_a_sizes[name]) for atoms in trajectories[name]]
        d_min = [float(line["distance_a"]) for line in lines]
        contacts.append([[round(d, 3), round(d - d_min[reference], 3)] for d in d_min])
        pairs.append([[int(k) for k in line["atom_indices"]] for line in lines])
    document = agent06_views.player_html(frames, names, frame_interval_ms=_SCAN_FRAME_MS)
    # the dashed line between the two closest atoms, as in the Core player: the viewer draws it for an
    # item that carries "contact_pairs", one atom pair per scan point
    for k, pair_list in enumerate(pairs):
        marker = '"name":' + viewers._json_for_script(names[k]) + ","
        if document.count(marker) != 1:
            raise RuntimeError(f"could not place the contact line of {names[k]!r}")
        document = document.replace(marker, marker + '"contact_pairs":' + viewers._json_for_script(pair_list) + ",")
    readout = "<script>" + _SCAN_READOUT_JS.replace("__CONTACTS__", viewers._json_for_script(contacts)) + "</script></body>"
    head, sep, tail = document.rpartition("</body>")
    document = head + readout + tail
    height = agent06_views._PLAYER_HEIGHT + 120
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # IPython suggests IFrame for the player's srcdoc
        display(HTML(
            f'<iframe title="{escape(", ".join(names), quote=True)}" srcdoc="{escape(document, quote=True)}" '
            f'style="display:block;width:100%;max-width:{agent06_views.DISPLAY_PX}px;height:{height}px;border:0;'
            'margin:14px 0 4px;background:transparent;" loading="eager"></iframe>'
        ))

