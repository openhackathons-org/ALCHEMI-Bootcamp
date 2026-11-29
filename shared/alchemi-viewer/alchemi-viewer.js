/* ALCHEMI viewer for the course notebooks (three.js 0.186.1, window.THREE).
 * One plain script, no imports, no network. Defines window.AlchemiViewer:
 *   mountStructure(node, structure, options)  one structure, rotatable (W1 card view)
 *   mountPlayer(root, items, options)         trajectories side by side, one play control (W2)
 * Units: positions in Angstrom, forces in eV/Angstrom.
 *
 * Speed and WebGL contexts (browsers keep at most about 16 per page):
 * - Structure views share one renderer per page. It draws a view, copies the picture into the
 *   view's own 2D canvas and is released when no view is being dragged (idle_release, default on).
 *   A page of structure views therefore holds at most one live context, and none when idle.
 * - A player keeps one renderer for all its cards: one canvas over the card grid, one viewport per
 *   card, no copying.
 * - Phong shading, a sky light and two camera lights: shaders compile in tens of milliseconds, not a second.
 * - Spheres and bonds darken softly toward their edges, like a studio render, so white hydrogen stays
 *   visible on the light panel. It is part of the same shader: no extra draws.
 * - Views are built when they scroll into sight, a few per frame, so the page never freezes.
 *
 * Lighting prototype (viewer-lighting-v1):
 * - Camera, lights and an invisible ground stay fixed; dragging and the slow turn rotate the structure
 *   itself, so shadows and the ground stay right at every angle. Scroll still zooms (OrbitControls).
 * - Lights: sky light, key light high front right (casts shadows atom on atom), soft fill from the left,
 *   rim light from behind, and a top light whose blurred shadow falls on the ground as a contact shadow.
 *   The ground is a one-instance InstancedMesh whose Phong shader keeps only the top light's shadow,
 *   sampled wide (9 x 9 Gaussian) for a soft edge; the key light's shadow never reaches the ground.
 * - Options (defaults): shadows (true), auto_rotate (mountStructure: "hover" for card views shorter
 *   than 260 px, true for larger views; false for the player), rotate_period_s (20). "hover": still
 *   until the pointer is over the view or it has keyboard focus, then the slow turn eases in; it eases
 *   out when the pointer leaves. The turn pauses while dragging, resumes after, and is off under
 *   prefers-reduced-motion.
 *
 * Widgets v2 (28 Nov 2026):
 * - Crystals and slabs: atoms are wrapped into the drawn cell (whole molecules move together), and
 *   atoms of metals and ionic lattices are drawn larger (crystalSizes): metals nearly touch their
 *   neighbours, adsorbed molecules keep their ball-and-stick size.
 * - The framing holds the whole cell box at every turn angle; the hidden ground no longer takes space.
 * - The player plays continuously: atom positions and force colours follow a smooth curve through
 *   the stored frames at the display frame rate, with an eased start and stop. Step and force
 *   readouts show the nearest stored frame; the slider and a pause land exactly on stored frames.
 *
 * Widgets v4 (28 Nov 2026), every addition opt-in, so the Core 00 pages behave as before:
 * - Player without forces: when no item carries fmax or atom_forces (or options.forces is false) there
 *   is no "max |F|" readout and no colour switch; atoms keep their element colours. An item without
 *   atom_count shows its name only. options.step_word sets the counter word ("Step" by default, "" for
 *   none, "Image"). options.fit_all_frames frames every stored frame, not only the first (MD runs).
 * - options.orient "all" faces the two broadest axes of all frames together to the camera (one turn
 *   for a whole path); options.orient_frames gives the point sets to use (both ends of a reaction).
 *   A linear molecule gets a well-defined second axis.
 * - options.dynamic_bonds: bonds found in every stored frame; a bond that forms or breaks grows or
 *   thins smoothly between the two frames instead of popping.
 * - mountStructure options.pickable and on_pick(index, s): a click (no drag) on an atom calls on_pick;
 *   s.setMarks({atoms, lines, labels}) draws highlights, dashed lines and labels over the picture,
 *   following the structure as it turns.
 *
 * 0.5.0 (29 Nov 2026): the widgets v4 viewer, adopted as the one viewer for every 3D widget of the course.
 */
(function () {
  "use strict";
  const THREE = window.THREE;
  const RADII = {"covalent":{"H":0.31,"He":0.28,"Li":1.28,"Be":0.96,"B":0.84,"C":0.76,"N":0.71,"O":0.66,"F":0.57,"Ne":0.58,"Na":1.66,"Mg":1.41,"Al":1.21,"Si":1.11,"P":1.07,"S":1.05,"Cl":1.02,"Ar":1.06,"K":2.03,"Ca":1.76,"Sc":1.7,"Ti":1.6,"V":1.53,"Cr":1.39,"Mn":1.39,"Fe":1.32,"Co":1.26,"Ni":1.24,"Cu":1.32,"Zn":1.22,"Ga":1.22,"Ge":1.2,"As":1.19,"Se":1.2,"Br":1.2,"Kr":1.16,"Rb":2.2,"Sr":1.95,"Y":1.9,"Zr":1.75,"Nb":1.64,"Mo":1.54,"Tc":1.47,"Ru":1.46,"Rh":1.42,"Pd":1.39,"Ag":1.45,"Cd":1.44,"In":1.42,"Sn":1.39,"Sb":1.39,"Te":1.38,"I":1.39,"Xe":1.4,"Cs":2.44,"Ba":2.15,"La":2.07,"Ce":2.04,"Pr":2.03,"Nd":2.01,"Pm":1.99,"Sm":1.98,"Eu":1.98,"Gd":1.96,"Tb":1.94,"Dy":1.92,"Ho":1.92,"Er":1.89,"Tm":1.9,"Yb":1.87,"Lu":1.87,"Hf":1.75,"Ta":1.7,"W":1.62,"Re":1.51,"Os":1.44,"Ir":1.41,"Pt":1.36,"Au":1.36,"Hg":1.32,"Tl":1.45,"Pb":1.46,"Bi":1.48,"Po":1.4,"At":1.5,"Rn":1.5,"Fr":2.6,"Ra":2.21,"Ac":2.15,"Th":2.06,"Pa":2.0,"U":1.96,"Np":1.9,"Pu":1.87},"vdw":{"H":1.2,"He":1.4,"Li":1.82,"Be":1.53,"B":1.92,"C":1.7,"N":1.55,"O":1.52,"F":1.47,"Ne":1.54,"Na":2.27,"Mg":1.73,"Al":1.84,"Si":2.1,"P":1.8,"S":1.8,"Cl":1.75,"Ar":1.88,"K":2.75,"Ca":2.31,"Sc":2.0,"Ti":2.0,"V":2.0,"Cr":2.0,"Mn":2.0,"Fe":2.0,"Co":2.0,"Ni":1.63,"Cu":1.4,"Zn":1.39,"Ga":1.87,"Ge":2.11,"As":1.85,"Se":1.9,"Br":1.85,"Kr":2.02,"Rb":3.03,"Sr":2.49,"Y":2.0,"Zr":2.0,"Nb":2.0,"Mo":2.0,"Tc":2.0,"Ru":2.0,"Rh":2.0,"Pd":1.63,"Ag":1.72,"Cd":1.58,"In":1.93,"Sn":2.17,"Sb":2.06,"Te":2.06,"I":1.98,"Xe":2.16,"Cs":3.43,"Ba":2.49,"La":2.0,"Ce":2.0,"Pr":2.0,"Nd":2.0,"Pm":2.0,"Sm":2.0,"Eu":2.0,"Gd":2.0,"Tb":2.0,"Dy":2.0,"Ho":2.0,"Er":2.0,"Tm":2.0,"Yb":2.0,"Lu":2.0,"Hf":2.0,"Ta":2.0,"W":2.0,"Re":2.0,"Os":2.0,"Ir":2.0,"Pt":1.75,"Au":1.66,"Hg":1.55,"Tl":1.96,"Pb":2.02,"Bi":2.07,"Po":1.97,"At":2.02,"Rn":2.2,"Fr":3.48,"Ra":2.83,"Ac":2.0,"Th":2.0,"Pa":2.0,"U":1.86,"Np":2.0,"Pu":2.0}};
  // One element palette across the course (design kit). Metals sit darker than the light panel.
  const ELEMENT = {
    H: "#E8ECEF", Li: "#C39BD3", B: "#E8A87C", C: "#5C6770", N: "#00A3E0", O: "#E05252", F: "#8DC63F",
    Na: "#A08CD8", Mg: "#D8B26E", Al: "#9C8FB3", Si: "#C9A27E", P: "#F0A23B", S: "#E1C542", Cl: "#4CB944",
    K: "#8F72D8", Ca: "#8FB06A", Sr: "#3E9E96", Ba: "#5C8F6E", Ti: "#9AA7B8", Fe: "#C8743F", Co: "#5A7FC8", Ni: "#63A37A", Cu: "#C47B48",
    Zn: "#8294AE", Br: "#A3473A", Ag: "#8E979F", I: "#8B4FA3", Pt: "#7D8893", Au: "#D9A63A",
  };
  const NONMETAL = new Set(["H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I"]);
  const FORCE_RED = new THREE.Color("#D9534F");
  const FORCE_BASE = new THREE.Color("#C5CBD1");   // colour-by-force mode: every atom neutral grey, red only where the force is large
  const F_LOW = 1.0, F_HIGH = 20.0;  // eV/Angstrom, log scale: element colour at or below F_LOW, full red at or above F_HIGH
  const THEMES = {
    // Panel behind the structure: light sits a step below the kit wash so white hydrogen keeps its
    // edge; dark is the kit wash. Cell lines use line_ref.
    light: { bg: "#E8EBEE", cell: "#B8B8B8", ground: 0x8A939B },
    dark: { bg: "#252C32", cell: "#5E6A74", ground: 0x1A1F23 },
  };
  // Edge darkening: the share of light lost at the silhouette, and how fast it falls off from there.
  const EDGE = { depth: 0.22, power: 1.8 };
  // Lights, in the camera's frame (right, up, toward the camera) and intensities.
  const LIGHT = {
    sky: 0.72, sweep: [0.25, 0.55, 0.8, 0.95], key: [0.9, 0.85, 0.35, 2.7], fill: [-1.0, 0.15, 0.6, 0.32], rim: [-0.35, 0.55, -1.0, 1.8],
    top: [0.0, 1.0, 0.0, 0.35],
  };
  // Shadows: the contact shadow on the ground (darkness, tint, shadow-map size, gap below the lowest atom in
  // Angstrom, Gaussian tap spacing in shadow-map texels) and the key light's shadow of atom on atom (map size, PCF radius, strength).
  const SHADOW = { ground_on: false, ground_opacity: 0.34, ground_color: 0x2B3640, ground_map: 48, ground_step: 1.0, gap: 1.6,
    key_map: 2048, key_radius: 4, key_intensity: 0.65 };
  const TILT = -38 * Math.PI / 180;   // molecules: lean the broad face back so it shows from above and casts a real shadow
  const REDUCED = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : { matches: false };
  const DPR = Math.min(window.devicePixelRatio || 1, 2);
  const T0 = performance.now();
  const stats = { views: 0, built: 0, draws: 0, draw_ms: 0, first_ms: null, first_draw_ms: null, contexts_made: 0, contexts_live: 0 };

  function themeName(opt) {
    if (opt && (opt.theme === "light" || opt.theme === "dark")) return opt.theme;
    try {
      const flag = window.parent && window.parent.document && window.parent.document.body.getAttribute("data-jp-theme-light");
      if (flag === "true") return "light";
      if (flag === "false") return "dark";
    } catch (e) { /* not same-origin */ }
    return "light";   // course default; dark only when JupyterLab says so or the caller asks
  }

  function forceMix(f) {
    if (!(f > F_LOW)) return 0;
    return Math.min(1, Math.log(f / F_LOW) / Math.log(F_HIGH / F_LOW));
  }

  const tmpM = new THREE.Matrix4(), tmpA = new THREE.Vector3(), tmpB = new THREE.Vector3(), tmpMid = new THREE.Vector3();
  const tmpDir = new THREE.Vector3(), tmpQ = new THREE.Quaternion(), tmpS = new THREE.Vector3(), tmpP = new THREE.Vector3();
  const CONTACT_DASHES = 6;   // rods in the dashed contact line
  const UP = new THREE.Vector3(0, 1, 0), tmpC = new THREE.Color();
  const tmpV = new THREE.Vector3(), tmpQ2 = new THREE.Quaternion();

  // Rotate so the two broadest axes face the camera (power iteration on the 3x3 covariance).
  function viewFrame(pos) {
    const n = pos.length, c = [0, 0, 0];
    pos.forEach(p => { c[0] += p[0] / n; c[1] += p[1] / n; c[2] += p[2] / n; });
    const cov = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    pos.forEach(p => { const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]]; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) cov[i][j] += d[i] * d[j]; });
    const axes = [];
    for (let k = 0; k < 2; k++) {
      let v = k === 0 ? [1, 0.3, 0.2] : [0.2, 1, 0.3];
      for (let it = 0; it < 60; it++) {
        let w = [0, 1, 2].map(i => cov[i][0] * v[0] + cov[i][1] * v[1] + cov[i][2] * v[2]);
        axes.forEach(a => { const d = w[0] * a[0] + w[1] * a[1] + w[2] * a[2]; w = w.map((x, i) => x - d * a[i]); });
        let l = Math.hypot(...w);
        if (l < 1e-6 * (1 + Math.abs(cov[0][0] + cov[1][1] + cov[2][2])) && axes.length) {
          // v4: a linear molecule has no second spread; take any axis square to the first
          const a = axes[0], e = Math.abs(a[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0], d = e[0] * a[0] + e[1] * a[1] + e[2] * a[2];
          w = e.map((x, i) => x - d * a[i]); l = Math.hypot(...w);
        }
        l = l || 1; v = w.map(x => x / l);
      }
      axes.push(v);
    }
    const a3 = [axes[0][1] * axes[1][2] - axes[0][2] * axes[1][1], axes[0][2] * axes[1][0] - axes[0][0] * axes[1][2], axes[0][0] * axes[1][1] - axes[0][1] * axes[1][0]];
    const M = [axes[0], axes[1], a3];
    return p => { const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]]; return M.map(a => a[0] * d[0] + a[1] * d[1] + a[2] * d[2]); };
  }

  // Bonds: two bondable atoms closer than 1.15 x the sum of covalent radii.
  function findBonds(p, cov, bondable) {
    const out = [], n = p.length;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      if (!bondable[i] || !bondable[j]) continue;
      const d = Math.hypot(p[i][0] - p[j][0], p[i][1] - p[j][1], p[i][2] - p[j][2]);
      if (d > 0.4 && d < 1.15 * (cov[i] + cov[j])) out.push([i, j]);
    }
    return out;
  }
  function inv3(m) {
    const [a, b, c] = m, det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
    if (!det) return null;
    const r = [[b[1] * c[2] - b[2] * c[1], a[2] * c[1] - a[1] * c[2], a[1] * b[2] - a[2] * b[1]],
      [b[2] * c[0] - b[0] * c[2], a[0] * c[2] - a[2] * c[0], a[2] * b[0] - a[0] * b[2]],
      [b[0] * c[1] - b[1] * c[0], a[1] * c[0] - a[0] * c[1], a[0] * b[1] - a[1] * b[0]]];
    return r.map(row => row.map(v => v / det));
  }
  // Fractional coordinates of p for cell rows a, b, c (p = f0 a + f1 b + f2 c), with M = inverse of the cell.
  const frac = (p, M) => [0, 1, 2].map(k => p[0] * M[0][k] + p[1] * M[1][k] + p[2] * M[2][k]);

  // Wrap atoms that sit outside the cell back inside it, by whole cell vectors, the same shift in every
  // frame. Bonded groups (molecules) move as one, by their centre. Decided on the last frame (relaxed),
  // with a small tolerance, so atoms on a cell face stay on that face.
  function wrapIntoCell(frames, cell, bonds) {
    const M = cell && inv3(cell); if (!M) return frames;
    const ref = frames[frames.length - 1], n = ref.length, group = ref.map((_, i) => i);
    const root = i => { while (group[i] !== i) i = group[i] = group[group[i]]; return i; };
    bonds.forEach(([i, j]) => { group[root(i)] = root(j); });
    const members = new Map();
    for (let i = 0; i < n; i++) { const r = root(i); if (!members.has(r)) members.set(r, []); members.get(r).push(i); }
    const shift = ref.map(() => null), TOL = 0.02;
    members.forEach(ids => {
      const c = [0, 0, 0]; ids.forEach(i => { for (let k = 0; k < 3; k++) c[k] += ref[i][k] / ids.length; });
      const f = frac(c, M), s = f.map(v => (v < -TOL || v >= 1 + TOL) ? -Math.floor(v) : 0);
      if (s[0] || s[1] || s[2]) {
        const d = [0, 1, 2].map(k => s[0] * cell[0][k] + s[1] * cell[1][k] + s[2] * cell[2][k]);
        ids.forEach(i => { shift[i] = d; });
      }
    });
    if (!shift.some(Boolean)) return frames;
    return frames.map(fr => fr.map((p, i) => shift[i] ? [p[0] + shift[i][0], p[1] + shift[i][1], p[2] + shift[i][2]] : p));
  }

  // Atom radii for crystals and slabs. Elements whose atoms sit nearest to atoms of a metal pack as a
  // metal: radius 0.46 x their metal-metal distance (neighbours nearly touch), kept clear of adsorbed
  // atoms. Other metal atoms, and nonmetal atoms with no bond (lattice oxygen, an adatom), are ionic:
  // radius 0.32 x the distance to the nearest atom. Bonded nonmetals (molecules, linkers, Si, graphene)
  // keep the ball-and-stick size. No atom gets smaller than its base size. Medians per element over the
  // structure (minimum image), so one displaced atom does not change its element's size.
  const IONIC = 0.32;
  function crystalSizes(symbols, p, cell, base, bonded) {
    const n = symbols.length, M = cell && inv3(cell);
    const images = [];
    if (M) { for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) images.push([0, 1, 2].map(k => a * cell[0][k] + b * cell[1][k] + c * cell[2][k])); }
    else images.push([0, 0, 0]);
    const D = (i, j) => { let m = Infinity; for (const s of images) m = Math.min(m, Math.hypot(p[j][0] + s[0] - p[i][0], p[j][1] + s[1] - p[i][1], p[j][2] + s[2] - p[i][2])); return m; };
    const metal = symbols.map(s => !NONMETAL.has(s));
    if (!metal.some(Boolean)) return base;
    const nnAny = new Array(n).fill(Infinity), nnMetal = new Array(n).fill(Infinity), dist = [];
    for (let i = 0; i < n; i++) {
      dist.push(new Float64Array(n));
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const d = j < i ? dist[j][i] : D(i, j); dist[i][j] = d;
        if (d < 0.4) continue;
        nnAny[i] = Math.min(nnAny[i], d); if (metal[j]) nnMetal[i] = Math.min(nnMetal[i], d);
      }
    }
    const median = a => { const s = a.filter(Number.isFinite).sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN; };
    const bySym = {};
    symbols.forEach((s, i) => { (bySym[s] = bySym[s] || []).push(i); });
    const size = base.slice(), kind = {};
    for (const s in bySym) {
      const ids = bySym[s];
      if (metal[ids[0]]) {
        const dm = median(ids.map(i => nnMetal[i])), da = median(ids.map(i => nnAny[i]));
        kind[s] = dm <= 1.1 * da ? ["metal", 0.46 * dm] : ["ionic", IONIC * da];
      } else if (ids.every(i => !bonded[i])) {
        kind[s] = ["ionic", IONIC * median(ids.map(i => nnAny[i]))];
      }
    }
    for (const s in kind) bySym[s].forEach(i => { if (kind[s][1] > size[i]) size[i] = kind[s][1]; });
    // On a metal (a slab), adsorbed molecules are drawn 1.2 x their ball-and-stick size, so they stay
    // easy to see next to the larger metal atoms.
    if (Object.values(kind).some(k => k[0] === "metal")) for (let i = 0; i < n; i++) if (!metal[i] && bonded[i]) size[i] = 1.2 * base[i];
    // Keep metal spheres clear of adsorbed atoms (bonded nonmetals and adatoms): one cap per element.
    for (const s in kind) {
      if (kind[s][0] !== "metal") continue;
      let cap = Infinity;
      for (const i of bySym[s]) for (let j = 0; j < n; j++) if (!metal[j]) cap = Math.min(cap, dist[i][j] - size[j] - 0.05);
      bySym[s].forEach(i => { size[i] = Math.max(base[i], Math.min(size[i], cap)); });
    }
    return size;
  }

  // Uniform Catmull-Rom through stored values: passes through every frame, continuous velocity.
  const cr = (a, b, c, d, t) => 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t * t * t);

  // Geometry and materials are plain objects; any renderer uploads them on first use.
  // The vendored build exports only what the viewer uses (no Mesh, Group, PlaneGeometry, ShaderMaterial,
  // render targets): the ground is a one-instance InstancedMesh over a hand-made quad with a Phong material.
  function quad() {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute([-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1], 3));
    g.setAttribute("normal", new THREE.Float32BufferAttribute([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0], 3));
    g.setIndex([0, 2, 1, 0, 3, 2]);
    return g;
  }
  const GEO = { sphere: new THREE.SphereGeometry(1, 32, 20), stick: new THREE.CylinderGeometry(1, 1, 1, 16, 1, true), ground: quad() };
  const MAT = {
    atom: new THREE.MeshPhongMaterial({ shininess: 70, specular: 0x7a7a7a }),
    stick: new THREE.MeshPhongMaterial({ shininess: 50, specular: 0x4a4a4a }),
    cell: { light: new THREE.LineBasicMaterial({ color: THEMES.light.cell }), dark: new THREE.LineBasicMaterial({ color: THEMES.dark.cell }) },
    ground: new THREE.MeshPhongMaterial({ color: SHADOW.ground_color, transparent: true, opacity: SHADOW.ground_opacity, depthWrite: false }),
  };
  [MAT.atom, MAT.stick].forEach(m => {
    m.onBeforeCompile = sh => {
      sh.fragmentShader = sh.fragmentShader.replace("#include <opaque_fragment>", `
        { float edge = 1.0 - abs(dot(normalize(normal), normalize(vViewPosition)));
          outgoingLight *= 1.0 - ${EDGE.depth.toFixed(2)} * pow(edge, ${EDGE.power.toFixed(2)}); }
        #include <opaque_fragment>`);
    };
    m.customProgramCacheKey = () => "av-edge";
  });
  // Ground: draws only the shadow of the top light (directional shadow 1; the key light is 0), sampled
  // over a 9 x 9 Gaussian of a small shadow map, so the contact shadow is soft. The key light's shadow
  // never reaches the ground.
  MAT.ground.onBeforeCompile = sh => {
    sh.fragmentShader = sh.fragmentShader.replace("#include <opaque_fragment>", `
      float groundLit = 1.0;
      #if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 1 && defined( SHADOWMAP_TYPE_PCF )
      {
        vec4 sc = vDirectionalShadowCoord[ 1 ]; sc.xyz /= sc.w;
        vec2 texel = ${SHADOW.ground_step.toFixed(2)} / directionalLightShadows[ 1 ].shadowMapSize;
        float z = sc.z + directionalLightShadows[ 1 ].shadowBias, sum = 0.0, wsum = 0.0;
        for ( int i = -4; i <= 4; i ++ ) for ( int j = -4; j <= 4; j ++ ) {
          float w = exp( -float( i * i + j * j ) / 10.0 );
          sum += w * texture( directionalShadowMap[ 1 ], vec3( sc.xy + vec2( float( i ), float( j ) ) * texel, z ) );
          wsum += w;
        }
        groundLit = sum / wsum;
      }
      #endif
      gl_FragColor = vec4( diffuse, opacity * ( 1.0 - groundLit ) );`);
  };
  MAT.ground.customProgramCacheKey = () => "av-ground";

  function makeRenderer(canvas) {
    const r = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
    r.setPixelRatio(DPR);
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.shadowMap.enabled = true;   // default type in r186: PCF, filtered with shadow.radius
    stats.contexts_made++; stats.contexts_live++;
    return r;
  }
  function dropRenderer(r) {
    r.dispose(); r.forceContextLoss(); stats.contexts_live--;
  }

  /* One structure scene: atoms, bonds, cell, camera and lights. It owns no renderer. */
  class View {
    setColorMode(mode) { this.colorMode = mode; const u = this.frame; this.frame = -1; this.setFrame(u); this.dirty = true; }
    constructor(sys, opt, seeThrough) {
      const name = themeName(opt), th = THEMES[name];
      this.n = sys.symbols.length;
      // Periodic systems keep the lab frame with z straight up on screen (three.js up is +y);
      // molecules turn their two broadest axes to the camera, then lean back by TILT.
      const periodic = !!sys.periodic || (sys.cell_edges || []).length > 0;
      const o = opt || {};
      this.shadows = o.shadows !== false;
      this.fitAll = !!o.fit_all_frames;
      // Turn: "always", "hover" (only while pointed at or focused) or "off". gain eases between 0 and 1.
      this.turnMode = o.auto_rotate === "hover" ? "hover" : (o.auto_rotate ? "always" : "off");
      this.autoRotate = this.turnMode !== "off";
      this.gain = this.turnMode === "always" ? 1 : 0;
      this.hovered = false;
      this.period = +o.rotate_period_s > 0 ? +o.rotate_period_s : 20;
      this.vel = new THREE.Vector3();
      this.q = new THREE.Quaternion();   // the structure's turn about its pivot
      // v4: orient from given point sets (options.orient_frames) or from all frames (orient "all").
      const orientSet = Array.isArray(o.orient_frames) && o.orient_frames.length ? o.orient_frames
        : (o.orient === "all" ? sys.frames : [sys.frames[0]]);
      const frame0 = periodic ? (p => [p[0], p[2], -p[1]]) : viewFrame([].concat(...orientSet));
      const ct = Math.cos(TILT), st = Math.sin(TILT);
      const toView = periodic ? frame0 : (p => { const q = frame0(p); return [q[0], q[1] * ct - q[2] * st, q[1] * st + q[2] * ct]; });
      const hasMetal = sys.symbols.some(s => !NONMETAL.has(s));
      const cov = sys.symbols.map(s => RADII.covalent[s] || 0.8);
      const bondable = sys.symbols.map(s => !(periodic && hasMetal && !NONMETAL.has(s)));
      // Bonds from the first frame; wrapping and the view turn keep every distance, so they hold after both.
      let bonds = findBonds(sys.frames[0], cov, bondable);
      // v4: bonds per stored frame; the union is drawn, each bond weighted by whether it exists in that frame.
      this.bondOn = null;
      if (o.dynamic_bonds && sys.frames.length > 1) {
        const per = sys.frames.map(fr => new Set(findBonds(fr, cov, bondable).map(([i, j]) => i + "-" + j)));
        const keys = []; per.forEach(s => s.forEach(k => { if (!keys.includes(k)) keys.push(k); }));
        bonds = keys.map(k => k.split("-").map(Number));
        this.bondOn = keys.map(k => per.map(s => (s.has(k) ? 1 : 0)));
      }
      const raw = periodic && sys.cell ? wrapIntoCell(sys.frames, sys.cell, bonds) : sys.frames;
      this.frames = raw.map(fr => fr.map(toView));
      this.cellEdges = (sys.cell_edges || []).map(e => [toView(e.start), toView(e.end)]);
      this.periodic = periodic;
      const scene = new THREE.Scene();
      // The player draws on a transparent overlay; the rounded card panel behind it is the background.
      scene.background = seeThrough ? null : new THREE.Color(th.bg);
      scene.add(new THREE.HemisphereLight(0xffffff, th.ground, LIGHT.sky));
      this.camera = new THREE.PerspectiveCamera(30, 1, 0.05, 4000);
      scene.add(this.camera); this.scene = scene;
      // Lights stay fixed in the world (placed in placeLights); the structure turns under them.
      // Shadow casters first (key, then top) so the ground shader finds the top light at index 1.
      this.lights = {};
      for (const k of ["key", "top", "fill", "rim", "sweep"]) {
        const l = new THREE.DirectionalLight(0xffffff, LIGHT[k][3]); scene.add(l); scene.add(l.target); this.lights[k] = l;
      }
      if (this.shadows) {
        const k = this.lights.key, t = this.lights.top;
        k.castShadow = true; k.shadow.mapSize.set(SHADOW.key_map, SHADOW.key_map);
        k.shadow.radius = SHADOW.key_radius; k.shadow.intensity = SHADOW.key_intensity;
        k.shadow.bias = -0.0005; k.shadow.normalBias = 0.02;
        // The top light's shadow is for the ground only: intensity 0 leaves the atoms untouched.
        t.castShadow = true; t.shadow.mapSize.set(SHADOW.ground_map, SHADOW.ground_map);
        t.shadow.intensity = 0; t.shadow.bias = -0.002;
      }
      this.base = sys.symbols.map(s => new THREE.Color(ELEMENT[s] || "#9AA3AB"));
      this.size = sys.symbols.map(s => 0.25 * (RADII.vdw[s] || 2.0) * (periodic && !NONMETAL.has(s) ? 1.25 : 1));
      if (periodic) {
        const bonded = sys.symbols.map(() => false); bonds.forEach(([i, j]) => { bonded[i] = bonded[j] = true; });
        // Sizes from the last frame (relaxed in the player), so a distorted start does not set them.
        this.size = crystalSizes(sys.symbols, raw[raw.length - 1], sys.cell, this.size, bonded);
      }
      // Opt-in: one size factor per atom (sys.atom_scale), for example small lattice atoms away from a defect.
      if (Array.isArray(sys.atom_scale) && sys.atom_scale.length === this.n) {
        this.size = this.size.map((s, i) => s * (+sys.atom_scale[i] > 0 ? +sys.atom_scale[i] : 1));
      }
      // Pivot first: instance and line positions are stored relative to it, and each part carries the turn.
      this.fit();
      const c = this.pivotC;
      this.parts = [];
      this.atoms = new THREE.InstancedMesh(GEO.sphere, MAT.atom, this.n);
      this.atoms.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      this.atoms.frustumCulled = false;
      scene.add(this.atoms); this.parts.push(this.atoms);
      this.bonds = bonds;   // found once; never recomputed per frame
      if (this.bonds.length) {
        this.sticks = new THREE.InstancedMesh(GEO.stick, MAT.stick, 2 * this.bonds.length);
        this.sticks.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        this.sticks.frustumCulled = false;
        scene.add(this.sticks); this.parts.push(this.sticks);
      }
      if (this.cellEdges.length) {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.Float32BufferAttribute(this.cellEdges.flat(2).map((v, i) => v - [c.x, c.y, c.z][i % 3]), 3));
        const lines = new THREE.LineSegments(g, MAT.cell[name]); scene.add(lines); this.parts.push(lines);
      }
      // Opt-in: a dashed line between one atom pair per stored frame (sys.contact_pairs = [[i, j], ...]),
      // drawn as short rods so it has a visible width; used for the closest contact in the scan player.
      if (Array.isArray(sys.contact_pairs) && sys.contact_pairs.length) try {
        this.contactPairs = sys.contact_pairs;
        this.contact = new THREE.InstancedMesh(GEO.stick, new THREE.MeshPhongMaterial({ color: 0x000000, emissive: 0x2E6F9E, shininess: 0 })   /* flat blue: the vendored three build has no MeshBasicMaterial */, CONTACT_DASHES);
        this.contact.frustumCulled = false; this.contact.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        scene.add(this.contact); this.parts.push(this.contact);
      } catch (e) { this.contact = null; }   // the line is an extra: a failure here must never blank the structure
      this.parts.forEach(m => m.position.copy(c));
      if (this.shadows) {
        for (const m of [this.atoms, this.sticks]) if (m) { m.castShadow = m.receiveShadow = true; }
        this.ground = new THREE.InstancedMesh(GEO.ground, MAT.ground, 1);
        this.ground.receiveShadow = true; this.ground.frustumCulled = false;
        scene.add(this.ground);
        this.ground.visible = SHADOW.ground_on;   // educator, 28 Nov: no ground shadow
      }
      this.placeLights();
      this.updateGround();
      this.forces = sys.atom_forces || null;
      this.frame = -1;
      this.setFrame(0);
      stats.built++;
    }
    attach(element) {
      // OrbitControls keeps zoom and pan; rotation turns the structure (turn), not the camera,
      // so the lights, the ground and its shadow stay put.
      this.controls = new THREE.OrbitControls(this.camera, element);
      this.controls.enableDamping = true; this.controls.dampingFactor = 0.12;
      this.controls.enableRotate = false;
      this.controls.target.copy(this.center); this.controls.update();
      this.controls.addEventListener("change", () => { this.dirty = true; });
      const ptrs = new Map();
      element.addEventListener("pointerdown", e => {
        if (e.pointerType === "mouse" && e.button !== 0) return;
        ptrs.set(e.pointerId, [e.clientX, e.clientY]);
        this.dragging = ptrs.size === 1; this.vel.set(0, 0);
        try { element.setPointerCapture(e.pointerId); } catch (err) { /* not capturable */ }
      });
      element.addEventListener("pointermove", e => {
        const p = ptrs.get(e.pointerId); if (!p) return;
        const dx = e.clientX - p[0], dy = e.clientY - p[1]; p[0] = e.clientX; p[1] = e.clientY;
        if (!this.dragging || ptrs.size !== 1) return;
        const k = 2 * Math.PI / (element.clientHeight || 1);   // as OrbitControls: one panel height is one turn
        this.turn(dx * k, dy * k); this.vel.set(dx * k, dy * k); this.lastDrag = performance.now();
      });
      const up = e => {
        if (!ptrs.delete(e.pointerId)) return;
        if (ptrs.size) return;
        this.dragging = false; this.released = performance.now();
        if (this.released - (this.lastDrag || 0) > 80) this.vel.set(0, 0);   // held still before letting go: no glide
      };
      element.addEventListener("pointerup", up); element.addEventListener("pointercancel", up);
    }
    // Turn the structure: ay about the vertical, ax about the screen's horizontal axis.
    turn(ay, ax) {
      if (ay) { tmpQ2.setFromAxisAngle(UP, ay); this.q.premultiply(tmpQ2); }
      if (ax) { tmpQ2.setFromAxisAngle(this.right, ax); this.q.premultiply(tmpQ2); this.tilted = true; }
      this.parts.forEach(m => m.quaternion.copy(this.q));
      this.dirty = true;
    }
    fit() {
      // Points to frame, each with its atom radius: the structure and, for crystals and slabs, every
      // corner of the cell box (v2: the whole box, so its lines are never cut by the panel edge).
      const p0 = this.frames[0];
      let pts = p0.map((p, i) => [p[0], p[1], p[2], this.size[i]]);
      if (this.fitAll && this.frames.length > 1) {   // v4: every stored frame (at most about 60, evenly spaced)
        const every = Math.max(1, Math.ceil(this.frames.length / 60));
        const n = this.frames.length, ids = [];
        for (let f = every; f < n; f += every) ids.push(f);
        if (ids[ids.length - 1] !== n - 1) ids.push(n - 1);
        for (const f of ids) pts = pts.concat(this.frames[f].map((p, i) => [p[0], p[1], p[2], this.size[i]]));
      }
      if (this.cellEdges.length) pts = pts.concat(this.cellEdges.flat().map(p => [p[0], p[1], p[2], 0]));
      // Pivot: the centre of the structure's box. Everything below is measured from it.
      const bl = [Infinity, Infinity, Infinity], bh = [-Infinity, -Infinity, -Infinity];
      for (const p of pts) for (let k = 0; k < 3; k++) { bl[k] = Math.min(bl[k], p[k] - p[3]); bh[k] = Math.max(bh[k], p[k] + p[3]); }
      const c = this.pivotC = new THREE.Vector3((bl[0] + bh[0]) / 2, (bl[1] + bh[1]) / 2, (bl[2] + bh[2]) / 2);
      const local = pts.map(p => [p[0] - c.x, p[1] - c.y, p[2] - c.z, p[3]]);
      this.localAtoms = local.slice(0, this.n);   // the first frame (ground height)
      this.bound = Math.max(...local.map(p => Math.hypot(p[0], p[1], p[2]) + p[3]));
      // Frame what the view will show: the structure over a whole turn when it turns, and the ground shadow.
      // v2: crystals and slabs too, even when still (the player): a drag must not push the cell box out of the panel.
      const turns = this.autoRotate || this.cellEdges.length ? 16 : 1, fitPts = [];
      for (let t = 0; t < turns; t++) {
        const a = 2 * Math.PI * t / turns, ca = Math.cos(a), sa = Math.sin(a);
        for (const p of local) fitPts.push([c.x + p[0] * ca + p[2] * sa, c.y + p[1], c.z - p[0] * sa + p[2] * ca, p[3]]);
      }
      if (this.shadows && SHADOW.ground_on) {   // the ground takes space only when it is drawn
        const low = Math.min(...this.localAtoms.map(p => p[1] - p[3])) - SHADOW.gap;
        const ring = 0.75 * Math.max(...this.localAtoms.map(p => Math.hypot(p[0], p[2]) + p[3]));
        for (let t = 0; t < 16; t++) { const a = 2 * Math.PI * t / 16; fitPts.push([c.x + ring * Math.cos(a), c.y + low, c.z + ring * Math.sin(a), 0]); }
      }
      pts = fitPts;
      this.fitPts = pts;
      // A little higher than before (about 22 degrees) so the ground and its shadow show.
      this.dir = new THREE.Vector3(0.38, 0.45, 1).normalize();
      this.right = this.axes(this.dir)[0];
      // Centre on the box the structure covers on screen from the first view direction.
      const ax = this.axes(this.dir), lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (const p of pts) for (let k = 0; k < 3; k++) {
        const d = ax[k].x * p[0] + ax[k].y * p[1] + ax[k].z * p[2];
        lo[k] = Math.min(lo[k], d - p[3]); hi[k] = Math.max(hi[k], d + p[3]);
      }
      this.center = new THREE.Vector3();
      for (let k = 0; k < 3; k++) this.center.addScaledVector(ax[k], (lo[k] + hi[k]) / 2);
      this.camera.lookAt(this.center);
    }
    // Lights in the camera's frame at the first view direction, aimed at the pivot; they never move after.
    placeLights() {
      const ax = this.axes(this.dir), c = this.pivotC, R = this.bound;
      for (const k in this.lights) {
        const l = this.lights[k], v = LIGHT[k];
        if (k === "top") tmpV.set(0, 1, 0);   // straight down in the world, whatever the camera tilt
        else tmpV.set(0, 0, 0).addScaledVector(ax[0], v[0]).addScaledVector(ax[1], v[1]).addScaledVector(ax[2], v[2]).normalize();
        (this.lightDir = this.lightDir || {})[k] = tmpV.clone();
        l.position.copy(c).addScaledVector(tmpV, R + 2); l.target.position.copy(c);
        l.updateMatrixWorld(); l.target.updateMatrixWorld();
      }
      if (this.shadows) {
        const cam = this.lights.key.shadow.camera;
        cam.left = cam.bottom = -R; cam.right = cam.top = R; cam.near = 0.5; cam.far = 2 * R + 2.5;
        cam.updateProjectionMatrix();
        // Top light: straight down onto the ground; its map covers the structure at any angle.
        const S = R + 0.5, top = this.lights.top.shadow.camera;
        top.left = top.bottom = -S; top.right = top.top = S; top.near = 0.5; top.far = 2 * R + 3 + SHADOW.gap;
        top.updateProjectionMatrix();
        this.ground.scale.set(S, 1, S);
      }
    }
    // The key and rim lights sway about the vertical as the structure turns (opposite ways), so the
    // lit side and the highlights travel over the atoms instead of standing still.
    swayLights(angle) {
      if (!this.lightDir) return;
      const c = this.pivotC, R = this.bound;
      for (const [k, sign] of [["sweep", 1], ["rim", -0.6]]) {
        const l = this.lights[k], d = this.lightDir[k].clone().applyAxisAngle(UP, sign * angle);
        l.position.copy(c).addScaledVector(d, R + 2); l.updateMatrixWorld();
      }
    }
    // The ground sits a small gap below the lowest atom. A turn about the vertical never changes that
    // height; a vertical drag does, and the ground follows it.
    updateGround() {
      if (!this.shadows) return;
      const q = this.q, c = this.pivotC;
      let low = Infinity;
      for (const p of this.localAtoms) { tmpV.set(p[0], p[1], p[2]).applyQuaternion(q); low = Math.min(low, tmpV.y - p[3]); }
      this.ground.position.set(c.x, c.y + low - SHADOW.gap, c.z);
    }
    // Screen axes for a camera looking back along dir with +y up: right, up, toward the camera.
    axes(dir) {
      const back = dir.clone().normalize(), right = new THREE.Vector3().crossVectors(UP, back).normalize();
      return [right, new THREE.Vector3().crossVectors(back, right), back];
    }
    // Camera distance from the centre that keeps every point and its radius inside the view.
    fitDistance(dir, tanH, tanV) {
      const ax = this.axes(dir), c = this.center;
      let dist = 0;
      for (const p of this.fitPts) {
        const x = p[0] - c.x, y = p[1] - c.y, z = p[2] - c.z;
        const sx = Math.abs(ax[0].x * x + ax[0].y * y + ax[0].z * z) + p[3];
        const sy = Math.abs(ax[1].x * x + ax[1].y * y + ax[1].z * z) + p[3];
        const sz = ax[2].x * x + ax[2].y * y + ax[2].z * z;
        dist = Math.max(dist, Math.max(sx / tanH, sy / tanV) + sz + p[3]);
      }
      return dist;
    }
    setAspect(a) {
      if (a === this.aspect) return;
      this.aspect = a; this.camera.aspect = a; this.camera.updateProjectionMatrix();
      // Fit the structure's outline in the view with a small margin, keeping the view direction.
      const tanV = 0.9 * Math.tan(this.camera.fov * Math.PI / 360), tanH = tanV * a;
      const dir = this.placed ? tmpP.copy(this.camera.position).sub(this.center).normalize().clone() : this.dir;
      const dist = this.fitDistance(dir, tanH, tanV);
      this.camera.position.copy(this.center).addScaledVector(dir, dist);
      this.placed = true;
      if (this.controls) this.controls.update();
      this.dirty = true;
    }
    // A stored frame, exactly.
    setFrame(f) {
      f = Math.max(0, Math.min(Math.round(f), this.frames.length - 1));
      this.setFrameAt(f);
    }
    // Any point between stored frames (u = 3.4 is 40 % of the way from frame 3 to 4): positions and
    // force colours on a Catmull-Rom curve through the stored frames. Integer u gives the stored frame.
    setFrameAt(u) {
      const last = this.frames.length - 1;
      u = Math.max(0, Math.min(u, last));
      if (u === this.frame) return;
      this.frame = u;
      if (this.forces && !this.mixes) this.mixes = this.forces.map(F => F.map(forceMix));
      const f1 = Math.floor(u), t = u - f1, c = this.pivotC, n = this.n;
      const at = k => Math.max(0, Math.min(k, last));
      const P = [at(f1 - 1), f1, at(f1 + 1), at(f1 + 2)].map(k => this.frames[k]);
      const mixAt = k => this.mixes ? this.mixes[Math.min(at(k), this.mixes.length - 1)] : null;
      const X = [mixAt(f1 - 1), mixAt(f1), mixAt(f1 + 1), mixAt(f1 + 2)];
      const pos = new Array(n), mix = this.mixes ? new Array(n) : null;
      for (let i = 0; i < n; i++) {
        if (t === 0) pos[i] = [P[1][i][0] - c.x, P[1][i][1] - c.y, P[1][i][2] - c.z];
        else pos[i] = [0, 1, 2].map(k => cr(P[0][i][k], P[1][i][k], P[2][i][k], P[3][i][k], t) - [c.x, c.y, c.z][k]);
        if (mix) mix[i] = t === 0 ? X[1][i] : Math.max(0, Math.min(1, cr(X[0][i], X[1][i], X[2][i], X[3][i], t)));
      }
      for (let i = 0; i < n; i++) {
        const s = this.size[i];
        tmpM.makeScale(s, s, s).setPosition(pos[i][0], pos[i][1], pos[i][2]);
        this.atoms.setMatrixAt(i, tmpM);
        if (mix && this.colorMode !== "element") tmpC.copy(FORCE_BASE).lerp(FORCE_RED, mix[i]); else tmpC.copy(this.base[i]);
        this.atoms.setColorAt(i, tmpC);
      }
      this.atoms.instanceMatrix.needsUpdate = true;
      this.atoms.instanceColor.needsUpdate = true;
      if (this.sticks) {
        for (let b = 0; b < this.bonds.length; b++) {
          const [i, j] = this.bonds[b];
          tmpA.set(pos[i][0], pos[i][1], pos[i][2]); tmpB.set(pos[j][0], pos[j][1], pos[j][2]);
          tmpMid.addVectors(tmpA, tmpB).multiplyScalar(0.5);
          for (const [k, from, a] of [[2 * b, tmpA, i], [2 * b + 1, tmpB, j]]) {
            tmpDir.subVectors(tmpMid, from); const len = tmpDir.length();
            tmpQ.setFromUnitVectors(UP, tmpDir.normalize());
            let bw = 1;
            if (this.bondOn) {   // v4: a forming or breaking bond grows or thins between the two frames (smoothstep)
              const on = this.bondOn[b], a0 = on[f1], a1 = on[Math.min(f1 + 1, last)], x = a0 + (a1 - a0) * t;
              bw = x * x * (3 - 2 * x);
            }
            tmpS.set(0.11 * bw, bw > 0 ? len : 0, 0.11 * bw);
            tmpP.copy(from).addScaledVector(tmpDir, len / 2);
            tmpM.compose(tmpP, tmpQ, tmpS);
            this.sticks.setMatrixAt(k, tmpM);
            if (mix && this.colorMode !== "element") tmpC.copy(FORCE_BASE).lerp(FORCE_RED, mix[a]); else tmpC.copy(this.base[a]);
            this.sticks.setColorAt(k, tmpC);
          }
        }
        this.sticks.instanceMatrix.needsUpdate = true;
        this.sticks.instanceColor.needsUpdate = true;
      }
      if (this.contact) try {
        // the pair of the nearest stored frame, drawn between the two atoms' surfaces at their current positions
        const pair = this.contactPairs[Math.min(Math.round(u), this.contactPairs.length - 1)], i = pair[0], j = pair[1];
        tmpA.set(pos[i][0], pos[i][1], pos[i][2]); tmpB.set(pos[j][0], pos[j][1], pos[j][2]);
        tmpDir.subVectors(tmpB, tmpA); const full = tmpDir.length(); tmpDir.normalize();
        const from = Math.min(this.size[i], full / 2), to = Math.max(full - this.size[j], full / 2), span = to - from;
        const dash = span / (2 * CONTACT_DASHES - 1);
        tmpQ.setFromUnitVectors(UP, tmpDir); tmpS.set(0.035, dash, 0.035);
        for (let k = 0; k < CONTACT_DASHES; k++) {
          tmpP.copy(tmpA).addScaledVector(tmpDir, from + dash * (2 * k + 0.5));
          tmpM.compose(tmpP, tmpQ, tmpS); this.contact.setMatrixAt(k, tmpM);
        }
        this.contact.instanceMatrix.needsUpdate = true;
      } catch (e) { this.contact.visible = false; this.contact = null; }
      this.dirty = true;
    }
    // One animation step: zoom damping, the glide after a drag, and the slow turn. True while anything moves.
    step() {
      const now = performance.now(), dt = this.lastStep ? Math.min(0.25, (now - this.lastStep) / 1000) : 0;   // capped: no jump after a pause
      this.lastStep = now;
      let moving = this.controls ? this.controls.update() : false;
      if (!this.dragging) {
        if (Math.abs(this.vel.x) + Math.abs(this.vel.y) > 2e-4) { this.turn(this.vel.x, this.vel.y); this.vel.multiplyScalar(0.88); moving = true; }
        else this.vel.set(0, 0);
        if (this.autoRotate && !REDUCED.matches) {
          // "hover": the turn eases in while the view is pointed at or focused, and out after (0.5 s).
          const want = this.turnMode === "always" || this.hovered ? 1 : 0;
          if (this.gain !== want) {
            this.gain += (want - this.gain) * (1 - Math.exp(-dt / 0.5));
            if (Math.abs(want - this.gain) < 0.004) this.gain = want;
          }
          // After a drag the turn waits a second, then eases back in over about one more second.
          const since = this.released ? (now - this.released) / 1000 : 1e9;
          const ease = Math.min(1, Math.max(0, (since - 1.0) / 1.2)) * this.gain;
          if (ease > 0) { const d = ease * dt * 2 * Math.PI / this.period; this.turn(d, 0); this.spin = (this.spin || 0) + d; this.swayLights(0.95 * Math.sin(this.spin)); }
          if (this.gain > 0 || want > 0) moving = true;
        }
      }
      if (this.tilted) { this.updateGround(); this.tilted = false; }
      return moving;
    }
  }

  /* ---------- scheduler: one animation loop for everything on the page ---------- */
  const loops = new Set();
  function startLoop(fn) {
    loops.add(fn);
    if (loops.size === 1) requestAnimationFrame(function run(t) { loops.forEach(f => f(t)); requestAnimationFrame(run); });
  }
  const seen = new IntersectionObserver(entries => entries.forEach(e => {
    e.target.__avVisible = e.isIntersecting;
    if (e.isIntersecting && e.target.__avOnShow) e.target.__avOnShow();
  }), { rootMargin: "200px" });
  function el(tag, cls, text) { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; }

  /* ---------- structure views: one shared renderer, pictures kept in 2D canvases ---------- */
  const still = { r: null, canvas: null, lastActive: 0, views: [], active: 0 };
  function stillRenderer() {
    if (!still.r) { still.canvas = document.createElement("canvas"); still.r = makeRenderer(still.canvas); }
    return still.r;
  }
  function stillLoop(t) {
    let budget = 12;  // ms of drawing per frame
    let moving = false;   // a turning view keeps the shared renderer (no new context per frame)
    const t0 = performance.now();
    for (const s of still.views) {
      if (!s.host.__avVisible) continue;
      if (!s.view) {
        if (performance.now() - t0 > budget) break;
        s.view = new View(s.sys, s.opt); s.view.attach(s.canvas);
        s.resize();
      }
      s.view.hovered = !!s.on;
      const m = s.view.step(); moving = moving || m;
      if ((s.view.dirty || m) && s.w) {
        if (performance.now() - t0 > budget && s.drawn) continue;
        s.draw();
      }
    }
    // Release the shared context as soon as every visible view has its picture and nobody is
    // pointing at a view: create, draw, copy and release in one frame, so card iframes on one page
    // never hold contexts at the same time. After an interaction, keep it 400 ms for the next drag.
    if (still.active > 0) still.lastActive = t;
    if (still.r && still.release && still.active === 0 && !moving &&
        still.views.every(s => !s.host.__avVisible || (s.view && s.drawn && !s.view.dirty))) {
      if (!still.lastActive || t - still.lastActive > 400) { dropRenderer(still.r); still.r = null; }
    }
  }

  // v4: highlights, dashed lines and labels drawn over a structure view's picture (2D canvas, CSS pixels x DPR).
  // marks = { atoms: [i], lines: [[i, j]], labels: [{ text, at: [i] or [i, j] (midpoint), dx, dy, kind: "atom" | "measure" }] }
  const MARK = { hi: "rgba(118,185,0,0.30)", hiEdge: "#76B900", line: "#2E6F9E", bg: "rgba(255,255,255,0.94)", ink: "#1A1A1A" };
  function drawMarks(s) {
    const ctx = s.canvas.getContext("2d"), m = s.marks, k = s.canvas.width / s.w;
    ctx.save(); ctx.scale(k, k);
    const P = {}; const at = i => (P[i] = P[i] || s.project(i));
    // highlights first, then the dashed lines over them, then the labels
    (m.atoms || []).forEach(i => {
      const a = at(i), r = a[3] * 1.35 + 2;
      ctx.beginPath(); ctx.arc(a[0], a[1], r, 0, 2 * Math.PI); ctx.fillStyle = MARK.hi; ctx.fill();
      ctx.lineWidth = 1.5; ctx.strokeStyle = MARK.hiEdge; ctx.stroke();
    });
    (m.lines || []).forEach(([i, j]) => {
      const a = at(i), b = at(j);
      ctx.setLineDash([5, 3.5]); ctx.lineWidth = 2; ctx.strokeStyle = MARK.line;
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    });
    ctx.setLineDash([]);
    ctx.font = '600 14px "NVIDIA Sans", "Helvetica Neue", Arial, sans-serif'; ctx.textBaseline = "middle";
    (m.labels || []).forEach(L => {
      const pts = L.at.map(at), x = pts.reduce((v, p) => v + p[0], 0) / pts.length + (L.dx || 0), y = pts.reduce((v, p) => v + p[1], 0) / pts.length + (L.dy || 0);
      const w = ctx.measureText(L.text).width + 12, h = 22;
      ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x - w / 2, y - h / 2, w, h, 5) : ctx.rect(x - w / 2, y - h / 2, w, h);
      ctx.fillStyle = MARK.bg; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = L.kind === "measure" ? MARK.line : MARK.hiEdge; ctx.stroke();
      ctx.fillStyle = MARK.ink; ctx.textAlign = "center"; ctx.fillText(L.text, x, y + 0.5);
    });
    ctx.restore();
  }

  function mountStructure(node, structure, options) {
    const opt = Object.assign({ height: 172, idle_release: true, shadows: true, rotate_period_s: 20 }, options || {});
    // Default turn: card views (shorter than 260 px, as in the 12-card explorer) stay still until pointed
    // at or focused; a single large view keeps turning. auto_rotate true, false or "hover" overrides.
    if (opt.auto_rotate === undefined) opt.auto_rotate = opt.height < 260 ? "hover" : true;
    node.classList.add("av-structure", `av-${themeName(opt)}`);
    const host = el("div", "av-canvas"); host.style.height = `${opt.height}px`;
    // The canvas takes its size from the card (CSS); its pixel size follows the card times DPR.
    const canvas = el("canvas"); canvas.style.width = "100%"; canvas.style.height = "100%"; canvas.tabIndex = 0; canvas.setAttribute("aria-label", `${structure.name || "Structure"}, drag to rotate`);
    host.appendChild(canvas); node.appendChild(host);
    const ctx = canvas.getContext("2d");
    still.release = still.release === undefined ? !!opt.idle_release : still.release && !!opt.idle_release;
    const s = {
      host, canvas, opt, view: null, w: 0, h: 0, drawn: false,
      sys: Object.assign({}, structure, { frames: [structure.positions] }),
      resize() {
        const w = host.clientWidth, h = host.clientHeight; if (!w || !h) return;
        const cw = Math.round(w * DPR), ch = Math.round(h * DPR);
        s.w = w; s.h = h;
        // A new pixel size clears the 2D canvas, so the view is drawn again.
        if (cw !== canvas.width || ch !== canvas.height) { canvas.width = cw; canvas.height = ch; if (s.view) s.view.dirty = true; }
        if (s.view) s.view.setAspect(w / h);
      },
      draw() {
        const t = performance.now(), r = stillRenderer();
        r.setSize(s.w, s.h, false);
        r.render(s.view.scene, s.view.camera);
        ctx.clearRect(0, 0, canvas.width, canvas.height);   // v4: the picture has a clear background only when see-through
        ctx.drawImage(still.canvas, 0, 0, canvas.width, canvas.height);
        if (s.marks) drawMarks(s);
        s.view.dirty = false; s.drawn = true;
        stats.draws++; stats.draw_ms += performance.now() - t;
        if (stats.first_draw_ms === null) stats.first_draw_ms = performance.now() - t;
        if (stats.first_ms === null) stats.first_ms = performance.now() - T0;
      },
    };
    // v4: screen position of atom i in CSS pixels: [x, y, depth, radius]. The structure turns about its pivot.
    s.project = i => {
      const v = s.view, c = v.pivotC, p = v.frames[Math.max(0, Math.round(v.frame))][i];
      tmpV.set(p[0] - c.x, p[1] - c.y, p[2] - c.z).applyQuaternion(v.q).add(c);
      const dist = tmpV.distanceTo(v.camera.position);
      v.camera.updateMatrixWorld(); tmpV.project(v.camera);
      const rpx = v.size[i] / (dist * Math.tan(v.camera.fov * Math.PI / 360)) * s.h / 2;
      return [(tmpV.x + 1) / 2 * s.w, (1 - tmpV.y) / 2 * s.h, tmpV.z, rpx];
    };
    s.setMarks = m => { s.marks = m; if (s.view) s.view.dirty = true; };
    if (opt.pickable) {
      // A click is a press and release within 5 px and 600 ms; a drag turns the structure as before.
      let down = null;
      canvas.addEventListener("pointerdown", e => { down = [e.clientX, e.clientY, performance.now()]; });
      canvas.addEventListener("pointerup", e => {
        if (!down || !s.view) return;
        const moved = Math.hypot(e.clientX - down[0], e.clientY - down[1]), dt = performance.now() - down[2]; down = null;
        if (moved > 5 || dt > 600) return;
        const b = canvas.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
        let best = -1, bz = Infinity;
        for (let i = 0; i < s.view.n; i++) {
          const q = s.project(i);
          if (Math.hypot(q[0] - x, q[1] - y) <= Math.max(q[3], 4) && q[2] < bz) { bz = q[2]; best = i; }
        }
        if (best >= 0 && typeof opt.on_pick === "function") opt.on_pick(best, s);
      });
    }
    const on = () => { if (!s.on) { s.on = true; still.active++; } };
    const off = () => { if (s.on) { s.on = false; still.active--; } };
    canvas.addEventListener("pointerenter", on); canvas.addEventListener("pointerleave", off);
    canvas.addEventListener("focus", on); canvas.addEventListener("blur", off);
    new ResizeObserver(() => s.resize()).observe(host);
    // The picture stays in the 2D canvas, so scrolling back into sight needs no redraw.
    seen.observe(host);
    still.views.push(s); stats.views++;
    startLoop(stillLoop);
    return s;
  }

  /* ---------- player: one renderer, one canvas over the grid, one viewport per card ---------- */
  const CHECK = '<svg class="av-done" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><circle cx="12" cy="12" r="11" fill="#76B900"/><path d="M7 12.5l3.2 3.2L17 9" fill="none" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>';

  const RADIUS = 8;   // structure panel corners, as .av-canvas in the CSS
  function roundRect(x, y, w, h, r) {
    const f = v => +v.toFixed(1);
    return `M${f(x + r)},${f(y)}H${f(x + w - r)}A${r},${r} 0 0 1 ${f(x + w)},${f(y + r)}V${f(y + h - r)}A${r},${r} 0 0 1 ${f(x + w - r)},${f(y + h)}` +
      `H${f(x + r)}A${r},${r} 0 0 1 ${f(x)},${f(y + h - r)}V${f(y + r)}A${r},${r} 0 0 1 ${f(x + r)},${f(y)}Z`;
  }
  const players = [];   // every mounted player (cards, show), for page scripts and tests
  function mountPlayer(root, items, options) {
    const opt = Object.assign({ height: 200, frame_interval_ms: 120, converged_fmax: 0.05, step_labels: null,
      shadows: true, auto_rotate: false, rotate_period_s: 20 }, options || {});
    root.classList.add("av-player", `av-${themeName(opt)}`);
    const bar = el("div", "av-bar");
    const play = el("button", "av-btn av-btn-primary", "Play"); play.type = "button";
    const slider = el("input", "av-slider"); slider.type = "range"; slider.min = "0"; slider.step = "any";   // fractional while playing, so the bar glides
    slider.setAttribute("aria-label", "Step");   // v2: was inside the comment above, so it never ran
    const step = el("span", "av-step");
    // One click switches what the colours mean: force (grey to red) or chemical element.
    // v4: forces are optional; without them there is no readout and no switch, and atoms keep element colours.
    const hasForces = opt.forces !== undefined ? !!opt.forces : items.some(it => Array.isArray(it.fmax) || Array.isArray(it.atom_forces));
    let colorMode = hasForces ? "force" : "element";
    const colorBtn = el("button", "av-btn", "Color: force"); colorBtn.type = "button";
    colorBtn.setAttribute("aria-label", "Switch atom colours between force and element");
    colorBtn.addEventListener("click", () => {
      colorMode = colorMode === "force" ? "element" : "force";
      colorBtn.textContent = "Color: " + colorMode;
      cards.forEach(c => { if (c.view) c.view.setColorMode(colorMode); });
    });
    bar.append(play, slider, step); if (hasForces) bar.append(colorBtn); root.appendChild(bar);
    if (!items.some(it => it.atom_count !== undefined && it.atom_count !== null)) root.classList.add("av-no-count");
    const word = opt.step_word === undefined || opt.step_word === null ? "Step" : String(opt.step_word);
    const wrap = el("div", "av-stage");
    const grid = el("div", "av-grid"); grid.style.setProperty("--av-cols", String(Math.min(items.length, 5)));
    const overlay = el("canvas", "av-overlay");
    wrap.append(grid, overlay); root.appendChild(wrap);
    const nFrames = Math.max(...items.map(it => it.frames.length));
    slider.max = String(nFrames - 1);
    const labels = Array.isArray(opt.step_labels) && opt.step_labels.length ? opt.step_labels
      : (Array.isArray(items[0].step_labels) && items[0].step_labels.length ? items[0].step_labels : null);   // per-item labels from the sample shape
    const label = f => labels ? labels[Math.min(f, labels.length - 1)] : f + 1;
    const total = labels ? labels[labels.length - 1] : nFrames;
    let renderer = null, lastClip = "";
    // frame: the nearest stored frame (readouts); pos: what the views show, fractional while moving.
    // motion: a timed glide of pos, either playback to the last frame or a short settle onto a frame.
    let frame = 0, pos = 0, playing = false, motion = null;
    const cards = items.map(it => {
      const card = el("div", "av-card");
      const head = el("div", "av-head");
      const title = el("strong", "", it.name);
      head.append(title);
      if (it.atom_count !== undefined && it.atom_count !== null) head.append(el("span", "av-muted", `${it.atom_count} atoms`));
      const host = el("div", "av-canvas"); host.style.height = `${opt.height}px`; host.tabIndex = 0;
      host.setAttribute("aria-label", `${it.name}, drag to rotate`);
      const read = el("div", "av-readout");
      card.append(head, host); if (hasForces) card.append(read); grid.appendChild(card);
      // The frame where the system stops: given by the caller, else the first frame at or below the threshold.
      let stop = Number.isInteger(it.stop_frame) ? it.stop_frame : (Array.isArray(it.fmax) ? it.fmax.findIndex(v => v <= opt.converged_fmax) : -1);
      if (!Number.isInteger(it.stop_frame) && Number.isInteger(it.converged_step) && Array.isArray(it.step_labels)) {
        const k = it.step_labels.indexOf(it.converged_step); if (k >= 0) stop = k;   // the real step where it converged
      }
      if (stop < 0) stop = null;
      // Readout built once; the number glides between frames instead of jumping (see tickReadouts).
      read.innerHTML = '<span class="av-muted">max |F|</span> <b class="av-num"></b> <span class="av-muted">eV/Å</span>';
      const c = { it, host, card, head, read, num: read.querySelector(".av-num"), stop, view: null, target: null, shown: null, text: "" };
      host.__avOnShow = () => { if (c.view) c.view.dirty = true; };
      seen.observe(host);
      stats.views++;
      return c;
    });
    // Readouts for stored frame f: step label, force target, the converged mark.
    const mark = f => {
      frame = f; step.textContent = `${word ? word + " " : ""}${label(f)} / ${total}`;
      cards.forEach(c => {
        if (Array.isArray(c.it.fmax) && c.it.fmax.length) {
          const fi = Math.min(f, c.it.fmax.length - 1), fm = c.it.fmax[fi];
          c.target = fm; if (c.shown === null || !playing) c.shown = fm;
        }
        const done = c.stop !== null && f >= c.stop;
        if (done !== c.done) {
          c.done = done; c.card.classList.toggle("is-done", done);
          const mark = c.head.querySelector(".av-done");
          if (done && !mark) c.head.querySelector("strong").insertAdjacentHTML("afterbegin", CHECK);
          if (!done && mark) mark.remove();
        }
      });
    };
    // Exactly stored frame f, no glide (slider, start, end).
    const show = f => {
      pos = f; mark(f); if (!playing) slider.value = String(f);
      cards.forEach(c => { if (c.view) c.view.setFrame(f); });
    };
    // Playback speed: one stored frame per frame_interval_ms, with an eased start and stop (velocity
    // ramps up over the first RAMP ms and down over the last), so there is no jerk at either end.
    const RAMP = 350;
    const ease = (tau, D) => {
      if (D <= 0 || tau >= D) return 1;
      const ra = Math.min(RAMP, D / 3), v = 1 / (D - ra);
      if (tau < ra) return v * tau * tau / (2 * ra);
      if (tau < D - ra) return v * (tau - ra / 2);
      return 1 - v * (D - tau) * (D - tau) / (2 * ra);
    };
    const settle = tau => { const x = Math.min(1, tau / 220); return x * x * (3 - 2 * x); };   // smoothstep, 220 ms
    slider.addEventListener("input", () => {
      playing = false; motion = null; play.textContent = "Play";
      const f = Math.max(0, Math.min(nFrames - 1, Math.round(Number(slider.value))));
      show(f);
    });
    play.addEventListener("click", () => {
      if (playing) {   // pause: glide onto the nearest stored frame, so what shows matches the readouts
        playing = false; play.textContent = "Play";
        const to = Math.round(pos); slider.value = String(to);
        motion = pos === to ? null : { kind: "settle", from: pos, to, t0: null, dur: 220 };
        return;
      }
      playing = true; play.textContent = "Pause";
      if (pos >= nFrames - 1) show(0);
      motion = { kind: "play", from: pos, to: nFrames - 1, t0: null, dur: (nFrames - 1 - pos) * opt.frame_interval_ms };
    });
    // Ease toward the target in log space (forces span decades), about one frame interval to settle.
    const fmt = v => v.toFixed(2);
    let lastT = 0;
    const tickReadouts = t => {
      const dt = lastT ? t - lastT : 0; lastT = t;
      const k = 1 - Math.exp(-dt / (opt.frame_interval_ms * 0.45));
      for (const c of cards) {
        if (c.target === null) continue;
        if (c.shown !== c.target) {
          const a = Math.log(Math.max(c.shown, 1e-6)), b = Math.log(Math.max(c.target, 1e-6));
          c.shown = Math.abs(b - a) < 1e-3 ? c.target : Math.exp(a + (b - a) * k);
        }
        const txt = fmt(c.shown);
        if (txt !== c.text) { c.text = txt; c.num.textContent = txt; }
      }
    };
    show(0); tickReadouts(0);
    const resize = () => {
      const w = wrap.clientWidth, h = wrap.clientHeight; if (!w || !h || !renderer) return;
      renderer.setSize(w, h, false); overlay.style.width = `${w}px`; overlay.style.height = `${h}px`;
      cards.forEach(c => { if (c.view) c.view.dirty = true; });
    };
    new ResizeObserver(resize).observe(wrap);
    startLoop(t => {
      if (!wrap.__avVisible && !cards.some(c => c.host.__avVisible)) return;
      if (!renderer) { renderer = makeRenderer(overlay); renderer.setScissorTest(true); resize(); }
      const t0 = performance.now();
      for (const c of cards) {
        if (!c.view && c.host.__avVisible && performance.now() - t0 < 12) {
          c.view = new View(Object.assign({}, c.it, { periodic: !!c.it.cell }), opt, true); c.view.setColorMode(colorMode);
          c.view.attach(c.host); c.view.setFrameAt(pos);
        }
      }
      // Playback and settle: one position per display frame, on the clock, not one stored frame per tick.
      if (motion) {
        if (motion.t0 === null) motion.t0 = t;
        const tau = t - motion.t0, e = motion.kind === "play" ? ease(tau, motion.dur) : settle(tau);
        if (e >= 1) {
          const end = motion; motion = null;
          if (end.kind === "play") { playing = false; play.textContent = "Play"; }
          show(end.to);
        } else {
          pos = end_pos(motion, e);
          cards.forEach(c => { if (c.view) c.view.setFrameAt(pos); });
          const near = Math.round(pos); if (near !== frame) mark(near);
          if (playing) slider.value = String(pos);   // the bar glides with the atoms
        }
      }
      tickReadouts(t);
      let any = false;
      for (const c of cards) if (c.view && (c.view.step() || c.view.dirty)) any = true;
      if (!any) return;
      const box = wrap.getBoundingClientRect(), H = wrap.clientHeight;
      renderer.setScissorTest(false); renderer.setClearColor(0x000000, 0); renderer.clear();
      renderer.setScissorTest(true);
      const td = performance.now();
      let clip = "";
      for (const c of cards) {
        if (!c.view) continue;
        const r = c.host.getBoundingClientRect();
        const x = r.left - box.left, y = H - (r.bottom - box.top), w = r.width, h = r.height;
        if (!w || !h) continue;
        clip += roundRect(r.left - box.left, r.top - box.top, w, h, RADIUS);
        c.view.setAspect(w / h);
        renderer.setViewport(x, y, w, h); renderer.setScissor(x, y, w, h);
        renderer.render(c.view.scene, c.view.camera);
        c.view.dirty = false;
      }
      // Round the overlay's corners to match the panels; the overlay takes no pointer events.
      if (clip !== lastClip) { lastClip = clip; overlay.style.clipPath = `path("${clip}")`; }
      stats.draws++; stats.draw_ms += performance.now() - td;
      if (stats.first_draw_ms === null) stats.first_draw_ms = performance.now() - td;
      if (stats.first_ms === null) stats.first_ms = performance.now() - T0;
    });
    wrap.__avOnShow = () => cards.forEach(c => { if (c.view) c.view.dirty = true; });
    seen.observe(wrap);
    const api = { cards, show };
    players.push(api);
    return api;
  }
  const end_pos = (m, e) => m.from + (m.to - m.from) * e;

  window.AlchemiViewer = { mountStructure, mountPlayer, theme: themeName, stats, players, version: "0.5.0" };
})();
