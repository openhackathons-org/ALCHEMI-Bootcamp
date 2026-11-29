# Validated results: Small-batch distilled
Run on NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 28 and 29 Nov 2026, nvalchemi-toolkit 77d3c9e, default data.

## 🧪 Try it: fine-tune on the training frames
Default data: train_path, test_path: 360 DFT frames of liquid, quenched and amorphous SiC, 216 atoms each (Si108C108, periodic): 300 at five densities for training, 60 at a sixth density (2.7 g/cm³) held out; SiC-TGAP set, Hamedani and Sand 2025 (PBE, CC BY 4.0)

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| Energy error, published model, all 60 held-out frames | 62.7 | meV/atom | line under the `helpers.visualize_errors` table |
| Energy error, fine-tuned model, all 60 held-out frames | 19.0 | meV/atom | line under the `helpers.visualize_errors` table |
| Force error, published model, all 60 held-out frames | 0.463 | eV/Å | line under the `helpers.visualize_errors` table |
| Force error, fine-tuned model, all 60 held-out frames | 0.354 | eV/Å | line under the `helpers.visualize_errors` table |
| First logged training loss (step 2) | 0.0302 | | line under the `helpers.visualize_loss(ft_loss_history)` figure |
| Logged training loss at step 62 | 0.0154 | | line under the `helpers.visualize_loss(ft_loss_history)` figure |
| Last logged training loss (step 120) | 0.0102 | | line under the `helpers.visualize_loss(ft_loss_history)` figure |

A correct run shows: both errors fall on all held-out frames, and the table shows them falling on each kind of frame (melting run, equilibrated liquid, quench and amorphous).
Expect differences: the errors after fine-tuning and the losses change a little with the GPU and the agent's choices; the published model's errors do not change.

## 🧪 Try it: sample and label frames
Default data: starts, test_starts: 16 liquid SiC cells each, 216 atoms, equilibrated DFT frames from the five training densities; SiC-TGAP set (CC BY 4.0)

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| Frames in the store | 640 | structures | line above the `helpers.visualize_store(labeled_path)` table |
| Atoms in the store | 138240 | atoms | line above the `helpers.visualize_store(labeled_path)` table |
| Saved fields | atom_categories, atomic_masses, atomic_numbers, cell, energy, forces, pbc, positions, teacher_energy, teacher_forces, velocities | | line above the `helpers.visualize_store(labeled_path)` table |

A correct run shows: 16 copies with a frame every 10 steps, and `teacher_energy` and `teacher_forces` among the saved fields.
Expect differences: the frame count follows from the copies, the steps and how often the hook saves; the fields other than the four named above depend on the agent's store.

## 🧪 Try it: distill the student

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| First logged training loss (step 5) | 2.20 to 2.21 | | line under the `helpers.visualize_loss(loss_history)` figure |
| Logged training loss at step 200 | 0.104 to 0.107 | | line under the `helpers.visualize_loss(loss_history)` figure |
| Last logged training loss (step 1500) | 0.0505 to 0.052 | | line under the `helpers.visualize_loss(loss_history)` figure |

A correct run shows: the loss falls from about 2.2 to about 0.05; it falls steeply to about 0.1 by step 200, then declines slowly to the end.
Expect differences: the loss values change from one training run to the next and with the agent's settings.

## 🧪 Try it: run the MD with the student

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| Copies still liquid, 2.3 g/cm³ | 3 of 3 | | line under the `helpers.visualize_stability` table |
| Copies still liquid, 2.5 g/cm³ | 3 of 3 | | line under the `helpers.visualize_stability` table |
| Copies still liquid, 2.9 g/cm³ | 4 of 4 | | line under the `helpers.visualize_stability` table |
| Copies still liquid, 3.05 g/cm³ | 3 of 3 | | line under the `helpers.visualize_stability` table |
| Copies still liquid, 3.2 g/cm³ | 3 of 3 | | line under the `helpers.visualize_stability` table |
| Divergence | "StabilityMonitor found no divergence" | | line under the `helpers.visualize_stability` table |

A correct run shows: every copy stays liquid and no structure diverges.
Expect differences: mean temperatures and displacements change from run to run. Each mean temperature is averaged over the run after its first 100 fs. In eight runs of this lesson (16 copies, 800 steps of 1 fs, a newly trained student each time) all 16 copies stayed liquid and none diverged; a copy that is not liquid, or a divergence, is a reason to look closer at the student and its run.

## 🧪 Try it: compare the student's structure with the teacher's

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| Jensen-Shannon divergence, all pairs | 1.5e-05 to 2.8e-05 | | line under the `helpers.visualize_structure` table |
| Highest peak, teacher and student, all pairs | 1.85 and 1.85 | Å | line under the `helpers.visualize_structure` table |
| Highest peak, teacher and student, Si-Si | 2.45 and 2.45 | Å | line under the `helpers.visualize_structure` table |
| Highest peak, teacher and student, Si-C | 1.85 and 1.85 | Å | line under the `helpers.visualize_structure` table |
| Highest peak, teacher and student, C-C | 1.45 and 1.45 | Å | line under the `helpers.visualize_structure` table |

A correct run shows: the two curves lie almost on each other; the divergence over all pairs is at most 4.3e-05 and every highest peak is within one 0.1 Å bin of the teacher's.
Expect differences: the divergence changes from run to run. In eight runs of this lesson it was 2.7e-05, 2.5e-05, 2.8e-05, 1.5e-05, 2.5e-05, 2.7e-05, 1.8e-05 and 2.7e-05, and every highest peak sat at the teacher's position except Si-Si in three runs, one 0.1 Å bin away; a larger divergence or a peak further away is a reason to look closer.

## The student against the teacher

| Quantity | Value | Unit | From |
| --- | --- | --- | --- |
| Force error against DFT, published model | 0.463 | eV/Å | line under the `helpers.visualize_errors` table |
| Force error against DFT, fine-tuned model (teacher) | 0.354 | eV/Å | line under the `helpers.visualize_errors` table |
| Force error against DFT, student | 0.434 | eV/Å | line under the `helpers.visualize_errors` table |
| Energy error against DFT, student | 48.1 to 55.6 | meV/atom | line under the `helpers.visualize_errors` table |
| Energy difference from the teacher on the student's own frames, root mean square | 46 to 61 | meV/atom | line under the `helpers.visualize_student_vs_teacher` table |
| MD steps per second, teacher | 3.62 to 3.65 | steps/s | line under the `helpers.visualize_speed` figure |
| MD steps per second, student | 94.6 to 97.2 | steps/s | line under the `helpers.visualize_speed` figure |
| Ratio, student to teacher | 26 | | line under the `helpers.visualize_speed` figure |
| Weights, teacher | 9,063,204 | | line under the `helpers.visualize_speed` figure |
| Weights, student | 34,464 | | line under the `helpers.visualize_speed` figure |

A correct run shows: the student's force error sits between the published model's and the teacher's; the student runs many times more steps per second.
Expect differences: the student's force error can come close to the published model's (0.434 against 0.463 eV/Å here, 0.432 to 0.434 in eight runs); its energy offset changes from one training run to the next (55, 51, 46, 58, 46, 58, 59 and 61 meV/atom from the teacher in eight runs); the speed ratio changes with the GPU.
