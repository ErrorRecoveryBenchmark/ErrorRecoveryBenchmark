# Datasheet for RecoverBench

A datasheet for datasets ([Gebru et al., 2021](https://arxiv.org/abs/1803.09010)) for the RecoverBench dataset and benchmark (release v1.2.0).

> RecoverBench measures recovery from injected post-error simulator states (Recovery Success Rate, RSR), reported together with clean-start task success (Normal SR). See [`EVALUATION.md`](EVALUATION.md).

---

## 1. Motivation

**For what purpose was the dataset created?**
RecoverBench was created to evaluate robot manipulation policies systematically under post-error execution states. Widely used manipulation benchmarks (e.g., Meta-World, RLBench, ManiSkill2, CALVIN, LIBERO) evaluate policies from clean initial states in error-free execution environments, whereas execution errors (dropped objects, collisions, misaligned grasps) are inevitable in deployment. Recent recovery work (SC-VLA, CycleVLA, VLA-SCT, FailSafe, FLARE, RoboFAC) employs ad-hoc error definitions, evaluation protocols and success criteria: some use only 2–3 error types and others lack a principled taxonomy, which makes systematic comparison impossible. RecoverBench provides a 12-skill / 24-subtype error taxonomy, reproducible error scenes, a from-error-state evaluation protocol paired with clean-start evaluation, and a recovery-trajectory corpus.

**Who created the dataset and on behalf of which entity?**
Created by Zijia Tang, Ganlong Zhao, Xingping Chen, Junye Chen, Zihao Mo, Zedi Wang, Guanbin Li. See [`CITATION.cff`](CITATION.cff) for the affiliations. Project: https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark.

**Who funded the creation of the dataset?**
The acknowledgement credits the National Natural Science Foundation of China (62322608), Shenzhen Loop Area Institute (FPF10120260001), and computational resources from National Supercomputer Center in Guangzhou. The authors declare no competing interests.

---

## 2. Composition

**What do the instances represent?**
Two instance types:

- **Error scenes**: a reproducible post-error simulator state. Each scene is one NPZ (`sim_state` before injection, `post_sim_state` after injection and settling) plus one JSON sidecar (labels, injection parameters and seed, NumPy RNG state, environment fingerprint, source-trajectory reference).
- **Recovery trajectories**: `(states, actions)` recordings that are derived from training error scenes and complete the task (no evaluation scene seeded any recovery trajectory). The corpus has 10,598 recovery trajectories in total: 1,641 collected recovery trajectories (human SpaceMouse teleoperation by the authors, and trajectories generated with the MimicGen data generator from training error scenes) and 8,957 trajectories augmented from the human demonstrations (2,532 by MimicGen-style subtask warping onto re-sampled object placements, 6,425 by replaying the recorded human actions from the recorded error state; see the paper's appendix on MimicGen augmentation). All augmented trajectories keep the task, subtype and degree of their source demonstration.

**How many instances are there in total, and how is the dataset structured?**

The release consists of four archives (see the [dataset card on Hugging Face](https://huggingface.co/datasets/ErrorRecovery/ErrorRecoveryBenchmark) and `SHA256SUMS`):

| Archive | Contents | Purpose |
|---|---|---|
| `eval_data.tar` | 1,360 error scenes (136 task × subtype cells × 10; 2,720 files) | **Evaluation set** (frozen) |
| `training_scenes.tar` | 5,038 error scenes | **Training scene pool**, disjoint from the evaluation set by scene ID and by state hash (below); all recovery trajectories are derived from scenes of this pool (no evaluation scene seeded any recovery trajectory) |
| `training_data.tar` | `recovery_demos_human/` (human teleoperated recovery demonstrations) and `recovery_demos_augmented/` (the 8,957 augmented trajectories) | Recovery trajectories |
| `recovery_mimicgen_generated.tar` | `mimicgen_generated/` (recovery trajectories generated with the MimicGen data generator from training error scenes) | Recovery trajectories |

The human demonstrations and the MimicGen-generated trajectories together are the 1,641 collected recovery trajectories. Exact per-archive record counts and checksums are listed in [`metadata/release_inventory.json`](metadata/release_inventory.json).

Clean source demonstrations come from the MimicGen datasets and are not redistributed here; `python scripts/download_data.py data --seeds` fetches them from MimicGen's public Hugging Face repository.

Per-task scene counts — evaluation set: coffee 200 · pick_place 240 · stack 240 ·
stack_three 240 · threading 200 · three_piece_assembly 240; training pool:
coffee 200 · pick_place 2,080 · stack 2,079 · stack_three 240 · threading 199 ·
three_piece_assembly 240.

Error subtypes: 12 Error Skills × 2 degrees (D0 milder, D1 more disruptive) = 24 subtypes, organized into 5 Recovery Behavior Groups: Re-grasp (A), Retrieve (B), Retract (C), Redirect (D), Realign (E). The degree is the commanded injection degree; its parameter ranges are skill-specific (paper Appendix Table 5, "Quantitative D0/D1 definitions"), and every scene additionally passes the skill's `validate()` occurrence check (paper Appendix Table 4). See [`README.md`](README.md#error-taxonomy) or paper Table 1 for the taxonomy table.

**Modalities per instance:**
- Error scenes: flattened MuJoCo simulator states only (simulation time, `qpos` and `qvel` of robot, gripper and all objects). Evaluation and training scenes contain no images; observations are rendered from `post_sim_state` by the environment. Post-injection object poses (position + quaternion in `(w, x, y, z)` order) are also stored in the JSON sidecar.
- Recovery trajectories: controller actions `(T, 7)` (six OSC pose components + one gripper command), flattened simulator states, end-effector positions and gripper states. Human recordings may additionally contain end-effector orientations, `target_poses` and RGB `camera_images` (256×256 where present). `target_poses` is optional and absent from the augmented NPZs. See [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md).
- No language annotations and no depth images are stored.

**Does the dataset contain all possible instances or is it a sample?**
The task × subtype grid is complete: 24 subtypes × 6 tasks = 144 cells, of which 136 are feasible (`wrong_object` and `drop_at_wrong_place` need a second graspable object, which `coffee` and `threading` lack). The evaluation set covers all 136 feasible cells with exactly 10 scenes each. Within a cell, the scenes are a sample: the evaluation set takes the first ten by scene ID from a larger pool of validated scenes obtained by random sampling of injection opportunities.

**What data does each instance consist of?**
Error scenes: NPZ with `sim_state` (pre-injection) and `post_sim_state` (settled post-injection state); JSON with `scene_id`, `labels`, `error_spec` (injection parameters, `seed`, `target_object`), `rng_state` (NumPy random-state snapshot taken at injection), `env_fingerprint` (environment name and arguments, robosuite and MuJoCo versions, control frequency, timestep, SHA-1 hash of the MuJoCo XML model), `dataset` (source dataset reference) and the injection frame. Recovery trajectories: NPZ with `states`, `actions`, `eef_positions`, `gripper_states` and the optional fields listed in [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md).

**Are there labels?**
Yes. Error scenes are labeled with error skill name, degree, subtype, task phase, target object and source clean trajectory. For `pick_place` and `stack_three`, `labels.target_object` and `labels.phase_group` are empty strings; use `error_spec.target_object`. The RBG is not stored in the data; it follows from the error skill via the taxonomy (paper Table 1; mapping `SUBTYPE_TO_RBG` in `error_benchmark/framework/recovery_types.py`). Recovery trajectories are labeled by task, error subtype and degree through their archive path and the CSV indexes; no per-timestep labels are stored.

**Are there recommended data splits?**
Yes. The split is physical: `eval_data.tar` is the frozen 1,360-scene evaluation set; `training_scenes.tar` (scene pool), `training_data.tar` and `recovery_mimicgen_generated.tar` are the training side. Training and evaluation scenes are different scenes: no scene ID occurs in both sets, and no training scene has the same stored post-error state as an evaluation scene. The state check uses a state hash, SHA-256 of (task, subtype, float64 `post_sim_state` bytes without rounding); this state hash is unrelated to the SHA-1 `env_fingerprint` stored in each scene. Both sets are generated from the same pool of clean MimicGen source demonstrations, so an evaluation scene and a training scene can share a source trajectory (paper Appendix, Train/Evaluation Split).

**Are there errors, sources of noise, or redundancies?**
- Failed augmentations are filtered out before inclusion. Successful augmentations from the same human demo source can be near-duplicates.
- Human teleoperation demonstrations contain operator variability. Recorded success and replay flags describe the collection pipeline.
- `env_fingerprint.frame_skip` stores `horizon // control_freq` (= 50 in every scene); it is not a physics-substep count (with `control_freq` 20 Hz and `timestep` 0.002 s a control step is 25 substeps).
- In the scene-augmented (warped) trajectories, the training scene named in the file name can differ from the scene on which the source human demonstration was recorded (same task, subtype and degree; always a training-pool scene).

**Does the dataset rely on external resources?**
Yes. The data was generated with:
- MuJoCo 2.3.2
- `robosuite` 1.4.1 at commit `c848ca84`, with a local patch (`patches/robosuite-c848ca84-recoverbench.patch`)
- `robosuite-task-zoo` at commit `74eab7f8`, with a local patch to the `setup.py` dependency list only (`patches/robosuite-task-zoo-74eab7f-recoverbench.patch`)
- `mimicgen` at commit `72bd767c` (v1.0.1), without local patches

These are included as git submodules in `shared/mimicgen_workspace/` so the dataset can be regenerated and replayed without dependency drift. See `ROBOSUITE_VERSION_LOCK.txt` for version pinning. Pi 0.5 training and serving use openpi at upstream commit `b29f81b6` with local patches (see `patches/README.md` in the code repository).

**Does the dataset contain sensitive, personal, or confidential information?**
No personal data about subjects. All data is simulated (MuJoCo); there are no human subjects and no images of people. The recovery demonstrations were teleoperated by the authors and no operator identity is recorded. The scene JSONs keep the source-file path recorded at generation time (`dataset.dataset_path`), an internal cluster path whose directory names include cluster account names and an author's home-directory name; it is provenance only and is not needed to load or restore a scene.

---

## 3. Collection Process

**How was the data acquired?**
Four pipelines:

1. **Error scene generation (Error Skill + Context Replay):** clean MimicGen demonstrations are scanned offline with every Error Skill's `can_inject()`; a quota scheduler samples injection opportunities per (task, subtype) cell. For each scheduled injection, the simulator is reset to the selected frame's `sim_state`, the Error Skill's `inject()` is applied with the commanded degree, the simulator is stepped for the skill's own settle steps and then 20 further neutral-action steps, `validate()` is evaluated, and the settled state that passes is stored as `post_sim_state` with the RNG state and environment fingerprint. Fully automated.

2. **Human recovery demonstration collection:** the authors teleoperate with a SpaceMouse from training-pool error scenes to task completion, with a Sawyer arm for `pick_place` and a Panda arm for the other five tasks. Collection and replay-validation code are provided.

3. **MimicGen-generated recovery trajectories:** recovery trajectories generated automatically with the MimicGen data generator from training error scenes (`recovery_mimicgen_generated.tar`).

4. **Augmentation of human demonstrations:** human demonstrations are segmented at the gripper-close event into `pre_grasp` and `post_grasp` subtasks (plus a 15-frame buffer); RBG-aware segmentation is an optional mode of `RecoverySegmenter` and was not used for the released corpus. Two generators produce the 8,957 augmented trajectories: scene augmentation (re-sampled placement of the non-anchored task objects, source end-effector poses warped to the new object poses and executed with MimicGen's `WaypointTrajectory`, success checked at generation time) and source replay (recorded human actions re-executed from the recorded error state and kept when the task succeeds).

The recovery trajectories used to train the (Recovery) policy variants of the paper are successful recovery trajectories generated from training error scenes; they can be regenerated with `error_benchmark/scripts/augmentation/3c_generate_from_error_scene.py`.

**Who collected the data?**
The RecoverBench authors. The human teleoperators are members of the author team.

**Over what time frame was the data collected?**
2026-Q1 through 2026-Q2. The data files of release v1.2.0 are identical (same checksums) to the corresponding files of v1.1.1 and v1.1.2.

**Were any ethical review processes conducted?**
The dataset is **simulation-only** (MuJoCo 2.3.2 with Sawyer and Panda arms in robosuite 1.4.1). It contains no human-subjects data, no real-world imagery, no health, demographic, or behavioral data about identifiable individuals, and no third-party content other than simulator states adapted from the CC BY 4.0 MimicGen datasets (attributed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). The teleoperators are authors of the project and consented to release of the recorded trajectories; no operator identity is recorded in any released instance. Under common research-ethics frameworks (e.g., U.S. Common Rule §46.102) this work does not constitute human-subjects research, and IRB / ethics-board review was therefore not required. The scene JSONs retain the generation-time source-file path described in Section 2.

---

## 4. Preprocessing / Cleaning / Labeling

**Was any preprocessing/cleaning/labeling done?**
The released augmentation corpus uses two-subtask segmentation at gripper close (`pre_grasp` / `post_grasp`, plus a 15-frame buffer); RBG-aware segmentation is an optional mode. Augmentations were checked for success at generation time. Archive readability, action/state dimensions and finite values are checked.

**Was the raw data saved?**
Earlier archive revisions remain available in the Hugging Face revision history. Numerical payloads are retained byte-for-byte. Image sources, state alignment and validation are documented in record metadata ([`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md)).

---

## 5. Uses

**What tasks has the dataset been used for?**
Within the project: evaluating BC-RNN and Pi 0.5, each as a Nominal FT and a Recovery variant (and an OpenVLA-7B cross-model check on `stack` and `coffee`), on Recovery Success Rate from the 1,360 evaluation scenes and on Normal SR from clean initial states. The Recovery variants add successful recovery trajectories generated from training error scenes on top of nominal training.

**What are the recommended uses?**
- Recovery evaluation under the RecoverBench protocol, reporting Recovery Success Rate (RSR) together with Normal SR (clean-start success); see [`EVALUATION.md`](EVALUATION.md)
- Recovery skill learning and imitation from the recovery corpus
- RBG-level analysis (RBG derived from the error skill)
- Fine-tuning pretrained policies on the recovery corpus

**What uses are inappropriate / discouraged?**
- Treating `post_sim_state` as a clean initial state in benchmarks that do not disclose this provenance.
- Reporting from-error numbers without paired clean-start numbers.
- Estimating how often errors occur in real or natural policy rollouts: the error distribution follows the taxonomy, the commanded D0/D1 ranges and the quota scheduler.
- Certifying the safety of physical robots, or claims about real-world performance without sim-to-real validation: the data is simulation-based.

**Are there tasks for which the dataset should not be used?**
The dataset targets recovery-specific training and complements clean-state training data.

---

## 6. Distribution

**Will the dataset be distributed to third parties?**
Yes. Public open release alongside the NeurIPS 2026 Evaluations and Datasets camera-ready release.

**How will it be distributed?**
Hugging Face Hub ([ErrorRecovery/ErrorRecoveryBenchmark](https://huggingface.co/datasets/ErrorRecovery/ErrorRecoveryBenchmark)); release v1.2.0 is the revision tag `v1.2.0` (e.g. `https://huggingface.co/datasets/ErrorRecovery/ErrorRecoveryBenchmark/resolve/v1.2.0/eval_data.tar`). The code release lives in this repository.

**Under what license?**
The RecoverBench code, error scenes and recovery trajectories are released under the MIT License. Exceptions (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)): the vendored MimicGen code, `error_benchmark/framework/utils/pose_transforms.py` and two configuration files adapted from MimicGen templates remain under the NVIDIA Source Code License; the clean source demonstrations come from the MimicGen datasets (CC BY 4.0) and are credited; robosuite and robosuite-task-zoo keep their MIT licenses. Because the task environments are defined by the MimicGen package, running the benchmark uses MimicGen code, whose license limits use to non-commercial research and evaluation.

**Are there any restrictions or terms of use?**
RecoverBench-original code and data use MIT; upstream and adapted components retain the terms in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Researchers are requested to follow the evaluation protocol so that reported numbers remain comparable across papers.

---

## 7. Maintenance

**Who is supporting / hosting / maintaining the dataset?**
The author team listed in [`CITATION.cff`](CITATION.cff) maintains the dataset. Report issues and errata through the GitHub issue tracker (https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark/issues) or the Hugging Face Community tab (https://huggingface.co/datasets/ErrorRecovery/ErrorRecoveryBenchmark/discussions). Corresponding contact: Guanbin Li, liguanbin@mail.sysu.edu.cn; first-author contact: Zijia Tang, zt81@duke.edu.

**How will errata or corrections be communicated?**
Via versioned releases (Hugging Face revision tags and history, with `SHA256SUMS`), the GitHub issue tracker and the Hugging Face Community tab. Archive checksums identify exact versions. Corrections are tracked in [`docs/RELEASE.md`](docs/RELEASE.md) and [`metadata/release_inventory.json`](metadata/release_inventory.json).

**Will the dataset be updated?**
Yes, in versioned releases. The paper names sim-to-real transfer, broader platforms, and expanded recovery taxonomies and training settings as future work.

v1.2.0: documentation aligned with the paper; the release consists of the four archives above, whose files are unchanged from v1.1.2 (identical checksums).

**How can others contribute to the dataset?**
By reporting results with the leaderboard table template in [`EVALUATION.md`](EVALUATION.md), reporting issues through the GitHub issue tracker or the Hugging Face Community tab, or proposing new Error Skills / RBGs through the issue tracker.
