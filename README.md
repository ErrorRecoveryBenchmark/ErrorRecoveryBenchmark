# RecoverBench: A Systematic Benchmark for Error Recovery in Robotic Manipulation

Paper: NeurIPS 2026, Evaluations and Datasets Track · Dataset: [Hugging Face](https://huggingface.co/datasets/ErrorRecovery/ErrorRecoveryBenchmark) · Evaluation protocol: [EVALUATION.md](EVALUATION.md)

RecoverBench is a benchmark for evaluating **error recovery** in robotic manipulation. It provides 1,360 validated post-error scenes over 6 MuJoCo manipulation tasks (robosuite 1.4.1, MuJoCo 2.3.2; Sawyer for pick_place, Panda for the other five tasks), a separately generated training scene pool, and a pipeline for collecting and augmenting recovery demonstrations: a human operator teleoperates the arm with a SpaceMouse from injected error states (e.g., dropped objects, misaligned grasps, collisions) and completes the original task.

## Overview

The benchmark is used by evaluating a policy on the released post-error scenes ([Evaluate a Policy](#evaluate-a-policy)). The pipeline that builds the scenes and the recovery corpus has three stages:

1. **Error scene generation** (v5 pipeline) — inject errors into clean trajectories to produce error scenes
2. **Recovery demo collection** — human teleoperates from error scenes, producing recovery demonstrations
3. **MimicGen augmentation** — augment human demos via MimicGen-style subtask warping to new scene configurations and by replaying the recorded actions from the recorded error state (each augmented trajectory keeps its source task, subtype and degree)

### Error Taxonomy

12 Error Skills x 2 Degrees (D0/D1) = 24 subtypes, grouped into 5 Recovery Behavior Groups (RBGs). The degree of a scene is the degree commanded at injection, with per-skill D0/D1 ranges (paper appendix, Table 5; `error_benchmark/configs/benchmark_v5.yaml` and `error_benchmark/framework/error_skills/e01`-`e12`). The RBG of a scene follows from its `error_name` through this taxonomy; the data files have no separate RBG field.

| RBG | Recovery Primitive | Error Skills |
|-----|-------------------|-------------|
| A (Re-grasp) | retract, re_orient, re_grasp, re_lift, re_transport, re_place | grasp_misalignment, grasp_wrong_pose |
| B (Retrieve) | navigate_to_object, re_grasp, re_lift, re_transport, re_place | drop_in_transit, drop_at_wrong_place |
| C (Retract) | retract, navigate_to_object | collision_holding/empty/eef_object/self |
| D (Redirect) | release, navigate_to_object, re_grasp, re_lift, re_transport, re_place | wrong_object |
| E (Realign) | correct_position, resume_task | trajectory_regression, stuck_no_progress, position_error |

### Tasks

6 manipulation tasks in total: pick_place, stack, coffee, threading, stack_three, three_piece_assembly.
The evaluation set covers the full feasible task-subtype grid of 136 cells (coffee and threading cannot have `wrong_object` or `drop_at_wrong_place`) with 10 scenes per cell.

## Quick Start

### Prerequisites

- Python 3.10+
- MuJoCo 2.3.2
- Conda
- SpaceMouse (for recovery demo collection only)

### Environment Setup

```bash
# Repository installation (Python 3.10 recommended)
conda create -n error_recovery python=3.10 -y
conda activate error_recovery
pip install -e ".[dev]"

# Install MuJoCo
pip install mujoco==2.3.2

# Install robosuite and mimicgen from vendored submodules
git submodule update --init --recursive
pip install -e shared/mimicgen_workspace/robosuite
pip install -e shared/mimicgen_workspace/mimicgen
pip install -e shared/mimicgen_workspace/robosuite-task-zoo
# Optional: MimicGen data generation / augmentation (paper version)
pip install -e ".[augmentation]"
```

On Windows/macOS, configure the pinned simulator's local display support after installation:

```bash
python scripts/configure_local_sim.py
```

This adds a local `macros_private.py` and, on Windows, copies the installed
MuJoCo 2.3.2 DLL to the location expected by the pinned robosuite. Existing private
settings are preserved. Use `MUJOCO_GL=glfw` for local display runs.

`3c_generate_from_error_scene.py` is the Linux/EGL batch
generator; it requires prepared MimicGen sources and training scenes. The
clean-start evaluator additionally requires `openpi-client` and `tyro` in the
policy-evaluation environment. These full policy runs require trained checkpoints.
Dependency patches are provided under `patches/`; review and run
`git apply --check` in the corresponding pinned submodule before applying them.

### Set Environment Variables

```bash
export MUJOCO_GL=egl                  # For headless GPU rendering (use "glfw" for windowed display)
export PYTHONPATH="$(pwd):$(pwd)/shared/mimicgen_workspace/robosuite:$(pwd)/shared/mimicgen_workspace/mimicgen:${PYTHONPATH:-}"
```

### Download Data

The v1.2.0 release contains four data archives (approximately 9.2 GB): `eval_data.tar` (1,360 evaluation scenes), `training_scenes.tar` (5,038 training scenes), `training_data.tar` and `recovery_mimicgen_generated.tar`. The recovery corpus has 1,641 collected recovery trajectories and 8,957 augmented trajectories, 10,598 recovery trajectories in total. Evaluation scenes contain no camera images; demonstration images, where present, are 256x256 and stored directly in the NPZ files. Training and evaluation scenes are different scenes: they share no scene ID and no identical stored `post_sim_state` (checked with a SHA-256 state hash). The recovery-policy training data of the paper (successful recovery trajectories generated from training error scenes) is not a separate archive; it can be regenerated with `error_benchmark/scripts/augmentation/3c_generate_from_error_scene.py`. See [data formats](docs/DATA_FORMAT.md) for image alignment and provenance, and [the release guide](docs/RELEASE.md) for reproducibility.

```bash
python scripts/download_data.py data
# Upstream MimicGen seed demos: needed for evaluation (environment construction) and scene generation
python scripts/download_data.py data --archives eval_data.tar --seeds
```

See [examples/](examples/) for small samples and a CPU-only format check:

```bash
python scripts/inspect_examples.py
```

`setup_env.sh` is only for exported portable collection packages, not this repository.
The download script does not need the Hugging Face CLI. It fetches the files from the
Hugging Face revision tag `v1.2.0`
(`https://huggingface.co/datasets/ErrorRecovery/ErrorRecoveryBenchmark/resolve/v1.2.0/<file>`)
and verifies them against `SHA256SUMS`. Pass `--archives eval_data.tar`
to fetch only the evaluation set. `--seeds` fetches the upstream MimicGen seed
demonstrations (the source demonstrations for pick_place, the core D0 datasets for the
other five tasks) into `data/seed_demos/`. They are required for evaluation, because the
evaluators build each task environment from the `env_args` stored in these files, and for
scene generation; select other seed HDF5 paths in `error_benchmark/configs/task_registry.yaml`
when regenerating scenes.

## Usage

### Evaluate a Policy

To evaluate an existing policy you need only the evaluation scenes and the seed
demonstrations (task environments are built from the `env_args` stored in the seed HDF5 files):

```bash
python scripts/download_data.py data --archives eval_data.tar --seeds   # evaluation scenes (~26 MB) + seed demos
export BENCHMARK_DATA=$(pwd)/data
```

1. For each scene in `data/error_scenes/<task>/scenes/`, reset the environment to the stored
   `post_sim_state`, apply one neutral action (not counted), and run the policy for at most 500 steps.
2. Score success with the first-success rule and report the Recovery Success Rate per task and the
   unweighted six-task average, together with Normal SR from clean starts.
3. The reference evaluators below implement this loop (BC-RNN: `evaluate_error_scenes` in
   `eval_bc_rnn_error_scenes.py`; Pi 0.5: `eval_pi05_error_scenes_multi.py`) and can be adapted to another
   policy. The full protocol, and what makes a result comparable to Table 2, is in [EVALUATION.md](EVALUATION.md).

Scene generation, recovery-demo collection and augmentation (below) are only needed to build new
scenes or training data.


### V5 Error Scene Pipeline

```bash
# Step 0: Collect clean trajectories
python error_benchmark/scripts/pipeline/0_collect_clean_trajectories.py \
    --config error_benchmark/configs/benchmark_v5.yaml \
    --task pick_place --label_phases

# Step 0b: Scan injection opportunities
python error_benchmark/scripts/pipeline/0b_scan_opportunities.py \
    --config error_benchmark/configs/benchmark_v5.yaml \
    --task pick_place

# Step 0c: Schedule injections to fill quotas
python error_benchmark/scripts/pipeline/0c_schedule_injections.py \
    --config error_benchmark/configs/benchmark_v5.yaml \
    --task pick_place

# Step 1: Execute injections to produce error scenes
python error_benchmark/scripts/pipeline/1_v5_execute_injections.py \
    --config error_benchmark/configs/benchmark_v5.yaml \
    --task pick_place

# Or run all steps for all tasks:
python error_benchmark/scripts/pipeline/run_v5_all_tasks.py \
    --config error_benchmark/configs/benchmark_v5.yaml
```

### Recovery Demo Collection

```bash
# Collect recovery demos for a single subtype
python error_benchmark/scripts/collection/2_collect_recovery_demos.py \
    --task pick_place \
    --subtype grasp_misalignment_D0 \
    --num_demos 8 \
    --scenes_dir error_benchmark/outputs/v5_training/pick_place/scenes \
    --device spacemouse

# Or collect all tasks/subtypes with the master script:
bash collect_all.sh
```

### Recovery Augmentation & Training Data

```bash
# Stage 3: MimicGen augmentation
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 python \
    error_benchmark/scripts/augmentation/3_mimicgen_recovery_augment.py \
    --task stack --target_per_subtype 100

# Recovery-policy training data: successful recovery trajectories generated
# from training error scenes with the MimicGen data generator (Linux/EGL)
MUJOCO_GL=egl python error_benchmark/scripts/augmentation/3c_generate_from_error_scene.py \
    --task stack --scenes-dir data/training_scenes/stack/scenes --num-workers 48 --max-attempts 10

# Stage 4A: Generate MCM training data
python error_benchmark/scripts/conversion/4a_generate_mcm_training_data.py \
    --task stack --config error_benchmark/configs/recovery_collection.yaml

# Stage 4B: Generate diffusion training data
python error_benchmark/scripts/conversion/4b_generate_diffusion_training_data.py \
    --task stack --config error_benchmark/configs/recovery_collection.yaml

# Stage 4C: Convert to BC-RNN HDF5 format
MUJOCO_GL=egl python error_benchmark/scripts/conversion/4c_convert_recovery_to_bc_rnn_hdf5.py \
    --task stack
```

### Training & Evaluation

```bash
# BC-RNN baseline training with the paper's configs (error_benchmark/configs/bc_rnn/, 50 epochs)
bash error_benchmark/scripts/training/train_bc_rnn_baseline.sh stack 0 recovery /path/to/stack_recovery.hdf5

# BC-RNN evaluation on error scenes (+ 50 clean-start rollouts), first-success rule
python error_benchmark/scripts/training/eval_bc_rnn_error_scenes.py \
    --task stack --checkpoint <model_epoch_N.pth> --scenes_dir data/error_scenes/stack/scenes \
    --success-streak-frames 1
# BC-RNN Normal SR in Table 2 used 500 steps for all tasks (the default); --clean_max_steps sets the
# clean-start budget separately from the 500-step error-scene budget (--max_steps).

# Pi0.5 LoRA finetuning from the Pi 0.5 base checkpoint (Linux/Slurm cluster). Both launchers call
# openpi scripts/train.py with the TrainConfigs pi05_benchmark_<task>_merged_finetune; these configs
# are local additions to openpi b29f81b6 and are NOT part of this release (see "Vendored Dependencies").
export PI05_BASE_CKPT=/path/to/openpi-assets/checkpoints/pi05_base/params
# Pi 0.5 (Nominal FT): the number of training steps comes from the openpi TrainConfig (20,000 in the
# paper); PI05_TARGET_STEP is only the checkpoint step at which a task is treated as finished (skip/resume).
PI05_TARGET_STEP=19999 bash error_benchmark/scripts/training/launch_pi05_normal_finetune.sh all
# Pi 0.5 (Recovery): passes --num-train-steps=$PI05_NUM_TRAIN_STEPS (default 20000) to scripts/train.py
bash error_benchmark/scripts/training/launch_pi05_error_training_finetune.sh all
# Data preparation used by launch_pi05_normal_finetune.sh:
#   python error_benchmark/scripts/training/train_pi05_merged.py {convert-data,compute-norms,train} --tasks stack
#   python error_benchmark/scripts/training/train_pi05_merged.py {train-status,report}

# Pi0.5 evaluation on error scenes (RSR), first-success rule as in Table 2
python error_benchmark/scripts/training/eval_pi05_error_scenes_multi.py \
    --task stack --checkpoint <path_to_checkpoint> --scenes_dir data/error_scenes/stack/scenes \
    --success-streak-frames 1

# Pi0.5 clean-start evaluation (Normal SR: 50 episodes per task, MimicGen horizons)
bash error_benchmark/scripts/training/launch_pi05_mimicgen_sr.sh all
```

The evaluation protocol (Table 2 of the paper) is defined in [EVALUATION.md](EVALUATION.md).
The first-success rule (`--success-streak-frames 1`) is the default of all evaluators; `10` selects a stricter
10-consecutive-frame rule whose results are not comparable to Table 2.

## Architecture

### Core Framework (`error_benchmark/framework/`)

- `core.py` — Central dataclasses: ErrorSpec, ErrorScene, CleanTrajectory, etc.
- `env_wrapper.py` — Abstracts robosuite internals; all modules interact through this wrapper
- `error_taxonomy_v5.py` — ErrorSkillName enum, ErrorDegree enum, skill definitions
- `error_skills/` — One module per error skill (e01-e12)
- `recovery_types.py` — RecoveryDemo, RecoverySubtask, subtype-to-RBG mapping
- `recovery_segmenter.py` — Segments recovery demos into MimicGen-compatible subtask sequences (gripper-close split into `pre_grasp`/`post_grasp`, as used for the released corpus; RBG-aware mode optional)
- `recovery_mimicgen.py` — Bridges recovery demos to MimicGen augmentation

### Pipeline Modules

- `clean_trajectory_collector.py` — Collects clean trajectories from HDF5 demos
- `opportunity_scanner.py` — Offline: replays each frame x each skill to build opportunity map
- `quota_scheduler.py` — Selects (frame, skill, degree) tuples to fill quotas
- `context_replay.py` — InjectionEngine: replays to injection frame, calls inject() + validate()

### Vendored Dependencies

`shared/mimicgen_workspace/` contains pinned versions of:
- **robosuite** 1.4.1 (commit c848ca84, local patch) — MuJoCo-based robot learning framework
- **mimicgen** v1.0.1 (commit 72bd767c, no local patch) — Demonstration augmentation system
- **robosuite-task-zoo** (commit 74eab7f8, local patch to the `setup.py` dependency list only) — Custom task environments

MuJoCo is 2.3.2. Pi 0.5 training and serving use openpi at upstream commit b29f81b6 with local patches
(not vendored): the local additions include the `pi05_benchmark_<task>_merged_{finetune,inference}` TrainConfigs
(LoRA ranks 16 / 32, action horizon 10), which are not part of this release.
The patches are described in [patches/README.md](patches/README.md); see
[ROBOSUITE_VERSION_LOCK.txt](ROBOSUITE_VERSION_LOCK.txt) for version pinning details.

## Data Format

### Error Scenes (`*.npz` + `*.json`)

Each error scene contains:
- `sim_state`: pre-injection MuJoCo state
- `post_sim_state`: post-injection state after the skill's injection and 20 further neutral-action settle steps (the evaluation start state)
- Quaternions in (w,x,y,z) order
- JSON metadata: error skill, degree, injection frame, RNG snapshot, environment fingerprint (`env_fingerprint`, SHA-1 of the model XML plus simulator settings), and the source dataset path recorded at generation time (`dataset.dataset_path`, an internal cluster path whose directory names include cluster account names and an author's home-directory name; provenance only, not needed to load or restore a scene; no teleoperator identity is recorded)
- `labels.target_object` and `labels.phase_group` are empty for pick_place and stack_three; use `error_spec.target_object`
- `env_fingerprint.frame_skip` stores `horizon // control_freq` (50), not the number of physics substeps per control step (25)
- No camera images

### Recovery Demos (`*.npz`)

The human NPZ format contains the following fields. Augmented files contain actions, states, eef_positions and gripper_states. See [DATA_FORMAT.md](docs/DATA_FORMAT.md).
- `actions`: robot action sequence (T, action_dim)
- `states`: full MuJoCo state sequence (T+1, state_dim) for the human NPZ format
- `camera_images`: optional RGB uint8 observations, 256x256 where present; the frame count varies by recording
- `eef_positions`: end-effector positions (T+1, 3)
- `eef_orientations`: optional end-effector orientations (T+1, 4)
- `gripper_states`: gripper state, one scalar per saved state (T+1,)
- `target_poses`: optional MimicGen-compatible waypoints (absent in augmented NPZs)
- `task_name`, `error_name`, `degree`, `scene_id`, `demo_id`: metadata
- `success`, `replay_passed`, `validation_passed`: quality flags

There is no per-timestep subtask label field (no `recovery_subtypes`). The released
corpus is segmented at the gripper-close event into `pre_grasp` and `post_grasp`
subtasks; RBG-aware segmentation (`recovery_segmenter.py`) is an optional tool.

## Testing

```bash
# Unit tests (no GPU required)
pytest error_benchmark/tests/unit/test_v5_core.py -v

# All unit tests (requires robosuite installed)
pytest error_benchmark/tests/unit/ -v
```

## Citation

Zijia Tang, Ganlong Zhao, Xingping Chen, Junye Chen, Zihao Mo, Zedi Wang, Guanbin Li. RecoverBench: A Systematic Benchmark for Error Recovery in Robotic Manipulation. NeurIPS 2026, Evaluations and Datasets Track (accepted). See [CITATION.cff](CITATION.cff).

## Attribution and maintenance

Developed by Zijia Tang, Ganlong Zhao, Xingping Chen, Junye Chen, Zihao Mo, Zedi Wang, Guanbin Li.
Author affiliations are recorded in [CITATION.cff](CITATION.cff). Correspondence: Guanbin Li (liguanbin@mail.sysu.edu.cn); first-author contact: Zijia Tang (zt81@duke.edu). Code and dataset provenance is documented in
[DATASHEET.md](DATASHEET.md) and [the dataset card](docs/HF_DATASET_CARD.md).
Report reproducibility problems through the [GitHub issue tracker](https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark/issues)
or the [Hugging Face Community tab](https://huggingface.co/datasets/ErrorRecovery/ErrorRecoveryBenchmark/discussions) of the dataset; both are maintenance channels.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

Vendored dependencies and adapted components retain their upstream terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
