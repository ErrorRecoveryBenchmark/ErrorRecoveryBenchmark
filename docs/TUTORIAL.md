# RecoverBench — User Tutorial

## Summary (English)

This is the end-user tutorial for the RecoverBench data-collection and pipeline workflow. The shell commands work as written. Reviewers who only need the **evaluation protocol** should read [`../EVALUATION.md`](../EVALUATION.md); reviewers who only need the **dataset card** should read [`../DATASHEET.md`](../DATASHEET.md).

The sections below cover, in order: (1) environment setup including SpaceMouse on Linux; (2) recovery demonstration collection via SpaceMouse teleoperation; (3) MimicGen augmentation of recovery demonstrations; (4) the output data layout; (5) transfer to a compute server; and (6) an FAQ. Error scene generation (the v5 pipeline) is described in the [README](../README.md#v5-error-scene-pipeline). Cross-references to file paths and command lines apply identically to all readers.

---

## 1. Environment Setup

Use the same environment as the [README](../README.md#environment-setup) (`error_recovery`); `setup_env.sh` is only for exported portable collection packages, not this repository.

```bash
# 1. Install system dependencies (Linux)
sudo apt-get install -y libhidapi-dev libglfw3-dev

# 2. Create the conda environment (one-time setup, as in the README)
conda create -n error_recovery python=3.10 -y
conda activate error_recovery
pip install -e ".[dev,collection]"
git submodule update --init --recursive
pip install -e shared/mimicgen_workspace/robosuite
pip install -e shared/mimicgen_workspace/mimicgen
pip install -e shared/mimicgen_workspace/robosuite-task-zoo

# 3. Verify
python -c "import mujoco; import robosuite; print('OK')"
```

### SpaceMouse Configuration (Linux)

```bash
sudo tee /etc/udev/rules.d/99-spacemouse.rules << 'EOF'
SUBSYSTEM=="usb", ATTRS{idVendor}=="256f", MODE="0666"
EOF
sudo udevadm control --reload-rules && sudo udevadm trigger
```

---

## 2. Collecting Recovery Demonstrations (Stage 2)

### Quick Start

```bash
conda activate error_recovery

# Collect a single subtype (8 demos)
python error_benchmark/scripts/collection/2_collect_recovery_demos.py \
    --task stack --subtype grasp_misalignment_D0 --num_demos 8 --device spacemouse

# Batch collection
bash collect_all.sh --task stack        # Single task
bash collect_all.sh --d0_only           # D0 difficulty only
bash collect_all.sh --resume            # Resume from checkpoint
```

### SpaceMouse Controls

| Action | Effect |
|--------|--------|
| Push laterally | XY plane movement |
| Push/pull longitudinally | Z-axis up/down |
| Twist around axis | Rotation |
| **Hold left button** | **Close gripper** |
| **Right button** | **Discard current demo, switch to next scene** |

### Collection Workflow

1. Script automatically loads an error scene (optional: plays injection animation)
2. Use SpaceMouse to control robot arm to recover from error and complete the task
3. After `success_hold_frames` (10 by default in `recovery_collection.yaml`) consecutive frames satisfying `check_success()`, automatic validation (release + lift 10cm). This is a collection-time quality check, not the evaluation success rule (see [EVALUATION.md](../EVALUATION.md)).
4. Automatic MimicGen compatibility check (action replay + scene augmentation)
5. Demos passing validation count toward the quota, saved and next scene loaded

### Recovery Strategy Reference

| Error Type | What You Need to Do |
|-----------|---------------------|
| Misaligned/wrong-pose grasp | Release -> Re-align -> Grasp -> Deliver to target |
| Dropped during transport | Move to drop location -> Pick up -> Deliver to target |
| Collision | Back away -> Navigate around -> Re-approach |
| Grasped wrong object | Release -> Find correct object -> Grasp -> Deliver to target |
| Position error | Correct position -> Continue to complete |

---

## 3. MimicGen Augmentation (Stage 3)

```bash
# Augment a single task (target 100 per subtype)
python error_benchmark/scripts/augmentation/3_mimicgen_recovery_augment.py \
    --task stack --target_per_subtype 100

# Augment a specific subtype
python error_benchmark/scripts/augmentation/3_mimicgen_recovery_augment.py \
    --task stack --subtype grasp_misalignment_D0 --target_per_subtype 100

# With video recording (for debugging)
python error_benchmark/scripts/augmentation/3_mimicgen_recovery_augment.py \
    --task stack --target_per_subtype 10 --render
```

The released augmented corpus (8,957 trajectories) comes from two generators, and every augmented trajectory keeps the task, subtype and degree of its source demonstration:
- **Scene augmentation** — MimicGen-style subtask warping: non-anchored task objects are re-placed on top of the fixed post-error robot state, and the source end-effector poses are warped to the new object poses.
- **Source replay** — the recorded human actions are re-executed from the recorded error state and kept when the task succeeds.

Demonstrations are segmented at the gripper-close event into `pre_grasp` and `post_grasp` subtasks; RBG-aware segmentation is an optional mode of `RecoverySegmenter`. The script also contains cross-degree (3B) and cross-subtype (3C) modes, which were not used for the released corpus.

Successful recovery trajectories generated automatically from training error scenes (used for the recovery-policy training data) are produced with `error_benchmark/scripts/augmentation/3c_generate_from_error_scene.py`.

---

## 4. Data Output

### Directory Structure

```
error_benchmark/outputs/recovery/
├── demos/{task}/{subtype}/*.npz       # Human demonstrations
├── demos/{task}/manifest.json          # Metadata
└── augmented/{task}/{subtype}/aug_*.npz # Augmented data
```

### NPZ Fields

| Field | Shape | Description |
|-------|-------|-------------|
| `actions` | (N, 7) | Action sequence |
| `states` | (N+1, state_dim) | MuJoCo sim states |
| `eef_positions` | (N+1, 3) | End-effector positions |
| `target_poses` | (N, 4, 4) | OSC controller target poses (optional; absent in augmented NPZs) |
| `gripper_states` | (N+1,) | Gripper open/close degree |
| `obj_{name}` | (N+1, 3) | Object positions |
| `obj_{name}_quat` | (N+1, 4) | Object quaternions (w,x,y,z) |

### View Collection Progress

```bash
python -c "
import json, os
for task in sorted(os.listdir('error_benchmark/outputs/recovery/demos')):
    manifest = f'error_benchmark/outputs/recovery/demos/{task}/manifest.json'
    if os.path.exists(manifest):
        m = json.load(open(manifest))
        success = sum(1 for d in m['demos'] if d.get('success'))
        counted = sum(1 for d in m['demos'] if d.get('counts_toward_target'))
        print(f'{task}: {len(m[\"demos\"])} total, {success} success, {counted} counted')
"
```

---

## 5. Transfer to a Compute Server After Collection

```bash
scp -r error_benchmark/outputs/recovery/demos/ user@server:/path/to/error_recovery/error_benchmark/outputs/recovery/demos/
```

---

## 6. FAQ

| Problem | Solution |
|---------|----------|
| SpaceMouse not responding | Check USB connection `lsusb \| grep 256f`, check udev rules, unplug and replug |
| Render black screen | Confirm `MUJOCO_GL=glfw`, check display driver |
| EnvironmentMismatchError | `pip install mujoco==2.3.2` |
| Controls too sensitive/sluggish | Modify `pos_sensitivity` / `rot_sensitivity` in `recovery_collection.yaml` |
| Demo succeeds but does not count toward quota | Check `quota_reason` in `manifest.json`; use `--no_validation` to skip validation |

---
