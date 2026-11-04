# Released data formats

The release inventory and CSV indexes (under `metadata/` in the code repository; at the repository root of the Hugging Face dataset) describe the actual archive
members. A row identifies an NPZ file within a named archive; Croissant loads these
indexes. Load the corresponding numerical arrays with `numpy.load(...,
allow_pickle=False)`. Croissant indexes the archives; load tensors with NumPy.
Code paths such as `error_benchmark/...` and `scripts/...` refer to the code repository
(https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark).

Release v1.2.0 has four archives: `eval_data.tar`, `training_scenes.tar`,
`training_data.tar` and `recovery_mimicgen_generated.tar`, indexed by
`eval_scenes.csv`, `training_scenes.csv`, `recovery_demos.csv` and
`mimicgen_generated.csv`.

## Scenes

Evaluation: `error_scenes/<task>/scenes/<scene_id>.npz` and `.json`.
Training: `training_scenes/<task>/scenes/<scene_id>.npz` and `.json`.
The NPZ holds only `sim_state` (pre-injection state) and `post_sim_state` (settled
post-injection state used as the episode start), each a flattened MuJoCo state
(simulation time, `qpos`, `qvel`). Scenes contain no images.

The JSON includes `scene_id`, `labels`, `error_spec`, `rng_state`, `env_fingerprint`,
`dataset`, `replay` and `post_injection`:

| Field | Meaning |
|---|---|
| `labels` | `error_name`, `degree`, `subtype_id`, `task_phase`, `target_object`, `phase_group`, `validation_metrics`. For `pick_place` and `stack_three`, `labels.target_object` and `labels.phase_group` are empty strings; use `error_spec.target_object`. |
| `error_spec` | Injection parameters (`params`), `seed`, `target_object`, `source_trajectory`, `source_frame` |
| `rng_state` | NumPy random-state snapshot taken at injection |
| `env_fingerprint` | Environment name and arguments, robosuite and MuJoCo versions, `control_freq`, `timestep`, `xml_hash` (SHA-1 of the MuJoCo XML model). `frame_skip` stores `horizon // control_freq` (= 50), not a physics-substep count (25 substeps per control step at 20 Hz and 0.002 s). |
| `dataset` | Source clean demonstration (`trajectory_id`, `demo_key`) and `dataset_path`, the absolute source-file path recorded at generation time on the internal cluster (provenance only; not needed to load or restore a scene) |
| `post_injection` | Object poses (position, quaternion `(w,x,y,z)`), end-effector position and gripper closure after settling |

No RBG field is stored; the Recovery Behavior Group follows from `error_name` via
the taxonomy (`SUBTYPE_TO_RBG` in `error_benchmark/framework/recovery_types.py`).
The degree (`D0`/`D1`) is the commanded injection degree; its per-skill parameter
ranges are listed in the paper's appendix (Table 5). The train/evaluation
disjointness check uses a state hash, SHA-256 of (task, subtype, float64
`post_sim_state` bytes); it is unrelated to `env_fingerprint`.
Fetch upstream seed demonstrations with `python scripts/download_data.py data --seeds`; the evaluators need them to build the task environments.

## Demonstrations

Human: `recovery_demos_human/<task>/<subtype>/<demo_id>.npz`.
Augmented: `recovery_demos_augmented/<task>/<subtype>/<demo_id>.npz`.
MimicGen-generated: `mimicgen_generated/<task>/<subtype>/<demo_id>.npz`.

| Field | Meaning |
|---|---|
| `actions` | T controller actions, normally shape `(T, 7)`; six OSC pose components plus gripper command, not six joint angles |
| `states` | Flattened MuJoCo states, normally T+1 entries |
| `eef_positions` | End-effector xyz positions |
| `eef_orientations` | Optional end-effector quaternions in `(w,x,y,z)` |
| `gripper_states` | Recorded gripper state, one scalar per saved state, shape `(T+1,)` |
| `target_poses` | Optional pose matrices used for augmentation; absent from augmented NPZs |
| `camera_images` | Optional RGB uint8 images, 256×256 where present; use `camera_state_indices` for alignment |
| `camera_state_indices` | Optional explicit mapping from each image to a saved state |
| `camera_state_times` | Simulator timestamps for the mapped states |
| `camera_source`, `camera_metadata` | Optional rendering provenance and settings |
| `success`, `validation_passed`, `replay_passed` | Optional recorded collection flags |
| `demo_id`, `task_name`, `error_name`, `degree`, `scene_id`, `num_steps` | Optional scalar metadata in human recordings |
| `obj_<name>`, `obj_<name>_quat` | Optional per-state object positions and quaternions in human recordings |

Augmented NPZ files contain `actions`, `states`, `eef_positions` and `gripper_states`; task and subtype come from the archive member path. No per-timestep subtask labels are stored (there is no `recovery_subtypes` field). The released augmentation corpus was segmented at the gripper-close event into `pre_grasp` and `post_grasp` subtasks; RBG-aware segmentation is an optional mode of `RecoverySegmenter`.

Augmented file names start with `aug_` (scene augmentation by subtask warping) or
`replay_` (recorded actions replayed from the recorded error state) and embed the
source human demonstration and a training scene ID. For `aug_` files, the embedded
training scene can differ from the scene on which the source human demonstration
was recorded; it always has the same task, subtype and degree and belongs to the
training pool.

Empty CSV cells mean metadata was not present, not `False` or
zero. `read_error` records an unreadable archived file and blocks a clean release.

Task completion is established by simulator replay with the documented success rule.

## Camera fields

Since v1.1.1, the camera arrays for `threading/collision_eef_object_D1/...0027`
and `threading/grasp_wrong_pose_D0/...0013` are stored directly in the same NPZ as
their actions and states. They contain 381 and 499 RGB uint8 frames respectively,
with shape `(N, 256, 256, 3)`. Use their explicit indices and times for alignment.
For these records, `camera_source` is `state_rerender`: images were rendered from
saved states in MuJoCo 2.3.2 / robosuite 1.4.1 using agentview. These frames use
the recorded rendering configuration (agentview). `camera_metadata` is a scalar JSON string readable without pickle;
it contains source hashes, camera settings and validation. Numerical trajectory
payloads and published evaluation results are unchanged. Record history is in
`repair_manifest.json` (at the repository root of the Hugging Face dataset; under `metadata/` in the code repository).
