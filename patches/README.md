# Dependency patches

Local patches applied to the pinned simulator submodules in
`shared/mimicgen_workspace/` (see [its README](../shared/mimicgen_workspace/README.md)).

| Patch | Applies to | Changes |
|-------|------------|---------|
| `robosuite-c848ca84-recoverbench.patch` | robosuite 1.4.1 @ `c848ca84` | Adds `get_bounding_box_half_size()` to box, MuJoCo-XML and composite-body objects (with optional `total_size` / corner-relative placement for composite bodies), and lets `MUJOCO_EGL_DEVICE_ID` be either a visible device id or the local index after `CUDA_VISIBLE_DEVICES` remapping (`utils/binding_utils.py`). |
| `robosuite-task-zoo-74eab7f-recoverbench.patch` | robosuite-task-zoo @ `74eab7f8` | `setup.py` dependency list only: empties `install_requires` (which pinned `mujoco-py`) so the package installs into the existing environment. |

MimicGen @ `72bd767c` (v1.0.1) is used without a local patch. openpi is used at
upstream commit `b29f81b6` with local patches and is not vendored here; the local additions
include the `pi05_benchmark_<task>_merged_{finetune,inference}` TrainConfigs (LoRA ranks 16 / 32,
action horizon 10), which are not part of this release.

Apply from the repository root after `git submodule update --init --recursive`:

```bash
git -C shared/mimicgen_workspace/robosuite apply --check ../../../patches/robosuite-c848ca84-recoverbench.patch
git -C shared/mimicgen_workspace/robosuite apply ../../../patches/robosuite-c848ca84-recoverbench.patch
git -C shared/mimicgen_workspace/robosuite-task-zoo apply --check ../../../patches/robosuite-task-zoo-74eab7f-recoverbench.patch
git -C shared/mimicgen_workspace/robosuite-task-zoo apply ../../../patches/robosuite-task-zoo-74eab7f-recoverbench.patch
```
