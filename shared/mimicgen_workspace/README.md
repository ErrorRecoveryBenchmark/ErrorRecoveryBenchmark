# Vendored Dependencies

This directory holds the simulator dependencies of RecoverBench as git submodules,
pinned to the commits used for the paper (MuJoCo 2.3.2, robosuite 1.4.1).

## Submodules

After cloning, initialize submodules:

```bash
git submodule update --init --recursive
```

| Submodule | Upstream | Pinned Commit | Local patch |
|-----------|----------|---------------|-------------|
| robosuite (1.4.1) | https://github.com/ARISE-Initiative/robosuite | c848ca848020d0c4ccdd10c5056bd06f2a195ba2 | yes |
| mimicgen (v1.0.1) | https://github.com/NVlabs/mimicgen | 72bd767c255545f462e7ccfb2731f2e5d4c1d9bb | none |
| robosuite-task-zoo | https://github.com/ARISE-Initiative/robosuite-task-zoo | 74eab7f88214c21ca1ae8617c2b2f8d19718a9ed | yes (`setup.py` dependency list only) |

## Local Patches

The patches are in [`patches/`](../../patches/README.md) at the repository root.
Check them first, then apply them inside the pinned submodules (run from the
repository root):

```bash
git -C shared/mimicgen_workspace/robosuite apply --check ../../../patches/robosuite-c848ca84-recoverbench.patch
git -C shared/mimicgen_workspace/robosuite apply ../../../patches/robosuite-c848ca84-recoverbench.patch
git -C shared/mimicgen_workspace/robosuite-task-zoo apply --check ../../../patches/robosuite-task-zoo-74eab7f-recoverbench.patch
git -C shared/mimicgen_workspace/robosuite-task-zoo apply ../../../patches/robosuite-task-zoo-74eab7f-recoverbench.patch
```

MimicGen is used unmodified at its pinned commit.

On Windows/macOS, `python scripts/configure_local_sim.py` creates a local
`robosuite/macros_private.py` (and, on Windows, copies the MuJoCo 2.3.2 DLL);
the patches do not add that file.

## Installation

Use the `error_recovery` environment from the top-level [README](../../README.md):

```bash
pip install -e shared/mimicgen_workspace/robosuite
pip install -e shared/mimicgen_workspace/mimicgen
pip install -e shared/mimicgen_workspace/robosuite-task-zoo
```
