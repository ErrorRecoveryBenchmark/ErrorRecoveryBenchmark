# Camera-ready release preparation

`metadata/release_inventory.json` is the archive inventory (on Hugging Face:
`release_inventory.json` at the repository root). Release v1.2.0 is published under
the Hugging Face revision tag `v1.2.0`; single files resolve at
`https://huggingface.co/datasets/ErrorRecovery/ErrorRecoveryBenchmark/resolve/v1.2.0/<file>`.

## Download and inspect

```bash
python scripts/download_data.py data
python scripts/download_data.py data --verify-only
python scripts/inspect_examples.py
```

The four release archives (`eval_data.tar`, `training_scenes.tar`, `training_data.tar`,
`recovery_mimicgen_generated.tar`) total approximately 9.2 GB compressed. `--archives eval_data.tar`
selects just the evaluation scenes. `--seeds` additionally downloads upstream
MimicGen seed demonstrations into `data/seed_demos/`; they are required for evaluation
(environment construction) and generation. Configure seed dataset paths
in `error_benchmark/configs/task_registry.yaml` for generation. Download requires
all selected archives to have unique entries in `SHA256SUMS`; all hashes are checked
before extraction. Downloads use `.part` files and resume when the server supports it.

## Rebuild metadata from real files

```bash
python scripts/build_release_metadata.py --eval /path/to/eval_data.tar \
  --training-scenes /path/to/training_scenes.tar \
  --demos /path/to/training_data.tar --output metadata
```

This preserves the source archives, emits CSV indexes, checks simulator-state and
scene-ID overlap, and fails if a demonstration cannot be read. It writes `eval_scenes.csv`,
`training_scenes.csv` and `recovery_demos.csv`; it does not index
`recovery_mimicgen_generated.tar` (`mimicgen_generated.csv` is not produced by this command).

## Export public code

```bash
python scripts/prepare_github_release.py /path/to/new-release-directory
```

The exporter includes the current working files in public code/data/documentation
paths, excludes internal notes and execution outputs, and checks for private
machine paths. It initializes an independent Git index with the exact three
submodule commits from the source repository. Review the staged diff, commit it,
then run `git submodule update --init --recursive` and the tests.

The released scene JSONs are data files and are not rewritten: their
`dataset.dataset_path` keeps the source-file path recorded at generation time on the
internal cluster. No operator identity is recorded.

## Corpus composition

The corpus contains 10,598 recovery trajectories in total: 1,641 collected recovery trajectories (human teleoperation and MimicGen-generated from training error scenes) and 8,957 trajectories augmented from the human demonstrations. The recovery-policy training data of the paper are successful recovery trajectories generated from training error scenes; regenerate them with `error_benchmark/scripts/augmentation/3c_generate_from_error_scene.py`. Authors and affiliations are in `CITATION.cff`.

## Integrated image observations

The two camera arrays rendered from saved states are stored inside their human
demonstration NPZs in `training_data.tar`. Their `camera_state_indices`,
`camera_state_times`, `camera_source` and `camera_metadata` fields specify alignment
and provenance. See `docs/DATA_FORMAT.md`. Complete numerical payloads and corpus
counts remain unchanged.

To regenerate images from saved states:

```bash
python -m scripts.render_recovery_state_images recovery.npz images.npz \
  --seed-dataset /path/to/threading_d0_prepared.hdf5 \
  --task-config error_benchmark/configs/tasks/threading.yaml
python -m scripts.integrate_recovery_images recovery.npz images.npz images.json integrated.npz
```

The integration command verifies source hashes, demo identity, image dimensions,
state indices and timestamps, preserves existing NPY payloads byte-for-byte, and
refuses to overwrite an output or replace existing image fields.

## Maintenance

Report issues and errata through the GitHub issue tracker
(https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark/issues) or the
Hugging Face Community tab
(https://huggingface.co/datasets/ErrorRecovery/ErrorRecoveryBenchmark/discussions).

## Changelog

- v1.2.0: documentation aligned with the paper; the release consists of four archives
  (`eval_data.tar`, `training_scenes.tar`, `training_data.tar`,
  `recovery_mimicgen_generated.tar`), whose files are unchanged from v1.1.2 (identical
  checksums); download and metadata URLs are pinned to the revision tag `v1.2.0`.
- v1.1.2: documentation update; data archives unchanged from v1.1.1.
