# RecoverBench Evaluation Protocol

This document defines the RecoverBench evaluation protocol. It is the protocol of Table 2 of the paper. Results that follow every rule below are directly comparable to Table 2 and to each other; disclose any deviation (§7).

The single most important rule:

> **Recovery Success Rate (RSR) must always be reported alongside Normal Success Rate (Normal SR) on the same tasks.** RSR is the primary metric; Normal SR from clean initial states shows whether a low RSR reflects poor recovery or poor nominal competence.

---

## 1. Task success criterion

**Definition.** Task success on any RecoverBench task is determined by the underlying robosuite environment's `_check_success()` predicate, evaluated at every environment step. **A rollout succeeds as soon as the predicate first holds (first-success rule)**; the episode then terminates. Otherwise it fails when the step budget is exhausted.

**Reference implementation** (e.g., for `stack`, in `shared/mimicgen_workspace/robosuite/robosuite/environments/manipulation/stack.py`): "blocks are correctly stacked" iff (1) the lifted block exceeds the table height threshold, (2) the gripper is no longer holding it, and (3) the held block contacts the target block.

**This criterion applies uniformly to every RBG, including RBG_E (Realign): success means task completion.**

In the released evaluators the rule is `--success-streak-frames 1`, the default (`error_benchmark/scripts/training/success_tracker.py`). `--success-streak-frames 10` selects a stricter rule (10 consecutive success frames); results scored with it are not comparable to Table 2 and must be reported as a deviation.

---

## 2. From-error-state evaluation (Recovery Success Rate)

**Per-scene procedure:**
1. Load the error scene from the downloaded evaluation set, `error_scenes/<task>/scenes/<scene_id>.npz` and its JSON (`eval_data.tar`, 1,360 scenes: 10 per task-subtype cell over the 136 feasible cells).
2. Create the task environment (robosuite 1.4.1, MuJoCo 2.3.2; Sawyer for `pick_place`, Panda for the other five tasks) matching the scene JSON's environment fingerprint (`env_fingerprint`), reset it, and set the simulator state to the stored `post_sim_state`.
3. Apply one neutral action to obtain the first observation. This step is not counted in the step budget.
4. Run the policy for at most **500 environment steps**. Pi 0.5 samples a chunk of 10 actions per query and executes the first 5 (`--replan-interval 5`); its sampling is stochastic.
5. Score success per §1 (first-success rule).

Each scene is rolled out **once**; the scene is the unit of analysis. Whether the predicate already holds after the neutral step is recorded as the diagnostic `already_success`; it is not by itself a success.

**Reporting unit.** RSR of a task = (# successful scenes) / (# scenes of that task) (240 scenes per task, 200 for coffee and threading).

**Avg.** The headline number is **Avg, the unweighted mean of the six per-task RSRs** (as in Table 2), not the rate pooled over all 1,360 scenes.

**Required reporting granularity:**
- RSR per **task** (6 numbers) and their unweighted mean (Avg)
- RSR per **RBG** (5 numbers: A, B, C, D, E). The RBG of a scene follows from its `error_name` through the taxonomy (`error_benchmark/framework/error_taxonomy_v5.py`); the data files have no RBG field.
- RSR per **degree** (D0/D1)
- (Optional but encouraged) RSR per **subtype** (24 numbers) and per **(task, subtype)** cell

**Reference scripts.** `error_benchmark/scripts/training/eval_pi05_error_scenes_multi.py` (Pi 0.5) and `error_benchmark/scripts/training/eval_bc_rnn_error_scenes.py` (BC-RNN) implement this procedure end-to-end; run them with `--max_steps 500 --success-streak-frames 1` (the defaults).

---

## 3. Clean-start evaluation (Normal Success Rate)

**Procedure.** Run the same policy from each task's clean initial-state distribution, following MimicGen's evaluation setting: **50 episodes per task**, with MimicGen's per-task rollout horizons capped at 500 steps (400 steps for coffee, stack, stack_three and threading; 500 for pick_place and three_piece_assembly), using the D0 environment variant of each task. An episode succeeds as soon as the environment reports success (first-success rule). Normal SR = (# successful episodes) / 50 per task; **Avg is the unweighted mean of the six per-task rates.** Exception: the BC-RNN Normal SR in Table 2 used a 500-step horizon for all six tasks (§6).

**Reference script.** `error_benchmark/scripts/training/eval_mimicgen_clean_start.py` (the Normal SR evaluator, for policies served through openpi), launched for all six tasks by `error_benchmark/scripts/training/launch_pi05_mimicgen_sr.sh`. It waits 10 neutral steps for objects to settle before the policy acts (not counted) and executes 5 actions per predicted chunk.

`eval_bc_rnn_error_scenes.py` also runs clean-start rollouts for BC-RNN checkpoints (`--num_clean 50`, same success rule as §1). Its clean-start budget is `--clean_max_steps` (default: `--max_steps`, 500); set `--clean_max_steps` to the task's horizon above to follow this protocol while keeping the 500-step error-scene budget. The BC-RNN Normal SR in Table 2 used 500 steps for all tasks (§6).

**Leaderboard entries report Normal SR and RSR for every task.**

---

## 4. Reproducibility checklist

A compliant submission must report:

- [ ] **Policy weights checksum** (e.g., SHA-256 of the model file or git commit of training code)
- [ ] **Evaluation seed** (the RNG seed used for any non-deterministic action sampling)
- [ ] **Environment fingerprint match** — the `env_fingerprint` field from each scene's JSON must match the environment loaded at evaluation time. Mismatched fingerprints invalidate the run.
- [ ] **Per-task RSR** (6 numbers), **Avg** (unweighted mean) and **per-RBG RSR** (5 numbers)
- [ ] **Normal SR** for every task on which RSR is reported
- [ ] **Training-data disclosure**: which RecoverBench training subsets (human, MimicGen-generated, augmented, or recovery trajectories generated from training error scenes) were used, if any
- [ ] **Step budget and success rule**: confirm 500 steps and the first-success rule were used (or disclose the deviation)

---

## 5. Leaderboard table template

Copy this template into your paper. Replace `[Method]` with your method name and fill in measured numbers.

| Method | Task | Normal SR | RSR | RSR_A | RSR_B | RSR_C | RSR_D | RSR_E |
|--------|------|-----------|-----|-------|-------|-------|-------|-------|
| [Method] | pick_place | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ |
| [Method] | stack | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ |
| [Method] | coffee | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ |
| [Method] | threading | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ |
| [Method] | stack_three | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ |
| [Method] | three_piece_assembly | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ |
| [Method] | **Avg** (unweighted mean of tasks) | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ | _.__ |

`RSR_X` denotes RSR restricted to scenes belonging to RBG `X`. A `—` is acceptable for a (task, RBG) cell if no scenes of that RBG exist for the task.

---

## 6. Paper results and reproducibility

Pi 0.5 (Recovery) reaches a 48.6% Avg Recovery Success Rate (Table 2), under this protocol: first-success rule, at most 500 environment steps after the uncounted neutral step, one rollout per scene, and the unweighted mean of the six per-task RSRs. Pi 0.5 Normal SR in Table 2 is the clean-start success over 50 episodes per task from `eval_mimicgen_clean_start.py` (§3); BC-RNN Normal SR in Table 2 is the clean-start success of the final epoch-50 checkpoint over 50 episodes per task with a 500-step horizon, from robomimic rollouts; the clean mode of `eval_bc_rnn_error_scenes.py` uses the same budget.

Pi 0.5 samples actions stochastically, so a re-run of the same checkpoint can differ from Table 2 scene by scene. A reproducible result needs the exact checkpoint, training-data manifest, evaluation manifest, rollout seed, and success settings (`--success-streak-frames 1`, `--max_steps 500`).

---

## 7. Deviation reporting

If your evaluation must deviate from this protocol (e.g., different step budget, the stricter 10-frame success rule, RBG subset due to compute constraints, alternative success criterion required by your method), **disclose the deviation prominently** in the leaderboard table caption and explain why. Clearly-disclosed deviations are useful research; undisclosed deviations make leaderboard numbers incomparable.
