# dev/archive

Code and results that are not part of any current workflow: superseded versions, one-off checks, research code. Kept because single snippets may still be valuable.
These files keep their OLD flat imports and hardcoded paths and are NOT expected to run. Nothing here is used by `main/`, `lib/` or the other dev folders.
Rule for new additions: put a file into a topic subfolder (a new one if needed) and add a line below.

| folder / file | what it is |
|---|---|
| `rule_based_downbeat/` | Old rule-based downbeat code, superseded by the learned downbeat model. |
| &nbsp;&nbsp;`downbeat_e2e.py` | Rule-based downbeat end-to-end check (hardcoded attachment path). |
| &nbsp;&nbsp;`downbeat_lab.py` | Research script: rule-based downbeat lab. |
| &nbsp;&nbsp;`downbeat_replay.py` | Rule-based downbeat replay. |
| `removed_phase_fix_and_snare_override/` | Replays and tests of code paths that were removed from the pipeline. |
| &nbsp;&nbsp;`replay_flagged.py` | Replay of the removed phase_fix / snare_override path for flagged tracks. |
| &nbsp;&nbsp;`replay_override.py` | Replay of the removed snare_override path (multiprocessing). |
| &nbsp;&nbsp;`phase_snapping_test.py` | Test of the removed phase snapping (was `snap_test.py`). |
| `kick_and_snare_research/` | Research scripts not referenced by the pipeline. |
| &nbsp;&nbsp;`kick_sweep_detection.py` | Kick sweep detection (was `kick_sweep.py`). |
| &nbsp;&nbsp;`snare_kick_joint_lock.py` | Joint snare/kick lock (was `snare_kick.py`). |
| `phase_ranker_exploration/` | Early phase-ranker work (was `session13__*`). |
| &nbsp;&nbsp;`classify_failures_of_eval_report.py` | Early failure classification of an eval report (hardcoded upload path). |
| &nbsp;&nbsp;`truth_anchor_and_period_from_fold_statistics.py` | Truth anchor/period per track from fold statistics (writes foldstat.json, read by the next file). |
| &nbsp;&nbsp;`fold_statistics_mode_analysis.py` | Mode statistics on the foldstat.json output. |
| &nbsp;&nbsp;`phase_ranker_first_cross_validation.py` | First phase-ranker CV (superseded by dev/model_training/beatgrid/phase_ranker_cross_validation.py). |
| &nbsp;&nbsp;`replay_end_to_end.py` | End-to-end replay with out-of-fold phase models (superseded by dev/evaluation/replay_full_pipeline.py). |
| &nbsp;&nbsp;`phase_model_fold0.json` ... `fold4.json` | Phase models of the 5 CV folds (CV artifacts, loaded by replay_end_to_end.py). |
| `older_versions_of_kept_scripts/` | Earlier versions of scripts that live on in dev/model_training (was `session14__*`). |
| &nbsp;&nbsp;`fine_and_downbeat_rows_older_version.py` | Older build of the fine/downbeat rows (superseded by build_fine_and_downbeat_rows.py). |
| &nbsp;&nbsp;`downbeat_rows_older_version.py` | Older downbeat row builder (superseded). |
| &nbsp;&nbsp;`downbeat_cross_validation_older_version.py` | Older downbeat CV (superseded by downbeat_cross_validation.py). |
| &nbsp;&nbsp;`fine_adjust_rows_older_version.py` | Older fine-adjust row builder (superseded). |
| &nbsp;&nbsp;`genre_map_older_version.py` | Older genre map (differs from the kept genre_map.py). |
| &nbsp;&nbsp;`track_metrics_older_version.py` | Older track metric (differs from the kept track_metrics.py). |
| &nbsp;&nbsp;`compare_against_ground_truth_output_old_run.txt` | Output of an old compare_against_ground_truth run. |
| `models_trained_on_first_961_tracks/` | Downbeat and fine-adjust models trained on the first 961 tracks only (holdout comparison; was `session15__*`). |
| `drop_candidate_experiments/` | Experimental variants of the drop candidate trainer, not in production. |
| &nbsp;&nbsp;`after_drop_features.py` | Experimental after-drop features used only by the next file (was `phrasing__experimental__adfeats.py`). |
| &nbsp;&nbsp;`drop_candidate_trainer_variant_7.py` | Experimental variant 7 of the drop candidate trainer (was `...cand7.py`). |
| `restructure_scripts/` | One-off scripts of the 2026-11 rename work (comparison and rename tools with hardcoded sandbox paths). The still-useful checks live in `dev/tests/refactor_verification/`. |
