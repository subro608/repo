# Data pipeline

The data pipeline turns raw NWB session files (Allen Brain Observatory
Visual Coding NeuroPixels, IBL Brain-Wide Map) into compact pickled
datasets that the SSL training loop can consume.

## Stages

1. **`build_balanced_index.py`**
   Produces a balanced session-level index with 13 coarse brain regions
   (VIS, HPF, OLF, AMY, CTX-STR, TH-GEN, VIS-TH, AUD-TH, SM-TH, RT-ZI,
   MB-Tect, MB-Teg, Misc) — 1000 samples per class per split.

2. **`build_compact_balanced_data.py`**
   Materializes the balanced index into a single compact directory of
   `(signal, meta_str, label_id, ccf_xyz)` tuples. This is what the
   training loop loads.

3. **`build_atlas_dataset.py`** / **`build_probe_dist_v2_any_scale.py`** /
   **`build_lp_eval_folds.py`**
   Build the larger atlas-aware datasets used for ft_gauss training and
   linear-probe evaluation (lp_eval / lp_eval_v2 116-class splits).

4. **`lazyloader_dataset.py`**
   `CompactDataset` (primary, used by all training scripts) and
   `SessionDataset` (legacy lazy loader). Signal length is 3750 samples
   at 1250 Hz (3 seconds), GPU-resampled to 16 kHz before the backbone.

5. **`filter_lp_eval_shared_classes.py`** / **`filter_compact_data.py`**
   Filter compact splits down to the 116 classes shared between the
   coarse SSL pre-training and the fine-grained linear-probe evaluation.

## Expected layout under `${DATA_DIR}`

```
${DATA_DIR}/
  Allen/sessions/                      # raw NWB
  Allen_w2v2/Allen/                    # session pickles produced by stage 0
  compact_balanced_session_level/      # output of build_compact_balanced_data
  compact_atlas_*/                     # output of build_atlas_dataset
  compact_atlas_lp_eval/               # 116-class linear-probe eval splits
  channels.csv                         # CCF coordinates by channel
```
