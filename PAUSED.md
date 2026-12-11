# Aircraft classifier — project state

Saved 2026-12-11. The five-class accuracy goal (90%) is **met**; this file records how to continue later.

## Result

`five-v13-models` is the current best model: EfficientNetV2B0 at 320px, initialised from `five-v11-models/best_accuracy.keras` and then fully fine-tuned (all conv layers, BatchNorm frozen, AdamW + cosine, label smoothing 0.05, no class weights). Trainer: `train_five_v13.py`.

Source-grouped validation (666 images), independent flip-TTA evaluation in `five-v13-eval-v7.log`:

```
Overall accuracy: 617/666 (92.6%)
B-2   60/60  100.0%
F-14  39/49   79.6%
F-16 264/275  96.0%
F-22 105/121  86.8%
F-35 149/161  92.5%
```

Raw epoch 7 validation accuracy was 92.34% (no TTA). Previous best was 82.6% (v11, TTA). The held-out test split has not been used for selection.

## Training state

The run was configured for 30 epochs but **stopped during epoch 8** when the session closed. Best checkpoint (epoch 7) is saved and intact:

- `five-v13-models/best_accuracy.keras` (75,090,799 bytes)
- `five-v13-models/aircraft.keras` (identical SHA256, used by the app)
- `five-v13-models/history.csv`, `five-v13-training.log`, `five-v13-models/training.json`

To resume fine-tuning from the best checkpoint:

```powershell
python train_five_v13.py "C:\Users\am7508\Downloads\militaryaircraftdetectiondataset\crop" `
  --output five-v13-models --init five-v13-models/best_accuracy.keras `
  --size 320 --epochs 22
```

There is no optimizer-state checkpoint, so the resumed run restarts the cosine schedule from 1e-4; that is fine for further gains but is not a bit-exact continuation. `train_five_v13.py` also accepts `--backbone`, so a 384px EfficientNetV2S run can be built from `five-v12-models/best_accuracy.keras`.

## App state

`config.py` now defaults to `SIZE=320` and `DEFAULT_MODEL_DIR="five-v13-models"` for the five-class setup. The Flask app was last run at http://127.0.0.1:5000 serving the v13 snapshot, but no server is left running after the session closed. Start it with:

```powershell
cd C:\Users\am7508\Downloads\aircraft-classifier
python app.py
```

## Live upload verification (`verify_uploads.log`)

With the v13 snapshot:

- 5/5 unseen validation aircraft correct (B-2, F-14, F-16, F-22, F-35).
- 4/5 aircraft illustrations correct; the F-14 illustration returned "uncertain" (best guess F-14, 37.9%).
- 6/7 non-aircraft rejected (noise ×3, solid ×3). A Windows UI screenshot passed as F-16 at 55.0%.

`gate_probe.py` / `gate_probe.log`: the screenshot's ImageNet aircraft score is ~0.0005, but its max ImageNet confidence is only 0.576, so the current gate rule (`aircraft < 0.05 and max >= 0.85`) does not fire. A simple aircraft-score threshold is unsafe because ~45% of real aircraft crops score below 0.02 on the ImageNet aircraft classes. A targeted rule (aircraft score < 0.002 **and** classifier confidence < ~0.70) would reject the screenshot while sparing confident aircraft, at the cost of ~1–2% of hard crops.

## New files from this session

- `train_five_v13.py` — full fine-tune trainer used for the 92.6% model.
- `train_trio_v14.py` — F-16/F-22/F-35 specialist at 384px (prepared, not yet trained).
- `fusion_eval.py` — blends the trio specialist into the generalist (prepared).
- `ensemble_eval.py` — multi-checkpoint probability blending (prepared).
- `eval_tta.py`, `eval_variants.py`, `verify_uploads.py`, `gate_probe.py` — evaluation/test helpers.

## Suggested next steps

1. Resume `train_five_v13.py` for the remaining epochs and re-run `evaluate_model.py --tta`.
2. Optional accuracy push: train `train_trio_v14.py` (384px, from v13) and fuse with `fusion_eval.py`; F-22 vs F-35 is still the main confusion (12 F-22 → F-35 errors).
3. Optional robustness: apply the targeted gate rule and re-run `verify_uploads.py` and `evaluate_candidate.py --split validation`.
4. Reserve the test split for one final site-route evaluation after choosing the final model.
