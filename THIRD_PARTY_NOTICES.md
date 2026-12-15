# Third-party notices

The LICENSE in this repository covers only original work by the copyright
holder. Third-party code, models and data keep their original licenses, and
their notices must be preserved here when they are added to the repository.

| Component | Source | License | Used for | Status |
| --- | --- | --- | --- | --- |
| PretrainedSED (fPaSST checkpoints, inference code) | https://github.com/fschmid56/PretrainedSED | MIT | Teacher model | planned |
| DCASE 2024 Task 1 baseline | https://github.com/CPJKU/dcase2024_task1_baseline | check before copying | Student starting point | planned |
| EfficientSED | https://github.com/theMoro/EfficientSED | not stated in README — check LICENSE | Teacher plan B | planned |
| RealDESED | https://github.com/fschmid56/RealDESED | audio CC0/CC BY, annotations CC BY 4.0, code MIT | Fine-tuning and public test | planned |

When a component is vendored or adapted:

1. Copy its LICENSE file to `third_party/<component>/LICENSE`.
2. Keep the original copyright headers in any copied file.
3. Change the status above to `included` and note which files.

Datasets and checkpoints are not committed to this repository (see `.gitignore`).
