

# Facial Translucency Scoring

Source code accompanying a study of deep learning-based facial translucency score prediction. This repository is provided for double-anonymized peer review.

## Repository contents

- `original_resnet50_training_anonymized.py`: Original ResNet-50 model-development workflow, using separate participant groups for training and validation.
- `participant_level_5fold_anonymized.py`: Additional participant-level five-fold cross-validation and pooled out-of-fold (OOF) evaluation.

## Study design

The original model-development workflow used cheek-image patches from 50 participants (IDs 001–050) for training and 50 other participants (IDs 051–100) for validation/model selection. Approximately 50 patches per participant were available. For participant-level evaluation, image-level predictions were aggregated using the median. Because validation data informed model development, this is not a fully independent assessment of the complete model-selection procedure.

The additional five-fold cross-validation used all 100 participants, partitioned by participant ID rather than image. Within each fold, every image patch belonging to a participant remained in only one of the training, validation, or held-out test subsets. Each participant was tested once across the five folds.

Two configurations were examined:

| Configuration | Training participants | Validation participants | Test participants per fold |
| --- | ---: | ---: | ---: |
| A | 50 | 30 | 20 |
| B | 64 | 16 | 20 |

A new ResNet-50 model was trained within each fold. Model weights were selected by minimum validation loss and restored before held-out test prediction. Image-level predictions for each test participant were summarized by their median; all five test subsets were pooled to obtain 100 participant-level OOF predictions. Reported metrics include R², RMSE, and MAE.

## Requirements

Python with the libraries imported by the scripts, including TensorFlow/Keras, NumPy, pandas, scikit-learn, Pillow, and Matplotlib, as applicable. A compatible GPU environment may be helpful. Exact package versions and hardware specifications should be matched to the original execution environment before attempting numerical reproduction.

## Input data and execution

The scripts require locally supplied facial-image archives and corresponding reference scores. Input paths and archive names in the anonymized scripts are generic placeholders and may need to be adjusted to the local directory structure. Image filenames must retain the participant identifiers expected by the parsing logic. Review the path, filename, and score-indexing assumptions in each script before execution.

Run the scripts in an environment with their dependencies and authorized input data available, for example:

```bash
python original_resnet50_training_anonymized.py
python participant_level_5fold_anonymized.py
```

The two scripts represent separate analysis workflows; they need not be executed in sequence. They have been checked for Python syntax, but have not been independently rerun against the restricted research dataset in this public repository.

## Data availability and privacy

Facial photographs, image patches, participant-level scores, and other potentially identifying research data are **not** included in this repository to protect participant privacy and comply with data-sharing restrictions. Therefore, the repository documents the analysis procedures but is not a fully self-contained reproducibility package.

## Interpretation

The five-fold OOF evaluation assesses internal generalization to held-out participants within the study cohort. It is **not external validation**. Prior model-architecture and region-of-interest selection may still contribute residual selection bias; this evaluation is not nested cross-validation.

## Anonymity

This repository intentionally omits author names, affiliations, and contact details for double-anonymized review. Please do not add identifying information to issues, commits, or pull requests during review.
