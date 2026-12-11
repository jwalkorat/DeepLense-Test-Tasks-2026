# Test V: Lens Finding

## About the data
A strong gravitational lens is a massive object, usually a galaxy, that sits in front of a more distant galaxy and bends its light into arcs or multiple images. The dataset has observational images of strong lenses and of ordinary non-lensed galaxies. Each object is a (3, 64, 64) cutout in three filters. Non-lenses far outnumber lenses, so the task is a classification problem with strong class imbalance.

## Files
- [notebooks/](notebooks/)
  - [01_resnet18_no_handling.ipynb](notebooks/01_resnet18_no_handling.ipynb)
  - [02_resnet18_weighted_sampler.ipynb](notebooks/02_resnet18_weighted_sampler.ipynb) (main model)
  - [03_resnet34_weighted_sampler.ipynb](notebooks/03_resnet34_weighted_sampler.ipynb)
  - [04_resnet18_weighted_loss.ipynb](notebooks/04_resnet18_weighted_loss.ipynb)
  - [05_compare_all_runs.ipynb](notebooks/05_compare_all_runs.ipynb) (table and plots from the saved predictions)
- [weights/](weights/): one `.pth` per run
- [probs/](probs/): val and test probabilities of each run (`.npz`), read by notebook 05
- [figures/](figures/): test ROC curve of each run, and [compare_all_runs.png](figures/compare_all_runs.png)

## Runs
All four runs use the same split, seed (42), augmentation, optimizer and schedule (see the main README). Only the model and the imbalance handling differ:
1. ResNet18, no handling (control)
2. ResNet18, WeightedRandomSampler (weight 1/class count)
3. ResNet34, same sampler
4. ResNet18, weighted loss (`pos_weight` = 16.57, non-lenses / lenses)

## Results
| Run | Val AUC | Val PR-AUC | Test AUC | Test PR-AUC |
|---|---|---|---|---|
| 1. ResNet18, no handling | 0.9962 | 0.9558 | 0.9904 | 0.8473 |
| 2. ResNet18, sampler | 0.9942 | 0.9315 | 0.9929 | 0.8644 |
| 3. ResNet34, sampler | 0.9957 | 0.9566 | 0.9899 | 0.8613 |
| 4. ResNet18, weighted loss | 0.9941 | 0.9351 | 0.9889 | 0.8253 |

Test at the threshold with the best F1 on val (searched from 0.05 to 0.99, the test set was not used to pick it):

| Run | Threshold | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 1. No handling | 0.50 | 167 | 118 | 28 | 0.586 | 0.856 | 0.696 |
| 2. ResNet18 sampler | 0.96 | 173 | 73 | 22 | 0.703 | 0.887 | 0.785 |
| 3. ResNet34 sampler | 0.77 | 180 | 165 | 15 | 0.522 | 0.923 | 0.667 |
| 4. Weighted loss | 0.90 | 168 | 132 | 27 | 0.560 | 0.862 | 0.679 |

![comparison](figures/compare_all_runs.png)

## What it shows
- AUC does not separate the runs. The val order and the test order are different, and re-running one recipe moved test AUC by about 0.004.
- The weighted loss has the lowest test PR-AUC.
- At the default threshold of 0.5 the sampler finds more lenses than the control (recall 0.95 against 0.86) but with lower precision (0.41 against 0.59).
- After choosing the threshold on val, the ResNet18 sampler has the best F1. The ResNet34 result is lower mostly because its val-chosen threshold was lower. With 173 val lenses I would not read much into this.
- Test precision is low for every run because the test set has about 100 non-lenses per lens (val has about 17).

## Limitations
- Each configuration was trained once. numpy and the DataLoader workers are not seeded, so a re-run gives slightly different numbers.
- The normalisation mean/std were computed on the whole train folder, so val images are included.
- The thresholds were picked on val, whose class ratio differs from the test set.
- Not checked: whether the model relies on background noise or brightness instead of the lens.