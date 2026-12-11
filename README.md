# DeepLense Test Tasks 2026
ML4SCI | DeepLense evaluation tests

## Overview
My solutions for Common Test I (multi-class classification) and Specific Test V (lens finding) of the DeepLense evaluation tests.

| Task | Model | Result |
|---|---|---|
| Common Test I: 3-class classification (no / sphere / vort) | ResNet18 | Val acc 96.48%, macro AUC 0.9953 |
| Test V: lens finding (lens / non-lens) | ResNet18 + weighted sampler | Test AUC 0.9929, test PR-AUC 0.8644 |

## Repository Structure

<pre>
DeepLense-Test-Tasks-2026/
├── <a href="common_test_1/">common_test_1/</a>
│   ├── <a href="common_test_1/common_test_1.ipynb">common_test_1.ipynb</a>
│   ├── <a href="common_test_1/resnet18_common_test1.pth">resnet18_common_test1.pth</a>
│   └── <a href="common_test_1/roc_confusion.png">roc_confusion.png</a>
├── <a href="test_v_lens_finding/">test_v_lens_finding/</a>
│   ├── <a href="test_v_lens_finding/notebooks/">notebooks/</a>
│   ├── <a href="test_v_lens_finding/weights/">weights/</a>
│   ├── <a href="test_v_lens_finding/probs/">probs/</a>
│   └── <a href="test_v_lens_finding/figures/">figures/</a>
├── <a href="requirements.txt">requirements.txt</a>
├── <a href="README.md">README.md</a>
└── <a href=".gitignore">.gitignore</a>
</pre>

## Common Test I: Multi-Class Classification

### Dataset

This is a dark matter classification task on simulated strong lensing images. A massive foreground galaxy bends the light of a more distant galaxy into arcs or rings, and substructure inside the lens galaxy distorts the arcs slightly. The three classes are no substructure, sphere (subhalo) substructure as expected for cold dark matter, and vortex substructure as expected for superfluid dark matter. The model has to tell them apart from the image alone.

- Three classes: no substructure (no), sphere substructure (sphere), vortex substructure (vort)
- `.npy` files, shape (1, 150, 150)
- 30,000 train / 7,500 val (2,500 per class)
- I used the given train/val folders as they are. The test doc mentions a 90:10 split, I didn't redo it.

### Preprocessing (train only augmentation)
- Resize to 256x256
- Normalised with my own mean/std (0.0617 / 0.1171), taken from every 50th train image
- Random horizontal and vertical flip (p=0.5)
- Random rotation (20 degrees)

### Model
ResNet18 pretrained on ImageNet. `conv1` is replaced with a 1-channel conv and `fc` with a 3-class layer.

- Loss: CrossEntropyLoss
- Optimizer: Adam (lr=1e-4, weight decay=1e-4)
- Scheduler: cosine decay from 1e-4 to 1e-6 (stepped every batch)
- Epochs: 15, batch size 32
- Platform: Google Colab (T4), dataset zip on my Drive

### Training Curves
| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|---|---|---|---|---|
| 1 | 0.8293 | 58.50% | 0.5210 | 77.65% |
| 5 | 0.2380 | 91.38% | 0.1954 | 92.71% |
| 10 | 0.1436 | 95.04% | 0.1252 | 95.65% |
| 15 | 0.0989 | 96.63% | 0.1041 | 96.48% |

### Results
- Val Accuracy: 96.48%
- Macro AUC: 0.9953

| Class | AUC | Precision | Recall |
|---|---|---|---|
| no | 0.9954 | 0.94 | 0.99 |
| sphere | 0.9922 | 0.97 | 0.93 |
| vort | 0.9983 | 0.98 | 0.97 |

![ROC + confusion](common_test_1/roc_confusion.png)

Sphere is the weakest class. 123 sphere images were predicted as "no" and 51 as "vort".

### Notes
- Val was used for monitoring and for the final numbers. There is no separate test set.
- Results change slightly between runs. The same code gave 96.28%, 96.43% and 96.48% in three runs.
- Before this I tried no normalisation with lr 1e-3 (about 92-94%, overfit) and a manual lr drop without a scheduler (96.28%). Those notebooks are not in this repo.

## Test V: Lens Finding

### Dataset
Binary classification (lens / non-lens), images of shape (3, 64, 64). Validation is a stratified 10% of train. The test folders were used only for the final scores.

| Split | Lenses | Non-lenses | Ratio |
|---|---|---|---|
| Train | 1,557 | 25,807 | about 1:17 |
| Val | 173 | 2,868 | about 1:17 |
| Test | 195 | 19,455 | about 1:100 |

### Model
- ResNet18 pretrained on ImageNet, 3-channel input, one output logit
- Loss: BCEWithLogitsLoss
- Optimizer: Adam (lr=1e-4, weight decay=1e-4), cosine decay to 1e-6, stepped every batch
- 10 epochs, batch size 32, images resized to 256x256, best epoch picked by val AUC
- Train-only augmentation: horizontal and vertical flip, random rotation (up to 180 degrees)
- Per-channel mean/std, from every 50th train image

### Imbalance handling
Four runs on the same split, each trained once:
1. ResNet18, no handling (control)
2. ResNet18, weighted sampler (main model)
3. ResNet34, weighted sampler
4. ResNet18, weighted loss

### Results (test set)
| Run | AUC | PR-AUC |
|---|---|---|
| ResNet18, no handling | 0.9904 | 0.8473 |
| ResNet18, weighted sampler | 0.9929 | 0.8644 |
| ResNet34, weighted sampler | 0.9899 | 0.8613 |
| ResNet18, weighted loss | 0.9889 | 0.8253 |

Main model on val: AUC 0.9942, PR-AUC 0.9315.

![ROC and PR comparison](test_v_lens_finding/figures/compare_all_runs.png)

> **Detailed Test V results:** [test_v_lens_finding/README.md](test_v_lens_finding/README.md)

### Notes
- Test AUC ranges from 0.9889 to 0.9929 across the four runs. Re-running the same recipe moved it by about 0.004, and the test set has only 195 lenses, so I don't claim a winner on AUC.
- Test precision is low (0.41 for the sampler at threshold 0.5) because the test set has about 100 non-lenses per lens. AUC doesn't depend on that ratio.