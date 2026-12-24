# HeartWise V2 verification

## Observed results

These values come from `validation.json`. They describe one fixed split of UCI Heart Disease ID 45, with 242 training and 61 held-out records. The six missing entries are imputed inside each fitted pipeline. There are 131 negative and 111 positive labels in training, and 33 negative and 28 positive labels in the test set.

### Held-out test

| Model | Correct | Accuracy | Precision | Recall | F1 | ROC AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 53 / 61 | 86.89% | 81.25% | 92.86% | 86.67% | 0.9578 | 27 | 6 | 2 | 26 |
| Random Forest | 54 / 61 | 88.52% | 83.87% | 92.86% | 88.14% | 0.9383 | 28 | 5 | 2 | 26 |
| SVM (RBF) | 55 / 61 | 90.16% | 86.67% | 92.86% | 89.66% | 0.9610 | 29 | 4 | 2 | 26 |

For each confusion matrix, rows are actual class 0 and 1. Columns are predicted class 0 and 1. The four cells in row order are true negatives, false positives, false negatives and true positives. All three models missed two positive labels. A single correctly classified record changes accuracy by about 1.64 percentage points.

### Five-fold training cross-validation

Means ± population standard deviations across the same five stratified folds, all on the 242 training rows. Values below are fractions. Full precision, each fold's results, split row indices, test curves and matrices are in `validation.json`.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8470 ± 0.0216 | 0.8783 ± 0.0709 | 0.7838 ± 0.0337 | 0.8254 ± 0.0150 | 0.9065 ± 0.0197 |
| Random Forest | 0.8097 ± 0.0288 | 0.8129 ± 0.0442 | 0.7648 ± 0.0744 | 0.7851 ± 0.0387 | 0.8892 ± 0.0378 |
| SVM (RBF) | 0.8305 ± 0.0091 | 0.8609 ± 0.0701 | 0.7652 ± 0.0740 | 0.8041 ± 0.0206 | 0.8850 ± 0.0160 |

Logistic Regression was chosen as the default using only mean training-fold ROC AUC. SVM subsequently had the largest held-out accuracy and held-out ROC AUC. These small differences do not establish general superiority. The same CV results used for selection can be optimistic. Fold variation is not a confidence interval. This historical single-centre exercise has no external clinical validation.

## Verification record

Tested with Linux x86-64, CPython 3.12.16, the pinned dependencies in a clean virtual environment, Node.js 24.24.0 for numerical parity, Python Playwright 1.62.0 and Chromium 138.0.7204.0. No application deployment, patient accounts or live records were used.

- **Rebuild and metrics passed.** Six unittest checks covered data and missingness, training-only references, stratification and fold isolation, the CV selection rule, held-out predictions, precision, recall, accuracy, F1, ROC AUC, all confusion matrices and ROC points, export reproduction, invalid inputs and browser parity. All 61 test indices were excluded from every fold. The rebuilt model and validation exports agreed with the supplied ones.
- **Browser model parity passed.** Tested the 297 complete dataset rows and four synthetic or reference rows for each of the three models in JavaScript. All 903 scores and 11,739 signed input differences matched the scikit-learn calculation within 0.00000001 score points. The six incomplete rows still participate in Python training or evaluation through the imputation pipeline.
- **Offline behaviour passed.** The standalone HTML was opened as a local file in an offline browser context. Streamlit was started with the same Python command and loopback flags used in `run.bat`. During verification a test-only Python audit hook blocked external socket connections and DNS lookups from the server. The test browser allowed local files and loopback, rejected external requests and checked for unexpected WebSockets. No external requests or page errors were observed.
- **Both entry points passed interaction checks.** Three examples × three models, edits to all 13 fields, blank and out-of-range values, decimal precision, back/next, reset, the explanation table, results switching, three confusion matrices, ROC curves, and the field guide were checked. Viewports included 320, 390, 768, 920, 1024 and 1366 pixels. These are simulated widths, not physical device tests.
- **Windows scope.** A pip dry run resolved binary packages for the pinned requirements targeting CPython 3.12 win_amd64. Both batch files use Windows line endings. Native Windows batch execution, an offline Windows wheel installation and the Windows Edge browser were not tested. The no-install HTML provides a separate route for the demo.

## Optional test commands

Use `python -m unittest discover -s tests -v` after activating the project environment. Install Node.js separately if you need the JavaScript numerical comparison. Repeat the interactive checks after starting `run.bat` in a separate window. For browser testing only, use a development Python environment with Playwright and Chromium installed.

```bat
python -m pip install playwright==1.62.0
python -m playwright install chromium
python tests\browser_check.py
```

A local Chromium executable can also be supplied via the `HEARTWISE_BROWSER` environment variable. Set `HEARTWISE_HTML_ONLY=1` to test just the portable file. The browser test blocks external browser traffic. The Python audit hook was part of the release test harness only.

## Source integrity

The bundled `data/cleveland.csv` has SHA-256 `868cd646a53ffbc55611192bae7496911a163937c185710f6b8aa11549b88df1`. Source attribution, the licence and modelling details are in the README.
