# HeartWise V2

A local classroom experiment in binary classification. Explore invented cases, compare three scikit-learn models, and inspect one input at a time. **Do not use real patient details.** Scores describe model behaviour on a historical classification task. They do not measure personal risk, predict future disease, give a clinical probability, or provide a diagnosis.

## Fastest way to present on Windows

1. Right-click the ZIP, choose **Extract All**, and open the extracted **HeartWise-V2** folder.
2. Double-click **HeartWise.html**. Use a recent version of Edge or Chrome with JavaScript enabled. If Windows opens an editor, use **Open with** and select the browser.
3. The full demo works offline. It needs no install, server, sign-in or cloud connection. Keep **HeartWise-V2-Guide.pdf** handy for the viva.

Start with **Case A** (46.1 on Logistic Regression) and switch to **Case C** (75.5). Use **All inputs** to see why the score changed relative to individual reference values. Try changing one field, then reset the case. Switch between models without changing the inputs. In **Compare models**, show the held-out results, switch to five-fold CV and use the confusion matrix dropdown. **Data & method** includes all 13 field definitions, score meanings and limitations.

The built-in cases are fictional. The form limits numeric fields to the observed Cleveland ranges. The limits are for this exercise only. Incomplete or invalid entries pause scoring. The score updates automatically as you edit. The app does not store entries or send them to a server. Reloading restores the default example.

## Run the Python and Streamlit project

Install 64-bit CPython 3.12 with the Windows `py` launcher. For a normal first setup, connect to the internet and double-click **setup.bat**. It creates a project-specific `.venv` and installs the pinned dependencies. After setup double-click **run.bat**, even when offline. Leave its console open. Browse to `http://127.0.0.1:8501` if a tab does not open. Press **Ctrl+C** in the console to stop.

Equivalent commands in **Command Prompt** from the extracted folder are below. Running from this folder loads the local `.streamlit/config.toml` settings that restrict the server to loopback, disable usage telemetry and suppress the email prompt.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --browser.serverAddress=127.0.0.1 --browser.gatherUsageStats=false
```

If port 8501 is busy, close the earlier demo console or change `--server.port=8501` to `--server.port=8502` and browse to the new port. If Python is missing, use the portable HTML. If you move the source folder, create a new virtual environment in a fresh extraction. Virtual environments are machine-specific.

### Optional setup without internet on the presentation PC

Use another internet-connected **64-bit Windows** computer with the **same Python 3.12 architecture** to download binary wheels, including dependencies. Run this command from a copy of the extracted project.

```bat
py -3.12 -m pip download --only-binary=:all: --dest wheelhouse -r requirements.txt
```

Copy that whole `wheelhouse` directory into the target project's folder next to `setup.bat`. The offline computer must already have 64-bit Python 3.12 with the launcher and pip. In Command Prompt run the following.

```bat
setup.bat offline
run.bat
```

The ZIP contains the ready-to-run HTML and model assets. Python installers and dependency wheels are separate. No package download is attempted by `run.bat`. For Linux with Python 3.12 use `python3.12 -m venv .venv`, then substitute `.venv/bin/python` for `.venv\Scripts\python.exe` above.

## Reproduce the experiment

The original Streamlit project used UCI ID 45 via a network fetch, dropped incomplete rows and displayed one forest's overall feature importance. V2 uses the same 13 source columns and binary target. It keeps 303 records, trains three pipelines and calculates case-specific differences. The changed split, preprocessing and record count mean V1 and V2 accuracies cannot be compared directly.

Run the following in the extracted project after setting up the virtual environment. The last two commands regenerate the local outputs. To check the shipped results before overwriting them, run the test command first.

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe build.py
```

- `train.py` checks the CSV checksum and shape, regenerates `data/model.json` and `validation.json`, and prints real scores. Training uses one numerical thread, fixed seeds and no web requests. Tiny floating-point differences can occur across platforms.
- `build.py` embeds the local CSS, DM Sans font, JavaScript, fitted numerical parameters and comparison results in `HeartWise.html`. It uses only the Python standard library. Rebuild after changes. Keep the raw CSV unmodified, including line endings.
- `app.py` builds the same interface from the bundled source via Streamlit. It loads the fitted coefficients, forest nodes, SVM support vectors and preprocessing parameters. Inference is local in `web/score.js` with no Python pickle deserialization, retraining or network dependency. `web/dashboard.js` defines the fictional cases and controls. `web/style.css` contains the responsive layout. Restart the Streamlit process after changing the source.
- `tests/test_models.py` verifies the split, fold isolation, preprocessing references, reproducibility, metrics, matrices and ROC coordinates. The JavaScript parity test additionally needs Node.js on PATH, with no npm packages. It skips that one test if Node is unavailable.
- `tests/browser_check.py` is an optional developer integration test using Python Playwright and Chromium. See `VALIDATION.md` for the test environment and results. No test tooling is required for the demo.

### Training design

We use `num = 0` for class 0 (absence) and `num = 1–4` for class 1 (presence). Four vessel counts and two thal results are missing. The seed-42 stratified 80/20 split gives 242 training rows and 61 held-out rows. Each model uses the same five shuffled stratified folds within the 242 training rows, with seed 42.

Every fold fits a new scikit-learn pipeline. Numeric columns (age, resting BP, serum cholesterol, maximum heart rate, ST depression and vessel count) use median imputation and standard scaling. The seven remaining categorical fields use most-frequent imputation and one-hot encoding. All preprocessing learns only from that fold’s training rows. Final pipelines fit all 242 training records after choosing the default by **mean training-fold ROC AUC**. An exact tie uses forest, logistic regression, then SVM order. The 61 held-out rows are used only for reporting. We do not refit on the combined dataset.

The forest has 150 trees, Logistic Regression uses L2 regularisation with C = 1 and LBFGS, and the RBF SVM uses C = 1 with gamma set to scale. The score runs from 0 to 100. It is 100 times the positive-class output of the forest or logistic model. For SVM it is 100 times the sigmoid of the decision margin, preserving rank. Scores use different scales of support and are not clinically calibrated. Classification uses the unrounded score. Above 50 favours class 1. A tie goes to class 0 for the forest and logistic model and class 1 for SVM. The positive class for precision, recall and F1 is 1.

### How individual explanations work

For each input we hold the other twelve constant and replace it with its training reference. We use the mode for categories and vessel count and rounded medians for the other numeric fields. The signed difference is the original score minus the substituted score. Larger absolute differences rank first. For example, Case A scores 46.1 with Logistic Regression. Substituting the reference chest pain category raises its score to about 78.4, so the displayed contribution is −32.3 points. This sensitivity check is local to the chosen case. Effects can interact and cannot be summed to reconstruct the score. Some substituted combinations can be unrealistic. These comparisons do not identify causes or suggest any action.

### Limits

The Cleveland data come from one historical clinical setting and include specialised test measurements. They do not represent a general screening population. Only two sex categories were recorded. Small test sets yield variable results, and no external validation, subgroup reliability study or clinical calibration is provided. The models describe the examination label only.

## Data, attribution and local assets

- Andras Janosi, William Steinbrunn, Matthias Pfisterer and Robert Detrano. *Heart Disease*. UCI Machine Learning Repository, [DOI 10.24432/C52P4X](https://doi.org/10.24432/C52P4X). The Cleveland data were collected by Robert Detrano and colleagues at the Cleveland Clinic Foundation. The repository distributes the dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- `data/cleveland.csv` is an unchanged copy of the [official CSV](https://archive.ics.uci.edu/static/public/45/data.csv), renamed for clarity. We transform the outcome and preprocess features in memory as described above. See [UCI ID 45](https://archive.ics.uci.edu/dataset/45/heart+disease) and the [original codebook](https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/heart-disease.names). In particular, `ca` counts major vessels coloured by fluoroscopy. The `thal` codes are 3 normal, 6 fixed defect and 7 reversible defect. We keep the original test name and numeric ST depression values.
- Local [DM Sans](https://github.com/google/fonts/tree/main/ofl/dmsans) by the DM Sans Project Authors, SIL Open Font License 1.1. See `web/OFL.txt`. The interface uses custom inline SVGs. The external links in this document are for attribution only.
