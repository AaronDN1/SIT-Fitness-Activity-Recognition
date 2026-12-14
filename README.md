# Human Activity Recognition (UCI HAR)

Python program that reads the [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) dataset from a local folder, builds time-domain features from each 2.56 s sensor window, and compares **KNN**, **SVM**, and a **majority-class baseline** on held-out participants.

Activities: Walking, Walking upstairs, Walking downstairs, Sitting, Standing, Lying down.

## Setup

1. Install Python 3.10+ (3.11 recommended).
2. Place the dataset in the project (already included if you cloned or copied this folder):

   ```
   human+activity+recognition+using+smartphones/
     UCI HAR Dataset/
       UCI HAR Dataset/
         train/
         test/
         activity_labels.txt
         ...
   ```

3. Create a virtual environment (optional but recommended):

   ```powershell
   cd "C:\Users\adnat\OneDrive\Desktop\Fitness Activity Recognition"
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

## Run

```powershell
python main.py
```

Use a specific test window for the demo prediction:

```powershell
python main.py --example-index 100
```

Point to another dataset copy:

```powershell
python main.py --data-dir "D:\path\to\UCI HAR Dataset"
```

## What the program does

1. **Load and check** inertial signals (body acceleration and gyroscope), labels, and subject IDs; print activity and participant summaries.
2. **Features** per window: mean, standard deviation, min, max for each axis, plus magnitude statistics — once with accelerometer only and once with accelerometer + gyroscope.
3. **Validate and select** the model, hyperparameters, and feature set with 5-fold **GroupKFold** on the official 21 training subjects. Macro F1 is the selection metric, with accuracy used only to break ties.
4. **Train** the selected configuration on all training subjects, then evaluate it once on the 9 held-out test subjects (no subject overlap with training).
5. **Output** cross-validation comparisons, final held-out test metrics, a per-class report, a confusion matrix, and one example prediction.

Results are written to the `results/` folder. Validation comparisons and final test metrics are stored separately so the test participants are never used to choose a model or feature set.

## Project files

| File | Role |
|------|------|
| `main.py` | Entry point |
| `data_loader.py` | Read dataset splits |
| `features.py` | Window feature extraction |
| `models.py` | Baseline, KNN, SVM, metrics |
| `visualize.py` | Charts and summary table |
| `config.py` | Paths and activity names |

## Citation

If you use this dataset in a report, cite Anguita et al., ESANN 2013 (see `README.txt` in the dataset).
