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
3. **Train** models on the official 21 training subjects; tune KNN (`k`) and SVM (`C`, `gamma`) with 5-fold **GroupKFold** by participant.
4. **Evaluate** on the 9 test subjects (no subject overlap with training).
5. **Output** accuracy and macro F1 comparisons, per-class reports, a confusion matrix for the best model, and one example prediction.

Results are written to the `results/` folder (CSV, PNG plots, text classification reports).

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