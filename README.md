# Study Habits, Attendance, and Mathematics Performance

This CSE 163 project analyzes the mathematics course data from the
[UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance).

Run these commands from the repository root with Python 3.12:

```sh
python -m pip install -r requirements.txt
python eda.py
python -m unittest -v test_eda
python -m flake8 data_processing.py eda.py test_eda.py
```

## Files

- `data_processing.py` loads, cleans, validates, and summarizes the data.
- `eda.py` runs the three research-question comparisons, creates plots and
  tables, and performs the supplemental correlation and regression analyses.
- `test_eda.py` checks data processing, rank correlation, and full-run output.
- `student-mat.csv` is the included UCI mathematics dataset.
- `test_students.csv` is the small fixture used to check summary calculations.

## Outputs

The script writes the basic EDA tables and plots to the repository root.
The three report figures and their underlying tables are written as PNG
and CSV files with these names:

- `q1_absences`
- `q2_mother_education`
- `q3_previous_failures`

Rank correlations, confidence intervals, regression tables, and diagnostics
are written to `results/`.
