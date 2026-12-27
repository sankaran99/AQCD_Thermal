# Supplementary Software S2: second implementation

Independent recomputation of the forecasts, plant simulation and replay, with
matched controls for the change target and repeated random seeds.

Requirements: Python 3, numpy, pandas 3.0.5, scikit-learn 1.9.1, LightGBM 4.7.0,
XGBoost 3.5.0, scipy, pyarrow.

## Data (not redistributed)

`data/`:

* `cw.csv`: BDG2 data/meters/cleaned/chilledwater\_cleaned.csv
* `w.csv`: BDG2 data/weather/weather.csv
* `meta.csv`: BDG2 data/metadata/metadata.csv
* `E.mo`: Modelica Buildings Library, Fluid/Chillers/Data/ElectricEIR.mo

## Run from `scripts/`, in this order

1. `python plant.py`: Tables 10, 13, 14 and B.1
2. `python run\_forecasts.py`: all offices with readings
3. `python eight\_offices.py`: check of Tables 4 and 5
4. `python archive\_summary.py`: Section 3.8 and Table A.3
5. `python replay.py`: check of Tables 8 and 12
6. `python run\_seeds.py`, then `python seed\_summary.py`: Tables A.3 and A.4

## Result files in `res/`

* `office\_errors.csv`: one row per office. `out` is the percentage of test hours
outside the training range. Model columns are nMAE (%); `MAE\_` columns are kWh.
* `seed\_errors.csv`: office, original-eight flag, model, seed, nMAE (%).
* `seed\_replay\_totals.csv`: model, reserve, seed, electricity (MWh), unmet
cooling (MWh), staging changes.

Model names: `dGBM`, `dAQTR`, `dFourier`, `dShuf` and `dRidge` predict the hourly
change. The main fits use random seed 42.

