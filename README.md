# Race and ethnicity in a model of neonatal death: analysis code

Code for the study "Omitting Maternal and Paternal Race and Ethnicity From a Model of Neonatal Death: Sensitivity at Fixed Alert Capacity and Calibration by Group, United States Birth Cohorts 2016-2023".

No data are included. The code reads the public-use Linked Birth/Infant Death files of the National Center for Health Statistics (NCHS), available at <https://www.cdc.gov/nchs/data_access/vitalstatsonline.htm>.

## Setup

Python 3.12.

```bash
pip install -r requirements.txt
```

Download the cohort linked files for 2016-2023 and unzip them under `data/raw/`, one folder per cohort (`2017PE2016CO` to `2024PE2023CO`), each holding the denominator file and the two numerator files. The exact denominator file names expected are listed at the top of `src/01_build_birth_table.py`.

## Run order

| Step | Command | Content |
|---|---|---|
| 1 | `python src/01_build_birth_table.py` | One table per birth cohort, with death information |
| 2 | `python src/02_predictor_list.py` | Predictor list |
| 3 | `python src/03_validity_development.py` | Validity of candidate predictors (2016-2017) |
| 4 | `python src/05_numeric_audit.py` | Audit of numeric predictors (2016-2017) |
| 5 | `python src/12_selection_glum.py` | Elastic Net variable selection (2016) |
| 6 | `python src/06_train_development.py run` | Nine algorithms: fit 2016, validate 2017 |
| 7 | `python src/13_tune_lightgbm.py draw`, then `run` | Hyperparameter search |
| 8 | `python src/14_final_evaluation.py levels`, `rehearse`, `freeze`, `check` | Refit 2016-2017, calibrate 2018, freeze |
| 9 | `python src/14_final_evaluation.py test` | Evaluation in 2019-2023 (see below) |
| 10 | `python src/15_exploratory_ga.py` | Exploratory analysis by gestational age and birth weight |
| 11 | `python src/16_sensitivity.py reuse`, `all_births`, `refit` | Sensitivity analyses |
| 12 | `python src/17_shap.py` | SHAP values |
| 13 | `python src/07_flow_and_characteristics.py` | Cohort flow and group characteristics |
| 14 | `python src/08_make_tables.py`, `18_results_tables_figures.py`, `21_figures.py` | Tables and figures, written to `results/` |

The test step runs only if the empty file `outputs/UNLOCK_TEST` exists and refuses to run again once its results are saved. This reflects the design of the study, in which the frozen models were evaluated once in the test cohorts.

## Layout

- `src/`: analysis scripts
- `config/`: record layouts of the NCHS files (from the user guides) and validity codes of the variables
- `data/`, `outputs/`, `results/`: created locally and not versioned

Running the full pipeline requires processing about 30 million records.
