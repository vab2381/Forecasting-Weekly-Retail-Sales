# Retail Sales Forecasting Pipeline

[Русская версия](README_RU.md) · [Russian notebook](notebooks/retail_sales_forecasting_pipeline_RU.ipynb) · [English notebook](notebooks/retail_sales_forecasting_pipeline_EN.ipynb)

## Business objective

The project forecasts weekly sales by dark store and department for inventory planning. CatBoost uses the history available at forecast time and is compared with a prior-week sales baseline. A feature specification documents the inputs for batch scoring.

## Forecasting task

The regression target is weekly sales by dark store and department. MAE and RMSE on chronological validation compare the model with a previous-week baseline.

## Data and evaluation design

Each observation is a week, dark store, and department. The source includes sales and store and calendar attributes. Preparation checks negative sales, exceptional spikes, and date coverage. Features include prior-week sales, rolling averages, and store or department aggregates. Training uses observations through August 2025. Early records without enough lag history are excluded. The following two months form the chronological validation period.

## Experiments and implementation

1. **Previous-week baseline.** Last week's sales provide a transparent comparison for measuring the contribution of engineered features.
2. **Feature stability.** PSI is used to compare training and validation distributions. Calendar features are diagnosed separately because a two-month autumn validation set naturally differs from training data spanning several years.
3. **Two CatBoost feature sets.** A stable subset is compared with an extended set including calendar variables. The latter improves validation results. Prior-week sales and short-term rolling averages lead the recorded importance results.
4. **Batch handoff.** The model contract records feature order, categorical fields, parameters, and metrics. Companion files describe how the workflow retrieves the artifact from S3, prepares features, and scores batches in Airflow.

## Validation results

On **September–October 2025**, the extended model with calendar features performed best. Relative to the previous-week benchmark, it reduced MAE by **18.3%** and RMSE by **26.3%**.

| CatBoost feature set | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Stable features only | 1,648.80 | 3,251.92 | 0.9784 |
| With calendar features | **1,317.93** | **2,723.59** | **0.9848** |

The notebooks include saved aggregate results from the original runs. Source records and private environment details are omitted.

![Feature importance in the selected sales model](results.png)

## Interpretation

The result covers one chronological validation window. Additional periods are needed to establish performance during peaks. Batch operation also depends on calculating lags and ordering columns consistently with training. Source data, model binaries, and access settings are excluded. Portfolio preparation did not exercise the production batch environment.

**Tools.** pandas, CatBoost, Airflow, boto3, and S3.

## Batch inference

The training notebook produces a CatBoost model and a JSON feature contract. The DAG retrieves both from S3 using the `s3_model_key` and `s3_metadata_key` variables. The Airflow connection `postgres_sales_db` provides historical data and writes the forecasts to `predictions`. The preprocessing module builds the features before the DAG aligns their types and order with the training contract.

## Project materials

- [Analysis notebook](notebooks/retail_sales_forecasting_pipeline_EN.ipynb)
- [dags/batch_inference_dag.py](dags/batch_inference_dag.py)
- [dags/preprocessing.py](dags/preprocessing.py)
