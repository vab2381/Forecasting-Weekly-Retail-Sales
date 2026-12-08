"""
DAG для batch-инференса продаж проекта "Прилавок".

Пайплайн:
1. Загружает исторические sales и будущий plan из Postgres.
2. Собирает общую таблицу inference_data_temp.
3. Выполняет предобработку признаков через preprocessing.py.
4. Загружает модель CatBoost и JSON-контракт модели из S3.
5. Выполняет batch-predict.
6. Записывает результат в таблицу predictions в Postgres.

Важно:
секреты не хранятся в коде. Для Postgres используется Airflow Connection,
для S3 используются Airflow Variables.
"""

from datetime import datetime, timedelta, timezone
import io
import json
import logging
import os
import pickle

import boto3
import numpy as np
import pandas as pd
from airflow import DAG
from airflow.models import Variable
from airflow.operators.python import PythonOperator
from catboost import CatBoostRegressor
from psycopg2.extras import execute_values

try:
    from airflow.providers.postgres.hooks.postgres import PostgresHook
except ImportError:
    from airflow.hooks.postgres_hook import PostgresHook

from preprocessing import (
    preprocess_data,
    prepare_plan_features_after_preprocessing
)


# ========== Конфигурация ==========

POSTGRES_CONN_ID = 'postgres_sales_db'

TEMP_MODEL_PATH = '/tmp/catboost_sales_model.pkl'
TEMP_METADATA_PATH = '/tmp/catboost_model_metadata.json'

logger = logging.getLogger(__name__)


# ========== Вспомогательные функции ==========

def get_s3_config():
    """
    Читает настройки S3 во время выполнения задачи.

    Не вызываем Variable.get на уровне модуля, чтобы scheduler Airflow
    не обращался к БД Variables при каждом парсинге DAG.
    """
    return {
        'bucket': Variable.get('s3_bucket_name'),
        'access_key': Variable.get('s3_access_key'),
        'secret_key': Variable.get('s3_secret_key'),
        'endpoint_url': Variable.get(
            's3_endpoint_url',
            default_var='https://storage.yandexcloud.net'
        ),
        'model_key': Variable.get('s3_model_key'),
        'metadata_key': Variable.get('s3_metadata_key')
    }


def get_s3_client(s3_config=None):
    """
    Создаёт клиент S3.

    Ключи берём из Airflow Variables.
    """
    if s3_config is None:
        s3_config = get_s3_config()

    return boto3.client(
        's3',
        endpoint_url=s3_config['endpoint_url'],
        aws_access_key_id=s3_config['access_key'],
        aws_secret_access_key=s3_config['secret_key'],
        region_name='ru-central1'
    )


def load_model_metadata_from_s3():
    """
    Загружает JSON-контракт модели из S3.

    В контракте ожидаются:
    - feature_columns;
    - cat_features;
    - target_column;
    - параметры и метрики модели.
    """
    s3_config = get_s3_config()
    s3_client = get_s3_client(s3_config)

    metadata_obj = s3_client.get_object(
        Bucket=s3_config['bucket'],
        Key=s3_config['metadata_key']
    )

    metadata = json.loads(
        metadata_obj['Body'].read().decode('utf-8')
    )

    if 'feature_columns' not in metadata:
        raise ValueError('В metadata отсутствует ключ feature_columns.')

    if 'cat_features' not in metadata:
        raise ValueError('В metadata отсутствует ключ cat_features.')

    return metadata


def read_json_from_xcom(json_data):
    """
    Читает DataFrame из JSON-строки, переданной через XCom.
    """
    return pd.read_json(
        io.StringIO(json_data),
        orient='split'
    )


# ========== Задачи DAG ==========

def load_data_from_postgres(**context):
    """
    Загружает данные для инференса из Postgres.

    Создаёт таблицу inference_data_temp, в которой объединены:
    - исторические продажи из sales;
    - будущие строки из plan;
    - внешние признаки из features;
    - признаки дарксторов из stores.

    Большой датафрейм через XCom не передаём.
    Через XCom передаём только первую дату plan.
    """
    hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)

    first_plan_date = hook.get_first(
        """
        SELECT MIN(date)::date
        FROM plan;
        """
    )[0]

    if first_plan_date is None:
        raise ValueError('Таблица plan пустая: первая дата плана не найдена.')

    create_temp_table_sql = """
    DROP TABLE IF EXISTS inference_data_temp;

    CREATE TABLE inference_data_temp AS

    SELECT
        s.store,
        s.dept,
        s.date::date AS date,
        s.weekly_sales::double precision AS weekly_sales,
        s.is_holiday,
        f.temperature,
        f.fuel_price,
        f.factor1,
        f.factor2,
        f.factor3,
        f.factor4,
        f.factor5,
        f.cpi,
        f.unemployment,
        st.type,
        st.size
    FROM sales AS s
    LEFT JOIN features AS f
        ON s.store = f.store
        AND s.dept = f.dept
        AND s.date = f.date
    LEFT JOIN stores AS st
        ON s.store = st.store

    UNION ALL

    SELECT
        p.store,
        p.dept,
        p.date::date AS date,
        NULL::double precision AS weekly_sales,
        p.is_holiday,
        f.temperature,
        f.fuel_price,
        f.factor1,
        f.factor2,
        f.factor3,
        f.factor4,
        f.factor5,
        f.cpi,
        f.unemployment,
        st.type,
        st.size
    FROM plan AS p
    LEFT JOIN features AS f
        ON p.store = f.store
        AND p.dept = f.dept
        AND p.date = f.date
    LEFT JOIN stores AS st
        ON p.store = st.store;
    """

    hook.run(create_temp_table_sql)

    table_info = hook.get_first(
        """
        SELECT
            COUNT(*) AS row_count,
            MIN(date)::date AS min_date,
            MAX(date)::date AS max_date
        FROM inference_data_temp;
        """
    )

    logger.info(
        'inference_data_temp создана. Строк: %s, min_date: %s, max_date: %s',
        table_info[0],
        table_info[1],
        table_info[2]
    )

    context['ti'].xcom_push(
        key='first_plan_date',
        value=str(first_plan_date)
    )


def preprocess_features(**context):
    """
    Выполняет предобработку признаков для строк plan.

    Порядок:
    1. Забираем первую дату plan из XCom.
    2. Читаем inference_data_temp из Postgres.
    3. Применяем preprocess_data ко всей таблице sales + plan.
    4. Оставляем только строки plan.
    5. Удаляем weekly_sales.
    6. Заполняем недоступные лаги нулями.
    7. Пересчитываем rolling.
    8. Удаляем технические лаги.
    9. Отбираем только колонки из JSON-контракта модели.
    10. Передаём подготовленный датафрейм через XCom.
    11. Удаляем временную таблицу.
    """
    ti = context['ti']

    first_plan_date = ti.xcom_pull(
        key='first_plan_date',
        task_ids='load_data'
    )

    if first_plan_date is None:
        raise ValueError('Не удалось получить first_plan_date из XCom.')

    first_plan_date = pd.to_datetime(first_plan_date)

    hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)

    df = hook.get_pandas_df(
        """
        SELECT *
        FROM inference_data_temp
        ORDER BY store, dept, date;
        """
    )

    logger.info('Данные из inference_data_temp считаны. Размер: %s', df.shape)

    df = preprocess_data(df)

    plan_df = df[df['date'] >= first_plan_date].copy()

    logger.info(
        'После отбора строк plan размер plan_df: %s',
        plan_df.shape
    )

    if 'weekly_sales' in plan_df.columns:
        plan_df = plan_df.drop(columns=['weekly_sales'])

    plan_df = prepare_plan_features_after_preprocessing(plan_df)

    metadata = load_model_metadata_from_s3()
    feature_columns = metadata['feature_columns']

    missing_feature_cols = [
        col for col in feature_columns
        if col not in plan_df.columns
    ]

    if len(missing_feature_cols) > 0:
        raise ValueError(
            'После предобработки отсутствуют признаки модели: '
            + ', '.join(missing_feature_cols)
        )

    rows_before_dropna = len(plan_df)

    plan_df = plan_df.dropna(subset=feature_columns)

    rows_after_dropna = len(plan_df)

    logger.info(
        'Удалено строк plan из-за NaN в модельных признаках: %s',
        rows_before_dropna - rows_after_dropna
    )

    if rows_after_dropna == 0:
        raise ValueError(
            'После предобработки и удаления NaN не осталось строк для инференса.'
        )

    output_columns = ['store', 'dept', 'date']

    for col in feature_columns:
        if col not in output_columns:
            output_columns.append(col)

    plan_df = plan_df[output_columns].copy()

    logger.info(
        'Финальный датафрейм для инференса. Размер: %s',
        plan_df.shape
    )

    ti.xcom_push(
        key='inference_df_json',
        value=plan_df.to_json(
            orient='split',
            date_format='iso'
        )
    )

    hook.run('DROP TABLE IF EXISTS inference_data_temp;')

    logger.info('Временная таблица inference_data_temp удалена.')


def load_model_from_s3(**context):
    """
    Загружает модель CatBoost и JSON-контракт модели из S3.

    Модель сохраняется во временный файл.
    Путь к модели и metadata передаются через XCom.
    """
    s3_config = get_s3_config()
    s3_client = get_s3_client(s3_config)

    s3_client.download_file(
        Bucket=s3_config['bucket'],
        Key=s3_config['model_key'],
        Filename=TEMP_MODEL_PATH
    )

    s3_client.download_file(
        Bucket=s3_config['bucket'],
        Key=s3_config['metadata_key'],
        Filename=TEMP_METADATA_PATH
    )

    logger.info(
        'Модель загружена из S3: s3://%s/%s',
        s3_config['bucket'],
        s3_config['model_key']
    )

    logger.info(
        'Metadata загружена из S3: s3://%s/%s',
        s3_config['bucket'],
        s3_config['metadata_key']
    )

    context['ti'].xcom_push(
        key='model_path',
        value=TEMP_MODEL_PATH
    )

    context['ti'].xcom_push(
        key='metadata_path',
        value=TEMP_METADATA_PATH
    )


def run_batch_inference(**context):
    """
    Выполняет batch-инференс.

    На вход:
    - подготовленный датафрейм из XCom;
    - путь к pickle-модели;
    - путь к JSON-контракту модели.

    На выход:
    - датафрейм с прогнозами через XCom.
    """
    ti = context['ti']

    inference_df_json = ti.xcom_pull(
        key='inference_df_json',
        task_ids='preprocess_features'
    )

    model_path = ti.xcom_pull(
        key='model_path',
        task_ids='load_model'
    )

    metadata_path = ti.xcom_pull(
        key='metadata_path',
        task_ids='load_model'
    )

    if inference_df_json is None:
        raise ValueError('Не удалось получить inference_df_json из XCom.')

    if model_path is None:
        raise ValueError('Не удалось получить model_path из XCom.')

    if metadata_path is None:
        raise ValueError('Не удалось получить metadata_path из XCom.')

    inference_df = read_json_from_xcom(inference_df_json)

    inference_df['date'] = pd.to_datetime(inference_df['date'])

    with open(metadata_path, 'r', encoding='utf-8') as metadata_file:
        metadata = json.load(metadata_file)

    feature_columns = metadata['feature_columns']

    missing_feature_cols = [
        col for col in feature_columns
        if col not in inference_df.columns
    ]

    if len(missing_feature_cols) > 0:
        raise ValueError(
            'В датафрейме для инференса отсутствуют признаки модели: '
            + ', '.join(missing_feature_cols)
        )

    with open(model_path, 'rb') as model_file:
        model = pickle.load(model_file)

    if isinstance(model, dict) and 'model' in model:
        model = model['model']

    X_inference = inference_df[feature_columns].copy()

    predictions = model.predict(X_inference)

    predictions = np.where(predictions < 0, 0, predictions)

    result_df = inference_df[['store', 'dept', 'date']].copy()
    result_df['predicted_weekly_sales'] = predictions
    result_df['prediction_timestamp'] = datetime.now(timezone.utc).replace(
        tzinfo=None
    )

    logger.info(
        'Batch-инференс завершён. Количество прогнозов: %s',
        len(result_df)
    )

    logger.info(
        'Первые строки результата:\n%s',
        result_df.head()
    )

    ti.xcom_push(
        key='predictions_df_json',
        value=result_df.to_json(
            orient='split',
            date_format='iso'
        )
    )


def save_predictions_to_postgres(**context):
    """
    Сохраняет прогнозы в таблицу predictions в Postgres.
    """
    ti = context['ti']

    predictions_df_json = ti.xcom_pull(
        key='predictions_df_json',
        task_ids='run_inference'
    )

    if predictions_df_json is None:
        raise ValueError('Не удалось получить predictions_df_json из XCom.')

    predictions_df = read_json_from_xcom(predictions_df_json)

    predictions_df['date'] = pd.to_datetime(predictions_df['date']).dt.date
    predictions_df['prediction_timestamp'] = pd.to_datetime(
        predictions_df['prediction_timestamp']
    )

    hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)

    create_predictions_table_sql = """
    DROP TABLE IF EXISTS predictions;

    CREATE TABLE predictions (
        store INT,
        dept INT,
        date DATE,
        predicted_weekly_sales DOUBLE PRECISION,
        prediction_timestamp TIMESTAMP
    );
    """

    hook.run(create_predictions_table_sql)

    insert_sql = """
    INSERT INTO predictions (
        store,
        dept,
        date,
        predicted_weekly_sales,
        prediction_timestamp
    )
    VALUES %s;
    """

    rows = list(
        predictions_df[
            [
                'store',
                'dept',
                'date',
                'predicted_weekly_sales',
                'prediction_timestamp'
            ]
        ].itertuples(index=False, name=None)
    )

    conn = hook.get_conn()

    try:
        with conn.cursor() as cursor:
            execute_values(cursor, insert_sql, rows)
        conn.commit()
    finally:
        conn.close()

    result_count = hook.get_first(
        """
        SELECT COUNT(*)
        FROM predictions;
        """
    )[0]

    result_head = hook.get_records(
        """
        SELECT
            store,
            dept,
            date,
            predicted_weekly_sales,
            prediction_timestamp
        FROM predictions
        ORDER BY store, dept, date
        LIMIT 5;
        """
    )

    logger.info('Таблица predictions создана. Количество строк: %s', result_count)
    logger.info('Первые 5 строк predictions: %s', result_head)


# ========== Определение DAG ==========

default_args = {
    'owner': 'forecasting',
    'depends_on_past': False,
    'email': [],
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=1),
}


dag = DAG(
    dag_id='sales_prediction_batch_inference',
    default_args=default_args,
    description='Batch-инференс прогнозирования продаж для Прилавка',
    schedule_interval='0 20 * * 0',
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=['sales', 'ml', 'batch-inference', 'production'],
)


task_load_data = PythonOperator(
    task_id='load_data',
    python_callable=load_data_from_postgres,
    provide_context=True,
    dag=dag,
)


task_preprocess = PythonOperator(
    task_id='preprocess_features',
    python_callable=preprocess_features,
    provide_context=True,
    dag=dag,
)


task_load_model = PythonOperator(
    task_id='load_model',
    python_callable=load_model_from_s3,
    provide_context=True,
    dag=dag,
)


task_inference = PythonOperator(
    task_id='run_inference',
    python_callable=run_batch_inference,
    provide_context=True,
    dag=dag,
)


task_save_predictions = PythonOperator(
    task_id='save_predictions',
    python_callable=save_predictions_to_postgres,
    provide_context=True,
    dag=dag,
)


task_load_data >> task_preprocess
task_load_model >> task_inference
task_preprocess >> task_inference >> task_save_predictions
