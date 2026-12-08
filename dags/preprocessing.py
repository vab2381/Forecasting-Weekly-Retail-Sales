"""
Модуль предобработки данных для batch-инференса проекта "Прилавок".

Логика соответствует исследовательской части проекта:
1. Приведение названий колонок к единому стилю.
2. Обработка отрицательных продаж.
3. Заполнение пропусков во внешних факторах.
4. Создание календарных признаков.
5. Создание исторических агрегатов без утечки.
6. Создание date-aware лагов.
7. Создание rolling-признаков.

Важная особенность для инференса:
в объединённом датасете есть исторические строки sales и будущие строки plan.
Для строк plan weekly_sales отсутствует, поэтому все исторические признаки
должны рассчитываться только по строкам, где weekly_sales известен.
"""

import logging

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


FACTOR_COLS = [
    'factor1',
    'factor2',
    'factor3',
    'factor4',
    'factor5'
]

MODEL_LAGS = [1, 2, 4]
ROLLING_WINDOWS = [4, 8, 12]
MAX_ROLLING_WINDOW = max(ROLLING_WINDOWS)
ALL_LAGS_FOR_ROLLING = list(range(1, MAX_ROLLING_WINDOW + 1))


def normalize_columns(df):
    """
    Приводит названия колонок к стилю, который использовался в тетрадке.

    В исходной базе названия могут отличаться:
    - Weekly_Sales / weekly_sales
    - IsHoliday / isholiday / is_holiday
    - MarkDown1 / markdown1 / factor1

    Внутри проекта используем единый стиль:
    store, dept, date, weekly_sales, is_holiday, factor1...factor5.
    """
    df = df.copy()

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
    )

    rename_map = {
        'weekly_sales': 'weekly_sales',
        'isholiday': 'is_holiday',
        'is_holiday': 'is_holiday',
        'markdown1': 'factor1',
        'markdown2': 'factor2',
        'markdown3': 'factor3',
        'markdown4': 'factor4',
        'markdown5': 'factor5'
    }

    df = df.rename(columns=rename_map)

    return df


def create_temporal_features(df):
    """
    Создаёт календарные признаки из даты.

    dayofweek не создаём, потому что в исследовательской части
    мы отказались от него: данные недельные, день недели не несёт
    полезной вариативности.
    """
    df = df.copy()

    df['date'] = pd.to_datetime(df['date'])

    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['weekofyear'] = df['date'].dt.isocalendar().week.astype(int)

    return df


def create_avg_sales_feature(df):
    """
    Создаёт средние прошлые продажи по паре store + dept.

    Для строк plan weekly_sales = NaN.
    expanding().mean() игнорирует NaN, поэтому для будущих недель
    среднее остаётся рассчитанным по последней доступной истории.

    shift(1) нужен, чтобы не использовать продажи текущей недели
    при создании признака для этой же недели.
    """
    df = df.copy()
    df = df.sort_values(['store', 'dept', 'date'])

    df['avg_sales_before'] = (
        df
        .groupby(['store', 'dept'])['weekly_sales']
        .transform(lambda x: x.expanding().mean().shift(1))
    )

    return df


def _merge_history_stats_asof(df, stats, entity_col, feature_cols):
    """
    Вспомогательная функция для безопасного присоединения исторических статистик.

    Для каждой строки df берём последнее известное значение статистики
    по той же сущности entity_col, но строго до текущей даты.

    allow_exact_matches=False защищает от утечки:
    строка с датой D не может использовать продажи за дату D.
    """
    df = df.copy()

    left = df[[entity_col, 'date']].copy()
    left['_row_id'] = np.arange(len(left))

    result_parts = []

    for entity_value, left_group in left.groupby(entity_col, sort=False):
        left_group = left_group.sort_values('date')

        right_group = (
            stats[stats[entity_col] == entity_value]
            [['date'] + feature_cols]
            .sort_values('date')
        )

        if right_group.empty:
            merged_group = left_group.copy()

            for col in feature_cols:
                merged_group[col] = np.nan
        else:
            merged_group = pd.merge_asof(
                left_group,
                right_group,
                on='date',
                direction='backward',
                allow_exact_matches=False
            )

        result_parts.append(merged_group)

    merged = (
        pd.concat(result_parts, ignore_index=True)
        .sort_values('_row_id')
    )

    for col in feature_cols:
        df[col] = merged[col].values

    return df


def create_entity_sales_aggregates(df):
    """
    Создаёт исторические агрегаты продаж по даркстору и отделу.

    Признаки:
    - store_sales_mean_before
    - store_sales_median_before
    - dept_sales_mean_before
    - dept_sales_median_before

    Важно:
    будущие строки plan имеют weekly_sales = NaN.
    Поэтому для расчёта агрегатов используем только строки,
    где weekly_sales известен.

    Это защищает от ситуации, когда groupby(...).sum() превращает
    будущие NaN-продажи в искусственные нули и искажает историю.

    В исследовательской тетрадке для исторических строк использовался
    expanding().shift(1). Здесь та же защита от утечки реализована через
    merge_asof(..., allow_exact_matches=False), чтобы для будущих дат plan
    переносить последнее доступное значение исторической статистики.
    """
    df = df.copy()

    history = df[df['weekly_sales'].notna()].copy()

    entities = {
        'store': 'store_sales',
        'dept': 'dept_sales'
    }

    for entity_col, prefix in entities.items():
        mean_col = f'{prefix}_mean_before'
        median_col = f'{prefix}_median_before'
        feature_cols = [mean_col, median_col]

        if history.empty:
            for col in feature_cols:
                df[col] = np.nan

            continue

        entity_week_sales = (
            history
            .groupby([entity_col, 'date'], as_index=False)['weekly_sales']
            .sum()
            .sort_values([entity_col, 'date'])
        )

        entity_week_sales[mean_col] = (
            entity_week_sales
            .groupby(entity_col)['weekly_sales']
            .transform(lambda x: x.expanding().mean())
        )

        entity_week_sales[median_col] = (
            entity_week_sales
            .groupby(entity_col)['weekly_sales']
            .transform(lambda x: x.expanding().median())
        )

        stats = entity_week_sales[[entity_col, 'date'] + feature_cols].copy()

        df = _merge_history_stats_asof(
            df=df,
            stats=stats,
            entity_col=entity_col,
            feature_cols=feature_cols
        )

    return df


def create_lag_features(df, lags=None):
    """
    Создаёт date-aware лаги продаж.

    Не используем простой groupby(...).shift(), потому что в тетрадке
    были обнаружены внутренние разрывы недель внутри пар store + dept.

    Лаги строятся только по строкам с известными продажами.
    Будущие строки plan не используются как источник лагов,
    потому что weekly_sales в них неизвестен.

    Пример:
    если продажи были на дату 2025-10-26, то для лага 1 неделя
    это значение станет признаком для даты 2025-11-02.
    """
    df = df.copy()

    if lags is None:
        lags = ALL_LAGS_FOR_ROLLING

    history = (
        df[df['weekly_sales'].notna()]
        [['store', 'dept', 'date', 'weekly_sales']]
        .copy()
    )

    history = history.drop_duplicates(
        subset=['store', 'dept', 'date'],
        keep='last'
    )

    for lag in lags:
        lag_data = history.copy()

        lag_data['date'] = lag_data['date'] + pd.Timedelta(weeks=lag)

        lag_data = lag_data.rename(
            columns={'weekly_sales': f'sales_{lag}week_ago'}
        )

        df = df.merge(
            lag_data,
            on=['store', 'dept', 'date'],
            how='left',
            validate='many_to_one'
        )

    return df


def create_rolling_features(df):
    """
    Создаёт rolling-признаки на основе date-aware лагов.

    rolling_mean_4weeks использует sales_1week_ago ... sales_4week_ago.
    rolling_mean_8weeks использует sales_1week_ago ... sales_8week_ago.
    rolling_mean_12weeks использует sales_1week_ago ... sales_12week_ago.

    skipna=False:
    если не хватает полной истории, rolling становится NaN.
    В DAG для строк plan мы отдельно заполним недоступные лаги нулями
    и пересчитаем rolling уже после этого.
    """
    df = df.copy()

    for window in ROLLING_WINDOWS:
        lag_cols = [
            f'sales_{lag}week_ago'
            for lag in range(1, window + 1)
        ]

        missing_lag_cols = [
            col for col in lag_cols
            if col not in df.columns
        ]

        if len(missing_lag_cols) > 0:
            raise ValueError(
                'Для расчёта rolling отсутствуют лаговые колонки: '
                + ', '.join(missing_lag_cols)
            )

        df[f'rolling_mean_{window}weeks'] = df[lag_cols].mean(
            axis=1,
            skipna=False
        )

    return df


def get_technical_lag_cols():
    """
    Возвращает технические лаги, которые нужны только для расчёта rolling.

    В модели остаются только лаги 1, 2 и 4 недели.
    Остальные лаги нужны временно и должны быть удалены перед predict.
    """
    technical_lag_cols = [
        f'sales_{lag}week_ago'
        for lag in ALL_LAGS_FOR_ROLLING
        if lag not in MODEL_LAGS
    ]

    return technical_lag_cols


def fill_missing_lags_with_zero(df):
    """
    Заполняет отсутствующие лаги нулями.

    Эта функция нужна для строк plan в DAG:
    для дальних будущих недель часть лагов не может быть рассчитана
    из исторических продаж, поэтому по учебному ТЗ эти значения
    заполняются нулями.
    """
    df = df.copy()

    lag_cols = [
        f'sales_{lag}week_ago'
        for lag in ALL_LAGS_FOR_ROLLING
    ]

    for col in lag_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    return df


def drop_technical_lag_cols(df):
    """
    Удаляет технические лаги, не входящие в финальный набор признаков модели.
    """
    df = df.copy()

    technical_lag_cols = [
        col for col in get_technical_lag_cols()
        if col in df.columns
    ]

    df = df.drop(columns=technical_lag_cols)

    return df


def prepare_plan_features_after_preprocessing(df):
    """
    Финальная обработка строк plan после preprocess_data.

    Порядок важен:
    1. Заполняем недоступные лаги нулями.
    2. Пересчитываем rolling-признаки уже после заполнения лагов.
    3. Удаляем технические лаги, которые не должны попасть в модель.

    Эту функцию нужно вызвать в DAG внутри preprocess_features
    уже после отбора строк plan.
    """
    df = df.copy()

    df = fill_missing_lags_with_zero(df)
    df = create_rolling_features(df)
    df = drop_technical_lag_cols(df)

    return df


def fill_raw_missing_values(df):
    """
    Заполняет пропуски в исходных признаках.

    В тетрадке factor1-factor5 заполнялись нулями:
    отсутствие значения трактуем как отсутствие промоактивности.

    Для остальных числовых исходных признаков, если пропуски появятся
    на инференсе, используем среднее значение по колонке.

    weekly_sales не заполняем:
    - в исторических строках это целевая переменная;
    - в строках plan она специально равна NaN.
    """
    df = df.copy()

    for col in FACTOR_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()

    cols_to_skip = ['weekly_sales']

    for col in numeric_cols:
        if col not in cols_to_skip and df[col].isna().sum() > 0:
            mean_value = df[col].mean()

            if pd.notna(mean_value):
                df[col] = df[col].fillna(mean_value)

    return df


def preprocess_data(df):
    """
    Полная предобработка данных.

    Функция применяется в DAG к объединённой таблице inference_data_temp,
    где есть:
    - исторические строки из sales с weekly_sales;
    - будущие строки из plan, где weekly_sales = NaN;
    - признаки из stores;
    - признаки из features.

    На выходе возвращается датафрейм с созданными признаками.

    Важно:
    технические лаги 3, 5, 6 ... 12 здесь НЕ удаляются.
    Они нужны в DAG, чтобы для строк plan заполнить недоступные лаги нулями
    и пересчитать rolling-признаки.
    """
    df = df.copy()

    logger.info('Начало предобработки данных. Размер входного df: %s', df.shape)

    df = normalize_columns(df)

    required_cols = ['store', 'dept', 'date']

    missing_required_cols = [
        col for col in required_cols
        if col not in df.columns
    ]

    if len(missing_required_cols) > 0:
        raise ValueError(
            'В данных отсутствуют обязательные колонки: '
            + ', '.join(missing_required_cols)
        )

    df['date'] = pd.to_datetime(df['date'])

    if 'weekly_sales' not in df.columns:
        df['weekly_sales'] = np.nan

    # Обрабатываем отрицательные продажи только там, где weekly_sales известен.
    df['weekly_sales'] = df['weekly_sales'].clip(lower=0)

    # Заполняем пропуски в исходных признаках.
    df = fill_raw_missing_values(df)

    # Сортировка важна для корректной работы исторических признаков.
    df = df.sort_values(['store', 'dept', 'date']).reset_index(drop=True)

    # Календарные признаки.
    df = create_temporal_features(df)

    # Исторические признаки без утечки.
    df = create_avg_sales_feature(df)
    df = create_entity_sales_aggregates(df)

    # Для rolling нужны лаги с 1 по 12 неделю.
    df = create_lag_features(df, lags=ALL_LAGS_FOR_ROLLING)

    # Первичный расчёт rolling.
    # Для строк plan часть rolling может быть NaN.
    # Финальный пересчёт для plan выполняется в DAG после заполнения лагов.
    df = create_rolling_features(df)

    logger.info('Предобработка завершена. Размер выходного df: %s', df.shape)

    return df

