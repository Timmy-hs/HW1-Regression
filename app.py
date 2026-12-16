import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from matplotlib.ticker import StrMethodFormatter

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title='Оценка стоимости автомобиля',
    page_icon='🚗',
    layout='wide'
)

@st.cache_resource
def load_model():
    with open(BASE_DIR / 'model.pickle', 'rb') as file:
        return pickle.load(file)

@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / 'eda_data.csv')

model = load_model()
df = load_data()

st.title('🚗 Прогнозирование стоимости автомобилей')

st.markdown(
    'Приложение для оценки стоимости автомобиля '
    'с помощью обученной Ridge-регрессии.'
)

tab1, tab2, tab3 = st.tabs([
    'Анализ данных',
    'Прогноз стоимости',
    'Коэффициенты модели'
])

# Вкладка 1. EDA

with tab1:
    st.header('Разведочный анализ данных')

    col1, col2, col3 = st.columns(3)

    col1.metric('Количество автомобилей', len(df))
    col2.metric('Средняя стоимость',
                f"{df['selling_price'].mean():,.0f}")
    col3.metric('Медианная стоимость',
                f"{df['selling_price'].median():,.0f}")

    st.subheader('Распределение стоимости автомобилей')

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(df['selling_price'], bins=50, ax=ax)

    ax.set_xlabel('Стоимость автомобиля')
    ax.set_ylabel('Количество автомобилей')
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))

    plt.xticks(rotation=30)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader('Корреляция числовых признаков')

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(
        df.select_dtypes(include=np.number).corr(),
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        ax=ax
    )
    st.pyplot(fig)
    plt.close(fig)

    st.subheader('Стоимость и тип коробки передач')

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.boxplot(
        data=df[df['selling_price'] > 0],
        x='transmission',
        y='selling_price',
        ax=ax
    )

    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))

    ax.set_xlabel('Тип коробки передач')
    ax.set_ylabel('Стоимость автомобиля')

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
       'Используется логарифмический масштаб стоимости '
      'для более наглядного сравнения распределений.'
    )

    st.subheader('Зависимость стоимости от мощности двигателя')

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.regplot(
        data=df,
        x='max_power',
        y='selling_price',
        scatter_kws={'alpha': 0.3, 's': 20},
        line_kws={'color': 'red'},
        ax=ax
    )

    ax.set_xlabel('Мощность двигателя, л.с.')
    ax.set_ylabel('Стоимость автомобиля')

    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    corr = df['max_power'].corr(df['selling_price'])

    st.caption(
        f'Коэффициент корреляции Пирсона: {corr:.3f}. '
        'Наблюдается положительная линейная связь '
        'между мощностью двигателя и стоимостью автомобиля.'
    )

# Вкладка 2. Прогноз стоимости

with tab2:
    st.header('Оценка стоимости автомобиля')

    col1, col2 = st.columns(2)

    with col1:
        year = st.number_input(
            'Год выпуска',
            min_value=int(df['year'].min()),
            max_value=int(df['year'].max()),
            value=int(df['year'].median())
        )

        km_driven = st.number_input(
            'Пробег, км',
            min_value=0,
            value=50000
        )

        mileage = st.number_input(
            'Экономичность топлива',
            min_value=0.0,
            value=20.0
        )

        engine = st.number_input(
            'Объём двигателя, см³',
            min_value=1,
            value=1500
        )

        max_power = st.number_input(
            'Мощность двигателя, л.с.',
            min_value=0.0,
            value=100.0
        )

    with col2:
        fuel = st.selectbox(
            'Тип топлива',
            sorted(df['fuel'].unique())
        )

        seller_type = st.selectbox(
            'Тип продавца',
            sorted(df['seller_type'].unique())
        )

        transmission = st.selectbox(
            'Коробка передач',
            sorted(df['transmission'].unique())
        )

        owner = st.selectbox(
            'Количество владельцев',
            sorted(df['owner'].unique())
        )

        seats = st.selectbox(
            'Количество мест',
            sorted(df['seats'].unique())
        )

    if st.button('Рассчитать стоимость', type='primary'):

        new_car = pd.DataFrame([{
            'year': year,
            'km_driven': km_driven,
            'fuel': fuel,
            'seller_type': seller_type,
            'transmission': transmission,
            'owner': owner,
            'mileage': mileage,
            'engine': engine,
            'max_power': max_power,
            'seats': seats
        }])

        new_car = new_car[model.feature_names_in_]

        prediction = model.predict(new_car)[0]

        st.success(
            f'Предсказанная стоимость: {prediction:,.2f}'
        )

        if prediction < 0:
            st.warning(
                'Модель предсказала отрицательную стоимость. '
                'Проверьте характеристики автомобиля.'
            )

        st.caption(
            'Прогноз является приблизительной оценкой '
            'и не гарантирует фактическую рыночную стоимость.'
        )

# Вкладка 3. Коэффициенты модели

with tab3:
    st.header('Коэффициенты Ridge-регрессии')

    feature_names = (
        model.named_steps['prep'].get_feature_names_out()
    )

    coefficients = model.named_steps['model'].coef_

    weights = pd.DataFrame({
        'Признак': feature_names,
        'Коэффициент': coefficients
    })

    weights = weights.sort_values('Коэффициент')

    fig, ax = plt.subplots(
        figsize=(10, max(6, len(weights) * 0.35))
    )

    colors = [
        'green' if x > 0 else 'red'
        for x in weights['Коэффициент']
    ]

    ax.barh(
        weights['Признак'],
        weights['Коэффициент'],
        color=colors
    )

    ax.axvline(0, color='black')
    ax.set_xlabel('Значение коэффициента')

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(weights, hide_index=True)

    st.info(
        'Положительные коэффициенты увеличивают прогноз, '
        'отрицательные — уменьшают при прочих равных. '
        'Числовые признаки стандартизированы, '
        'а категориальные закодированы методом One-Hot.'
    )

    st.subheader('Качество итоговой модели')

    col1, col2, col3 = st.columns(3)

    col1.metric('R² test', '0.6455')
    col2.metric('Business test', '24.8%')
    col3.metric('Alpha', '10')