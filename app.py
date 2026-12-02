from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

HERE = Path(__file__).parent  # папка, где лежит app.py
MODEL_PATH = HERE / "model.pickle"


@st.cache_resource  # прочитать файл один раз на весь сервер
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def clean(df, medians):
    """Как в заданиях 3–4: убираем единицы измерения и заполняем пропуски медианами train."""
    df = df.copy()
    for col in ["mileage", "engine", "max_power"]:
        number = df[col].astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False)
        df[col] = pd.to_numeric(number, errors="coerce")
    df = df.fillna(medians)
    df["seats"] = df["seats"].astype(int)
    return df


if not MODEL_PATH.exists():
    st.error("Нет файла model.pickle.")
    st.stop()

saved = load_model()
model = saved["model"]      # Pipeline: StandardScaler + OneHotEncoder + Ridge
medians = saved["medians"]  # медианы train
features = list(model.feature_names_in_)  # колонки, на которых модель училась

st.title("Сколько стоит подержанный автомобиль")
st.caption("Ridge-регрессия на числовых и категориальных признаках.")

# ---------- 1. EDA ----------
st.header("Данные")
train = clean(pd.read_csv(HERE / "data" / "cars_train.csv"), medians)

left, right = st.columns(2)
with left:
    fig, ax = plt.subplots()
    sns.histplot(train["selling_price"], bins=50, ax=ax)
    ax.set_title("Распределение цены")
    st.pyplot(fig)
with right:
    fig, ax = plt.subplots()
    sns.heatmap(train.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Корреляции")
    st.pyplot(fig)

feature = st.selectbox("Цена в зависимости от признака", ["max_power", "year", "engine", "km_driven", "mileage"])
fig, ax = plt.subplots(figsize=(8, 3))
ax.scatter(train[feature], train["selling_price"], s=5, alpha=0.3)
ax.set_xlabel(feature)
ax.set_ylabel("selling_price")
st.pyplot(fig)

# ---------- 2. Прогноз для одной машины ----------
st.header("Прогноз для одной машины")
with st.form("car"):
    left, right = st.columns(2)
    with left:
        year = st.number_input("Год выпуска", min_value=1980, max_value=2026, value=2015)
        km_driven = st.number_input("Пробег, км", min_value=0, max_value=3_000_000, value=60_000, step=1_000)
        mileage = st.number_input("Расход, км на литр", min_value=0.0, max_value=50.0, value=19.4)
        engine = st.number_input("Объём двигателя, см³", min_value=600, max_value=4000, value=1248)
        max_power = st.number_input("Мощность, л. с.", min_value=30.0, max_value=400.0, value=82.0)
    with right:
        fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
        seller_type = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
        transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
        owner = st.selectbox("Владелец", ["First Owner", "Second Owner", "Third Owner",
                                          "Fourth & Above Owner", "Test Drive Car"])
        seats = st.selectbox("Мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
    submitted = st.form_submit_button("Оценить")

if submitted:
    # Одна строка с теми же колонками, что X_train_cat в ноутбуке
    car = pd.DataFrame([{
        "year": year, "km_driven": km_driven, "fuel": fuel, "seller_type": seller_type,
        "transmission": transmission, "owner": owner, "mileage": mileage,
        "engine": engine, "max_power": max_power, "seats": seats,
    }])
    price = model.predict(car[features])[0]
    st.metric("Прогноз цены", f"{price:,.0f}".replace(",", " "))

# ---------- 3. Прогноз по файлу ----------
st.header("Прогноз по файлу")
uploaded = st.file_uploader("CSV в формате cars_test.csv", type="csv")  # пока файла нет – None
if uploaded is None:
    st.info("Загрузите CSV, например data/cars_test.csv из репозитория.")
else:
    batch = pd.read_csv(uploaded)
    missing = [column for column in features if column not in batch.columns]
    if missing:
        st.error(f"В файле нет колонок: {', '.join(missing)}")
    else:
        batch = clean(batch, medians)
        batch["predicted_price"] = model.predict(batch[features]).round()
        st.dataframe(batch, hide_index=True)
        st.download_button(
            "Скачать прогнозы",
            data=batch.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
            on_click="ignore",  # скачивание не перезапускает файл
        )

# ---------- 4. Веса модели ----------
st.header("Веса модели")
raw_names = model[0].get_feature_names_out()          # 'num__year', 'cat__fuel_Petrol', ...
names = [name.split("__")[1] for name in raw_names]   # убираем приставки num__ и cat__
weights = pd.Series(model[-1].coef_, index=names).sort_values()

fig, ax = plt.subplots(figsize=(7, 6))
weights.plot.barh(ax=ax)
ax.set_xlabel("Вес")
st.pyplot(fig)
st.caption("Числовые признаки стандартизированы: вес – изменение цены при росте признака на 1 std. "
           "Вес категории – разница в цене с самой частой категорией.")
