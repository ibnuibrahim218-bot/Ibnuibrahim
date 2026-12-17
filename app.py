
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="Telco Customer Churn",
    page_icon="chart_with_upwards_trend",
    layout="wide"
)

st.title("Telco Customer Churn Prediction")

st.write(
    "Aplikasi Machine Learning untuk menganalisis "
    "dan memprediksi pelanggan yang berpotensi berhenti berlangganan."
)

st.divider()


# ==========================================
# 2. MEMBACA DATASET
# ==========================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        Path(__file__).resolve().parent
        / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    # Mengubah TotalCharges menjadi numerik
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce"
        )

    # Menghapus data duplikat
    df = df.drop_duplicates()

    return df


try:
    df = load_data()

    if "Churn" not in df.columns:
        st.error("Kolom Churn tidak ditemukan dalam dataset.")
        st.stop()

    # Membersihkan label target
    df["Churn"] = df["Churn"].astype(str).str.strip()

    df = df[df["Churn"].isin(["Yes", "No"])].copy()

    if df.empty:
        st.error("Dataset tidak memiliki label Churn yang valid.")
        st.stop()

except FileNotFoundError:
    st.error(
        "Dataset CSV tidak ditemukan. "
        "Pastikan file CSV berada satu folder dengan app.py."
    )
    st.stop()

except Exception as e:
    st.error(f"Gagal membaca dataset: {e}")
    st.stop()


# ==========================================
# 3. FUNGSI TRAINING MODEL
# LETAKKAN DI LUAR IF MENU
# ==========================================

@st.cache_resource
def train_model(data):

    # Memisahkan fitur dan target
    X = data.drop(
        columns=["Churn", "customerID"],
        errors="ignore"
    )

    y = data["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    # Menghapus target yang tidak valid
    valid_rows = y.notna()

    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].astype(int)

    # Menentukan kolom numerik
    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # Menentukan kolom kategori
    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    # Pipeline numerik
    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    # Pipeline kategori
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    # Menggabungkan preprocessing
    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ])

    # Model Random Forest
    pipeline = Pipeline([
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced"
            )
        )
    ])

    # Membagi data training dan testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Melatih model
    pipeline.fit(X_train, y_train)

    # Prediksi data testing
    y_pred = pipeline.predict(X_test)

    # Menghitung evaluasi
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    # Classification Report
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["No Churn", "Churn"],
        zero_division=0
    )

    return (
        pipeline,
        accuracy,
        precision,
        recall,
        f1,
        cm,
        report
    )


# ==========================================
# 4. MENU NAVIGASI
# ==========================================

menu = st.sidebar.radio(
    "Menu Navigasi",
    [
        "Dashboard",
        "EDA",
        "Preprocessing",
        "Modeling & Evaluation",
        "Prediksi Churn"
    ]
)

st.sidebar.divider()
st.sidebar.caption("UAS Machine Learning 2026")
st.sidebar.caption("Telco Customer Churn Prediction")


# ==========================================
# 5. DASHBOARD
# ==========================================

if menu == "Dashboard":

    st.header("Dashboard Pelanggan")

    total_pelanggan = len(df)

    total_churn = (
        df["Churn"] == "Yes"
    ).sum()

    total_tidak_churn = (
        df["Churn"] == "No"
    ).sum()

    churn_rate = (
        total_churn / total_pelanggan * 100
        if total_pelanggan > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Pelanggan",
        f"{total_pelanggan:,}"
    )

    col2.metric(
        "Pelanggan Churn",
        f"{total_churn:,}"
    )

    col3.metric(
        "Tidak Churn",
        f"{total_tidak_churn:,}"
    )

    col4.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    st.subheader("Preview Dataset")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.subheader("Informasi Dataset")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Jumlah baris:", df.shape[0])
        st.write("Jumlah kolom:", df.shape[1])

    with col2:
        st.write(
            "Data kosong:",
            int(df.isnull().sum().sum())
        )

        st.write(
            "Data duplikat:",
            int(df.duplicated().sum())
        )


# ==========================================
# 6. EXPLORATORY DATA ANALYSIS
# ==========================================

elif menu == "EDA":

    st.header("Exploratory Data Analysis")

    # Grafik 1
    st.subheader("1. Distribusi Pelanggan Churn")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.countplot(
        data=df,
        x="Churn",
        order=["No", "Yes"],
        ax=ax
    )

    ax.set_title("Distribusi Status Churn")
    ax.set_xlabel("Status Churn")
    ax.set_ylabel("Jumlah Pelanggan")

    st.pyplot(fig)
    plt.close(fig)

    # Grafik 2
    if "tenure" in df.columns:

        st.subheader("2. Distribusi Tenure")

        fig, ax = plt.subplots(figsize=(8, 4))

        sns.histplot(
            data=df,
            x="tenure",
            hue="Churn",
            bins=30,
            kde=True,
            ax=ax
        )

        ax.set_title("Lama Berlangganan Pelanggan")

        st.pyplot(fig)
        plt.close(fig)

    # Grafik 3
    if "Contract" in df.columns:

        st.subheader("3. Hubungan Contract dengan Churn")

        fig, ax = plt.subplots(figsize=(8, 4))

        sns.countplot(
            data=df,
            x="Contract",
            hue="Churn",
            ax=ax
        )

        ax.set_title("Contract berdasarkan Status Churn")
        ax.tick_params(axis="x", rotation=15)

        st.pyplot(fig)
        plt.close(fig)

    # Statistik
    st.subheader("4. Statistik Deskriptif")

    st.dataframe(
        df.describe(include="all").T,
        use_container_width=True
    )


# ==========================================
# 7. PREPROCESSING
# ==========================================

elif menu == "Preprocessing":

    st.header("Data Preprocessing")

    st.write(
        "Tahapan preprocessing yang digunakan "
        "dalam project ini:"
    )

    st.markdown("""
    1. Menghapus kolom customerID karena hanya merupakan identitas.
    2. Mengubah TotalCharges menjadi data numerik.
    3. Mengatasi missing value menggunakan SimpleImputer.
    4. Mengubah data kategori menggunakan OneHotEncoder.
    5. Melakukan scaling pada fitur numerik menggunakan StandardScaler.
    """)

    st.subheader("Data Sebelum Preprocessing")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    # Memisahkan fitur dan target
    X = df.drop(
        columns=["Churn", "customerID"],
        errors="ignore"
    )

    y = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    st.subheader("Data Fitur (X)")

    st.dataframe(
        X.head(),
        use_container_width=True
    )

    st.subheader("Data Target (y)")

    st.dataframe(
        y.head(),
        use_container_width=True
    )

    st.subheader("Informasi Missing Value")

    missing_data = pd.DataFrame({
        "Nama Kolom": df.columns,
        "Jumlah Missing": df.isnull().sum().values
    })

    st.dataframe(
        missing_data,
        use_container_width=True
    )

    st.success(
        "Pemisahan fitur dan target berhasil. "
        "Preprocessing diterapkan melalui pipeline saat training model."
    )


# ==========================================
# 8. MODELING DAN EVALUATION
# ==========================================

elif menu == "Modeling & Evaluation":

    st.header("Modeling & Evaluation")

    st.write(
        "Algoritma yang digunakan adalah "
        "Random Forest Classifier."
    )

    st.write(
        "Dataset dibagi menjadi 80% data training "
        "dan 20% data testing."
    )

    try:

        with st.spinner(
            "Sedang melatih model Machine Learning..."
        ):

            (
                model,
                accuracy,
                precision,
                recall,
                f1,
                cm,
                report
            ) = train_model(df)

        st.success("Training model berhasil!")

        st.subheader("Hasil Evaluasi Model")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Accuracy",
            f"{accuracy * 100:.2f}%"
        )

        col2.metric(
            "Precision",
            f"{precision * 100:.2f}%"
        )

        col3.metric(
            "Recall",
            f"{recall * 100:.2f}%"
        )

        col4.metric(
            "F1-Score",
            f"{f1 * 100:.2f}%"
        )

        st.subheader("Confusion Matrix")

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["No Churn", "Churn"],
            yticklabels=["No Churn", "Churn"],
            ax=ax
        )

        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title("Confusion Matrix")

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Classification Report")

        st.code(report)

        st.info(
            "Hasil evaluasi dihitung berdasarkan data testing "
            "yang tidak digunakan saat training."
        )

    except Exception as e:

        st.error(
            f"Terjadi kesalahan saat training model: {e}"
        )


# ==========================================
# 9. PREDIKSI CUSTOMER CHURN
# ==========================================

elif menu == "Prediksi Churn":

    st.header("Prediksi Customer Churn")

    try:

        model, *_ = train_model(df)

        X = df.drop(
            columns=["Churn", "customerID"],
            errors="ignore"
        )

        st.write(
            "Masukkan informasi pelanggan untuk "
            "melakukan prediksi Churn."
        )

        input_data = {}

        with st.form("form_prediksi"):

            st.subheader("Data Pelanggan")

            for col in X.columns:

                if pd.api.types.is_numeric_dtype(X[col]):

                    median_value = X[col].median()

                    if pd.isna(median_value):
                        median_value = 0.0

                    input_data[col] = st.number_input(
                        col,
                        value=float(median_value)
                    )

                else:

                    choices = (
                        X[col]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    if len(choices) == 0:
                        choices = ["Unknown"]

                    mode_value = X[col].mode()

                    if len(mode_value) > 0:
                        default_value = str(mode_value.iloc[0])

                        if default_value in choices:
                            index = choices.index(default_value)
                        else:
                            index = 0
                    else:
                        index = 0

                    input_data[col] = st.selectbox(
                        col,
                        choices,
                        index=index
                    )

            submitted = st.form_submit_button(
                "Prediksi Sekarang"
            )

        if submitted:

            input_df = pd.DataFrame(
                [input_data],
                columns=X.columns
            )

            prediction = model.predict(
                input_df
            )[0]

            probability = model.predict_proba(
                input_df
            )[0][1]

            st.subheader("Hasil Prediksi")

            if prediction == 1:

                st.error(
                    "Pelanggan diprediksi berpotensi CHURN."
                )

            else:

                st.success(
                    "Pelanggan diprediksi TIDAK CHURN."
                )

            st.metric(
                "Probabilitas Churn",
                f"{probability * 100:.2f}%"
            )

    except Exception as e:

        st.error(
            f"Terjadi kesalahan saat melakukan prediksi: {e}"
        )


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "Project UAS Machine Learning 2026 | "
    "Telco Customer Churn Prediction"
)
