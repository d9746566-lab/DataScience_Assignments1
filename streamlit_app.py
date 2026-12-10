
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# --- Load the saved model and preprocessing objects ---
@st.cache_resource
def load_model_components():
    kmeans = joblib.load('kmeans_model.joblib')
    imputer = joblib.load('imputer.joblib')
    scaler = joblib.load('scaler.joblib')
    return kmeans, imputer, scaler

kmeans, imputer, scaler = load_model_components()

# --- Define preprocessing constants (from notebook) ---
log_cols = [
    "CO2 Emissions",
    "Days to Start Business",
    "Energy Usage",
    "GDP",
    "Health Exp/Capita",
    "Hours to do Tax",
    "Population Total",
    "Tourism Inbound",
    "Tourism Outbound"
]
drop_cols = [
    "Country",
    "Ease of Business",
    "Number of Records"
]

# --- Data Loading and Initial Preprocessing for EDA/Viz (from notebook) ---
@st.cache_data
def load_and_preprocess_data():
    df = pd.read_excel("World_development_mesurement.xlsx")
    data = df.copy()

    data["Business Tax Rate"] = (
        data["Business Tax Rate"]
        .str.replace("%", "", regex=False)
        .astype(float)
    )

    currency_cols = [
        "GDP",
        "Health Exp/Capita",
        "Tourism Inbound",
        "Tourism Outbound"
    ]

    for col in currency_cols:
        data[col] = (
            data[col]
            .str.replace(r"[$,]", "", regex=True)
            .astype(float)
        )

    # Re-apply full preprocessing pipeline to get X_scaled for visualizations
    model_data_eda = data.drop(columns=drop_cols, errors='ignore').copy()
    for col in log_cols:
        if col in model_data_eda.columns:
            model_data_eda[col] = np.log1p(model_data_eda[col])

    # Need to fit imputer and scaler for EDA data if not already fitted on this specific subset
    # However, since we saved and loaded them, we will transform using the loaded ones.
    # For this app, we will assume `imputer` and `scaler` were fitted on `model_data_eda`'s training equivalent.
    X_imputed_eda = imputer.transform(model_data_eda)
    X_scaled_eda = scaler.transform(X_imputed_eda)

    X_scaled_df_eda = pd.DataFrame(
        X_scaled_eda,
        columns=model_data_eda.columns,
        index=data.index
    )

    # PCA for visualization
    pca_viz = PCA(n_components=2, random_state=42)
    X_pca_viz = pca_viz.fit_transform(X_scaled_eda)

    # Cluster profiling data
    profile_data = data.drop(columns=drop_cols, errors='ignore').copy()
    profile_data["Cluster"] = kmeans.predict(X_scaled_eda) # Use kmeans loaded from joblib
    cluster_profile = profile_data.groupby("Cluster").mean(numeric_only=True).T

    return df, data, X_scaled_eda, X_pca_viz, profile_data, cluster_profile

df_original, data_cleaned, X_scaled_for_viz, X_pca_for_viz, profile_data_with_clusters, cluster_profile_df = load_and_preprocess_data()

# --- Function to preprocess new input data ---
def preprocess_input_for_prediction(input_df_row):
    processed_data = input_df_row.copy().to_frame().T # Ensure it's a DataFrame row

    # Apply business tax rate conversion
    if 'Business Tax Rate' in processed_data.columns:
        processed_data['Business Tax Rate'] = processed_data['Business Tax Rate'].replace('%', '', regex=False).astype(float)

    # Apply currency column conversion
    currency_cols_present = [col for col in ["GDP", "Health Exp/Capita", "Tourism Inbound", "Tourism Outbound"] if col in processed_data.columns]
    for col in currency_cols_present:
        processed_data[col] = processed_data[col].replace(r'[$,]', '', regex=True).astype(float)

    # Drop excluded columns
    processed_data = processed_data.drop(columns=[col for col in drop_cols if col in processed_data.columns], errors='ignore')

    # Apply log transformation
    for col in log_cols:
        if col in processed_data.columns:
            processed_data[col] = np.log1p(processed_data[col])

    # Ensure all columns from training are present, fill missing with median strategy
    # This assumes 'imputer' is already fitted on the full training set (X_scaled_df.columns)
    # It's critical that the order of columns matches the training data.
    training_columns = imputer.feature_names_in_ # Get features used during imputer fitting
    missing_cols = set(training_columns) - set(processed_data.columns)
    for c in missing_cols:
        processed_data[c] = np.nan # Add missing columns filled with NaN
    processed_data = processed_data[training_columns] # Ensure column order

    # Impute and scale
    imputed_data = imputer.transform(processed_data)
    scaled_data = scaler.transform(imputed_data)

    return scaled_data

# --- Streamlit App Layout ---
st.set_page_config(layout="wide", page_title="World Development Clustering App")

st.title("🌍 World Development Measurement — Clustering Project")

st.markdown("This application leverages a K-Means clustering model to segment countries based on various economic and development indicators. You can input new data to get a cluster prediction or explore the insights from the original dataset.")

st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Predict New Data", "Exploratory Data Analysis", "Model Evaluation & Profile"])

# --- Predict New Data Page ---
if page == "Predict New Data":
    st.header("Predict Cluster for New Data")
    st.markdown("Enter the development indicators below to predict which cluster a country would belong to.")

    # Get column names used for training (after dropping 'Country', 'Ease of Business', 'Number of Records')
    # This needs to be derived from data_cleaned at the point before log transformation
    all_model_features = [col for col in data_cleaned.drop(columns=drop_cols, errors='ignore').columns if col != 'Cluster']

    input_values = {}
    col1, col2 = st.columns(2)

    for i, feature in enumerate(all_model_features):
        if i % 2 == 0:
            with col1:
                input_values[feature] = st.number_input(f"{feature}", value=float(data_cleaned[feature].median()), format="%.4f")
        else:
            with col2:
                input_values[feature] = st.number_input(f"{feature}", value=float(data_cleaned[feature].median()), format="%.4f")

    input_df_row = pd.Series(input_values)

    if st.button("Predict Cluster"):
        try:
            processed_input = preprocess_input_for_prediction(input_df_row)
            prediction = kmeans.predict(processed_input)
            st.success(f"The predicted cluster for the given input is: **Cluster {prediction[0]}**")
            st.info("Refer to the 'Model Evaluation & Profile' section for detailed cluster characteristics.")
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
            st.write("Please ensure all necessary numerical values are provided and valid.")

# --- Exploratory Data Analysis Page ---
elif page == "Exploratory Data Analysis":
    st.header("Exploratory Data Analysis")

    st.subheader("Original Data Head")
    st.dataframe(df_original.head())

    st.subheader("Missing Values by Feature")
    missing_pct = (data_cleaned.isna().mean() * 100).sort_values(ascending=False)
    fig_missing, ax_missing = plt.subplots(figsize=(12, 6))
    missing_pct[missing_pct > 0].plot(kind="bar", ax=ax_missing)
    ax_missing.set_title("Missing Values by Feature")
    ax_missing.set_ylabel("Missing Percentage")
    ax_missing.set_xlabel("Feature")
    ax_missing.tick_params(axis="x", rotation=75)
    st.pyplot(fig_missing)

    st.markdown("--- ")
    st.subheader("Correlation Heatmap")
    numeric_cols_for_corr = data_cleaned.select_dtypes(include=np.number).columns.tolist()
    corr = data_cleaned[numeric_cols_for_corr].corr()
    plt.figure(figsize=(18, 14))
    # Heatmap
    im = plt.imshow(
    corr,
    aspect="auto",
    interpolation="nearest",
    cmap="coolwarm",
    vmin=-1,
    vmax=1
    )

    plt.colorbar(im, fraction=0.02, pad=0.02)

    # Axis labels
    plt.xticks(
    range(len(corr.columns)),
    corr.columns,
    rotation=90
    )

    plt.yticks(
    range(len(corr.index)),
    corr.index
    )

    # Add correlation values with automatic text color
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):

            value = corr.iloc[i, j]

            # Keep NaN cells blank
            if not np.isnan(value):

            # Get the RGBA color of the cell
                rgba = im.cmap(im.norm(value))

            # Calculate perceived brightness
            brightness = (
                0.299 * rgba[0] +
                0.587 * rgba[1] +
                0.114 * rgba[2]
            )

            # Dark background → white text
            # Light background → black text
            text_color = "white" if brightness < 0.5 else "black"

            plt.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8
            )

    plt.title("Correlation Heatmap")
    plt.tight_layout()
    st.pyplot(plt.gcf())
    plt.close()

    st.markdown("--- ")
    st.subheader("GDP vs Female Life Expectancy")
    fig_gdp_le, ax_gdp_le = plt.subplots(figsize=(9, 6))
    ax_gdp_le.scatter(
        data_cleaned["GDP"],
        data_cleaned["Life Expectancy Female"],
        alpha=0.5
    )
    ax_gdp_le.set_xscale("log")
    ax_gdp_le.set_title("GDP vs Female Life Expectancy")
    ax_gdp_le.set_xlabel("GDP (log scale)")
    ax_gdp_le.set_ylabel("Female Life Expectancy")
    st.pyplot(fig_gdp_le)

    st.markdown("--- ")
    st.subheader("Population Age-Group Distribution")
    population_cols = [
        "Population 0-14",
        "Population 15-64",
        "Population 65+"
    ]
    fig_pop, ax_pop = plt.subplots(figsize=(10, 6))
    data_cleaned[population_cols].boxplot(ax=ax_pop)
    ax_pop.set_title("Population Age-Group Distribution")
    ax_pop.set_ylabel("Proportion")
    ax_pop.tick_params(axis="x", rotation=20)
    st.pyplot(fig_pop)

# --- Model Evaluation & Profile Page ---
elif page == "Model Evaluation & Profile":
    st.header("Model Evaluation and Cluster Profile")
    st.markdown("The K-Means model with 2 clusters was selected as the final segmentation model.")

    st.subheader("Final K-Means Clusters — PCA Projection")
    fig_pca, ax_pca = plt.subplots(figsize=(9, 6))
    kmeans_labels = kmeans.predict(X_scaled_for_viz) # Use kmeans loaded from joblib
    for cluster in sorted(np.unique(kmeans_labels)):
        mask = kmeans_labels == cluster
        ax_pca.scatter(
            X_pca_for_viz[mask, 0],
            X_pca_for_viz[mask, 1],
            alpha=0.65,
            label=f"Cluster {cluster}"
        )
    ax_pca.set_title("Final K-Means Clusters — PCA Projection")
    ax_pca.set_xlabel("Principal Component 1")
    ax_pca.set_ylabel("Principal Component 2")
    ax_pca.legend()
    st.pyplot(fig_pca)

    st.markdown("--- ")
    st.subheader("Final K-Means Cluster Sizes")
    cluster_counts = pd.Series(kmeans_labels).value_counts().sort_index()
    fig_counts, ax_counts = plt.subplots(figsize=(7, 5))
    cluster_counts.plot(kind="bar", ax=ax_counts)
    ax_counts.set_title("Final K-Means Cluster Sizes")
    ax_counts.set_xlabel("Cluster")
    ax_counts.set_ylabel("Number of observations")
    ax_counts.tick_params(axis="x", rotation=0)
    st.pyplot(fig_counts)

    st.markdown("--- ")
    st.subheader("Cluster Profile (Original Scale Means)")
    st.dataframe(cluster_profile_df)

    st.markdown("### Business Interpretation")
    st.markdown("**Cluster 0 — Higher-development profile**  \nHigher economic capacity, health spending, connectivity, life expectancy and urbanization.")
    st.markdown("**Cluster 1 — Lower-development profile**  \nHigher birth/infant mortality indicators and younger population structure, with lower economic capacity, connectivity and life expectancy.")
    st.markdown("*(Note: The exact cluster label can be swapped without changing the meaning; always use the profile values rather than assuming that cluster `0` is inherently ‘better’.)*")
