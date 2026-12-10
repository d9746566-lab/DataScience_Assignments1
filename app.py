import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np
from predictor import forecast

st.set_page_config(
    page_title="Time Series Forecasting Dashboard",
    layout="wide"
)

st.title(" Time Series Forecasting Dashboard")
st.markdown("Generate hourly future predictions dynamically using  trained XGBoost forecasting model.")

# Sidebar options
st.sidebar.header(" Data Configuration")
uploaded_file = st.sidebar.file_uploader("Upload Historical Time Series (CSV or Excel)", type=["csv", "xlsx", "xls"])

if uploaded_file is not None:
    try:
        # Read file dynamically based on file extension
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
            
        cols = list(df.columns)

        date_col = st.sidebar.selectbox("Select Date/Time Column", cols, index=0 if 'Datetime' in cols or 'Date' in cols else 0)
        target_col = st.sidebar.selectbox("Select Target Column (MW)", cols, index=1 if len(cols) > 1 else 0)

        st.sidebar.markdown("---")
        st.sidebar.header(" Forecast Configuration")
        horizon = st.sidebar.number_input("Forecast Horizon (Hours)", min_value=1, max_value=720, value=24, step=24)

        generate_btn = st.sidebar.button("Generate Forecast", type="primary")

        # Main Page Pre-run Overview
        st.subheader(" Historical Dataset Overview")
        df_clean = df[[date_col, target_col]].dropna().copy()
        df_clean[date_col] = pd.to_datetime(df_clean[date_col])
        df_clean = df_clean.sort_values(date_col)

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Historical Hours", f"{len(df_clean):,}")
        col2.metric("Start Date", f"{df_clean[date_col].min().strftime('%Y-%m-%d %H:%M')}")
        col3.metric("End Date", f"{df_clean[date_col].max().strftime('%Y-%m-%d %H:%M')}")

        col4, col5, col6 = st.columns(3)
        col4.metric("Minimum Power (MW)", f"{df_clean[target_col].min():.1f}")
        col5.metric("Average Power (MW)", f"{df_clean[target_col].mean():.1f}")
        col6.metric("Maximum Power (MW)", f"{df_clean[target_col].max():.1f}")

        # Historical Plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_clean[date_col],
            y=df_clean[target_col],
            name="Historical Power Consumption",
            line=dict(color="#1f77b4")
        ))
        fig.update_layout(
            title="Historical Energy Consumption Trend",
            xaxis_title="Datetime",
            yaxis_title="Power Consumption (MW)",
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

        if generate_btn:
            with st.spinner("Running dynamic recursive forecasting model..."):
                forecast_df = forecast(df_clean, date_col, target_col, horizon)

            st.success(f"Forecast generated successfully for {horizon} hours!")

            # Metrics section
            st.subheader(" Forecast Summary Metrics")
            avg_forecast = forecast_df['Forecast'].mean()
            final_pred = forecast_df['Forecast'].iloc[-1]
            last_actual = df_clean[target_col].iloc[-1]
            pct_change = ((final_pred - last_actual) / last_actual) * 100

            m1, m2, col_pct = st.columns(3)
            m1.metric("Forecast Average", f"{avg_forecast:.1f} MW")
            m2.metric("End Horizon Forecast", f"{final_pred:.1f} MW")
            col_pct.metric("Horizon Percent Change", f"{pct_change:+.2f}%")

            # Forecasting visual representation
            fig_fc = go.Figure()
            # Limit actual plot length to last 7 days of history for visual clarity
            hist_subset = df_clean.tail(168)
            fig_fc.add_trace(go.Scatter(
                x=hist_subset[date_col],
                y=hist_subset[target_col],
                name="Historical Actual (Last 7 Days)",
                line=dict(color="#1f77b4")
            ))
            fig_fc.add_trace(go.Scatter(
                x=forecast_df['Date'],
                y=forecast_df['Forecast'],
                name="XGBoost Forecast",
                line=dict(color="#ff7f0e", width=3, dash='dash')
            ))
            fig_fc.update_layout(
                title="Dynamic Forecast Visualization Window",
                xaxis_title="Datetime",
                yaxis_title="Power Consumption (MW)",
                template="plotly_white"
            )
            st.plotly_chart(fig_fc, use_container_width=True)

            # Table & CSV Download
            st.subheader(" Predicted Values")
            st.dataframe(forecast_df.style.format({'Forecast': '{:.2f}'}))

            csv_data = forecast_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label=" Download Predictions as CSV",
                data=csv_data,
                file_name="power_consumption_predictions.csv",
                mime="text/csv"
            )
    except Exception as e:
        st.error(f"Application Error: {str(e)}")
else:
    st.info("Please upload a historical hourly dataset CSV or Excel file to begin.")
