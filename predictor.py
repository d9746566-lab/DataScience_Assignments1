import os
import json
import joblib
import pandas as pd
import numpy as np
from preprocessing import clean_and_reindex, create_inference_features

def forecast(historical_data, date_col, target_col, horizon):
    """
    Generates autoregressive iterative multi-step forecasts using the trained XGBoost model.
    """
    # Load Model & Configuration metadata
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, 'model', 'best_xgb_model.joblib')
    meta_path = os.path.join(current_dir, 'metadata', 'model_metadata.json')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Saved XGBoost model not found at {model_path}")
        
    model = joblib.load(model_path)
    with open(meta_path, 'r') as f:
        meta = json.load(f)
        
    feature_cols = meta['features']
    
    # Preprocess & Clean Historical Series
    cleaned_df = clean_and_reindex(historical_data, date_col, target_col)
    
    # Ensure we have at least 168 hours of historical data to generate initial features
    if len(cleaned_df) < 168:
        raise ValueError("Insufficient historical data. Minimum 168 hours of consecutive context required.")
        
    # Get the latest continuous context to generate starting point
    context_df = cleaned_df.tail(168).copy()
    
    forecast_values = []
    forecast_dates = pd.date_range(
        start=context_df.index[-1] + pd.Timedelta(hours=1),
        periods=horizon,
        freq='h'
    )
    
    # Dynamic recursive prediction loop
    for current_date in forecast_dates:
        # Engineer features on current context
        feat_df = create_inference_features(context_df[target_col], len(context_df))
        latest_feat = feat_df.iloc[[-1]][feature_cols]
        
        # Predict single next hour step
        pred = float(model.predict(latest_feat)[0])
        forecast_values.append(pred)
        
        # Append the prediction to the rolling history context window
        new_row = pd.DataFrame({target_col: [pred]}, index=[current_date])
        context_df = pd.concat([context_df, new_row]).tail(168)
        
    forecast_df = pd.DataFrame({
        'Date': forecast_dates,
        'Forecast': forecast_values
    })
    return forecast_df
