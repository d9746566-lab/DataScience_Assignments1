import pandas as pd
import numpy as np

def clean_and_reindex(df, date_col, target_col):
    """
    Cleans input dataframe, handles duplicates, reindexes to continuous hourly, and interpolates.
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).drop_duplicates(subset=[date_col], keep='first')
    df = df.set_index(date_col)
    
    # Ensure hourly continuous index
    full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq='h')
    df = df.reindex(full_index)
    df.index.name = 'Datetime'
    
    # Interpolate missing target values
    df[target_col] = df[target_col].interpolate(method='time')
    return df

def create_inference_features(series, full_index_len):
    """
    Creates features dynamically for a given single-series index.
    """
    df_feat = pd.DataFrame(index=series.index)
    df_feat['PJMW_MW'] = series.values
    
    # Lags
    df_feat['Lag_1'] = df_feat['PJMW_MW'].shift(1)
    df_feat['Lag_2'] = df_feat['PJMW_MW'].shift(2)
    df_feat['Lag_3'] = df_feat['PJMW_MW'].shift(3)
    df_feat['Lag_24'] = df_feat['PJMW_MW'].shift(24)
    df_feat['Lag_48'] = df_feat['PJMW_MW'].shift(48)
    df_feat['Lag_168'] = df_feat['PJMW_MW'].shift(168)
    
    # Rolling window averages shifted to avoid data leakage
    df_feat['Rolling_Mean_24'] = df_feat['PJMW_MW'].shift(1).rolling(24).mean()
    df_feat['Rolling_Mean_168'] = df_feat['PJMW_MW'].shift(1).rolling(168).mean()
    
    # Calendar properties
    df_feat['Hour'] = df_feat.index.hour
    df_feat['DayOfWeek'] = df_feat.index.dayofweek
    df_feat['Month'] = df_feat.index.month
    df_feat['Year'] = df_feat.index.year
    
    return df_feat
