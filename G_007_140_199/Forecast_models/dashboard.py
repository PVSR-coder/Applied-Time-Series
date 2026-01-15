# dashboard_app.py
import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.graph_objects as go


LIVE_COUNTRY = 'DE'
OUTPUT_DIR = 'outputs'
WINDOW_7D = 7 * 24 # 7 days in hours
WINDOW_14D = 14 * 24 # 14 days in hours


@st.cache_data
def load_data():
   
    forecast_path = os.path.join(OUTPUT_DIR, f'{LIVE_COUNTRY}_forecasts_test.csv')
    df_live = pd.read_csv(forecast_path, parse_dates=['timestamp'])

    
    anomaly_path = os.path.join(OUTPUT_DIR, f'{LIVE_COUNTRY}_anomalies_test.csv')
    df_anom = pd.read_csv(anomaly_path, parse_dates=['timestamp'])
    
    
    df_live = pd.merge(df_live, df_anom[['timestamp', 'flag_z']], on='timestamp', how='left')
    
    
    log_path = os.path.join(OUTPUT_DIR, f'{LIVE_COUNTRY}_online_updates.csv')
    df_log = pd.read_csv(log_path, parse_dates=['timestamp'])
    
   
    try:
        df_metrics = pd.read_csv(os.path.join(OUTPUT_DIR, 'sarima_metrics.csv'), index_col=['country', 'set'])
        mase_val = df_metrics.loc[(LIVE_COUNTRY, 'test'), 'mase (s=24)']
    except:
        mase_val = 1.0
    
    return df_live, df_log, mase_val

df_live_full, df_log_full, mase_test_val = load_data()



def calculate_rolling_mase(df_data, mase_test_val, window=WINDOW_7D):
   
    df_data['mae'] = np.abs(df_data['y_true'] - df_data['yhat'])
    
    rolling_mase_proxy = df_data['mae'].rolling(window=window, min_periods=1).mean().iloc[-1]
    return rolling_mase_proxy / mase_test_val

def calculate_rolling_pi_coverage(df_data, window=WINDOW_7D):
    df_window = df_data.tail(window).copy()
    is_covered = (df_window['y_true'] >= df_window['lo']) & (df_window['y_true'] <= df_window['hi'])
    return is_covered.mean()


st.set_page_config(layout="wide")


st.title(f"Forecasting Dashboard: GERMANY ")
st.markdown("---")



df_live = df_live_full.copy()
df_live_7d = df_live.tail(WINDOW_7D).copy()
df_live_14d = df_live.tail(WINDOW_14D).copy()


kpi_cols = st.columns(4)


rolling_mase_val = calculate_rolling_mase(df_live, mase_test_val, window=WINDOW_7D)
rolling_pi_cov = calculate_rolling_pi_coverage(df_live, window=WINDOW_7D)
anomalies_today = df_live[df_live['flag_z'] == 1].tail(24).shape[0]
last_update = df_log_full.sort_values('timestamp', ascending=False).iloc[0]
last_update_reason = last_update['reason'].capitalize()

kpi_cols[0].metric("Rolling 7-Day MASE", f"{rolling_mase_val:,.3f}")
kpi_cols[1].metric("80% pi coverage (7d)", f"{rolling_pi_cov:.1%}")
kpi_cols[2].metric("Anomaly hrs Today", anomalies_today)
kpi_cols[3].metric("last update reason", last_update_reason)


st.markdown("### live load series and anomaly flags (last 14 days)")

fig = go.Figure()


fig.add_trace(go.Scatter(x=df_live_14d['timestamp'], y=df_live_14d['y_true'], mode='lines', name='actual load', line=dict(color='red')))


fig.add_trace(go.Scatter(x=df_live_14d['timestamp'], y=df_live_14d['yhat'], mode='lines', name='sarima forecast', line=dict(color='blue', dash='dot')))


df_anom_markers = df_live_14d[df_live_14d['flag_z'] == 1]
fig.add_trace(go.Scatter(x=df_anom_markers['timestamp'], y=df_anom_markers['y_true'], mode='markers', name='anomaly detected (z>3)', marker=dict(color='orange', size=8, symbol='circle-open')))

fig.update_layout(height=400, margin=dict(t=50, b=50))
st.plotly_chart(fig, use_container_width=True)


st.markdown("### next 24h forecast cone")

last_train_end = df_live['train_end'].max()
df_next_forecast = df_live[df_live['train_end'] == last_train_end].tail(24)

fig_cone = go.Figure()


fig_cone.add_trace(go.Scatter(
    x=df_next_forecast['timestamp'],
    y=df_next_forecast['hi'],
    mode='lines',
    line=dict(width=0),
    showlegend=False
))
fig_cone.add_trace(go.Scatter(
    x=df_next_forecast['timestamp'],
    y=df_next_forecast['lo'],
    mode='lines',
    line=dict(width=0),
    fill='tonexty',
    fillcolor='rgba(0,100,80,0.2)',
    name='80% prediction interval'
))


fig_cone.add_trace(go.Scatter(x=df_next_forecast['timestamp'], y=df_next_forecast['yhat'], mode='lines', name='mean forecast', line=dict(color='red', width=3)))

fig_cone.update_layout(height=300, margin=dict(t=30, b=30))
st.plotly_chart(fig_cone, use_container_width=True)