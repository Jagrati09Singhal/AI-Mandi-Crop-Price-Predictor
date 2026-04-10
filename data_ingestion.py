import pandas as pd
import requests
from datetime import datetime, timedelta

def fetch_30_day_data(commodity="Wheat"):
    # Target: Last 30 days to prime the LSTM [cite: 95]
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    
    # API endpoint for data.gov.in (Agmarknet) [cite: 11, 75]
    # Note: Replace with your actual API Key
    api_url = f"https://api.data.gov.in/resource/9ef842fd-5513-4ea2-941d-19433f74352d?api-key=YOUR_KEY&format=json&filters[commodity]={commodity}"
    
    try:
        response = requests.get(api_url)
        data = response.json()
        df = pd.DataFrame(data['records'])
        
        # Pre-processing [cite: 104]
        df['date'] = pd.to_datetime(df['arrival_date'])
        daily_avg = df.groupby('date')['modal_price'].mean().reset_index()
        daily_avg.columns = ['ds', 'y']
        return daily_avg
    except Exception as e:
        print(f"API Error: {e}. Falling back to local historical data.")
        # Fallback to local storage [cite: 76, 98]
        df_local = pd.read_csv('dataset/price_data.csv')
        df_local['date'] = pd.to_datetime(df_local['date'])
        return df_local.groupby('date')['modal_price'].mean().tail(30).reset_index().rename(columns={'date':'ds', 'modal_price':'y'})