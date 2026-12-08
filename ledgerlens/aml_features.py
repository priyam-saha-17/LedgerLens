"""Shared, label-free AML features available from an individual statement row."""
import numpy as np
import pandas as pd

CATEGORICAL=['Payment_currency','Received_currency','Sender_bank_location','Receiver_bank_location','Payment_type']
BASE_NUMERIC=['log_amount','hour','day_of_week']
EXTRA_NUMERIC=['month','day_of_month','iso_week','is_weekend','hour_sin','hour_cos','weekday_sin','weekday_cos','same_currency','same_country']
FEATURES=CATEGORICAL+BASE_NUMERIC+EXTRA_NUMERIC

def engineer(base,dates):
    """No account IDs, target, laundering typology, or future aggregates."""
    out=base.copy()
    dt=pd.to_datetime(pd.Series(dates,index=out.index),errors='raise')
    out['month']=dt.dt.month;out['day_of_month']=dt.dt.day;out['iso_week']=dt.dt.isocalendar().week.astype('float32')
    out['is_weekend']=(out['day_of_week']>=5).astype('float32')
    out['hour_sin']=np.sin(2*np.pi*out['hour']/24);out['hour_cos']=np.cos(2*np.pi*out['hour']/24)
    out['weekday_sin']=np.sin(2*np.pi*out['day_of_week']/7);out['weekday_cos']=np.cos(2*np.pi*out['day_of_week']/7)
    # Compare strings because pandas categoricals may have different dictionaries.
    out['same_currency']=(out['Payment_currency'].astype(str)==out['Received_currency'].astype(str)).astype('float32')
    out['same_country']=(out['Sender_bank_location'].astype(str)==out['Receiver_bank_location'].astype(str)).astype('float32')
    for col in BASE_NUMERIC+EXTRA_NUMERIC:out[col]=out[col].astype('float32')
    return out[FEATURES]
