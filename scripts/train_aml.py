"""Train an offline SAML-D baseline; no missing statement features are invented.
Usage: python -m scripts.train_aml --csv data/SAML-D.csv
"""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve,precision_score,recall_score,f1_score,confusion_matrix
from xgboost import XGBClassifier

CATEGORICAL=['Payment_currency','Received_currency','Sender_bank_location','Receiver_bank_location','Payment_type']
NUMERIC=['log_amount','hour','day_of_week']

def frame(df):
    out=df[CATEGORICAL].copy()
    timestamp=df['timestamp'] if 'timestamp' in df else pd.to_datetime(df['Date'].astype(str)+' '+df['Time'].astype(str),errors='raise')
    amount=pd.to_numeric(df.Amount,errors='raise')
    if (amount<0).any(): raise ValueError('Negative amount in SAML-D')
    out['log_amount']=np.log1p(amount).astype('float32');out['hour']=timestamp.dt.hour.astype('float32');out['day_of_week']=timestamp.dt.dayofweek.astype('float32')
    return out

def evaluate(y,scores,threshold):
    pred=scores>=threshold; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'rows':len(y),'positives':int(sum(y)),'positive_rate':float(np.mean(y)),
        'pr_auc_average_precision':float(average_precision_score(y,scores)),
        'roc_auc':float(roc_auc_score(y,scores)),
        'precision':float(precision_score(y,pred,zero_division=0)), 'recall':float(recall_score(y,pred,zero_division=0)),
        'f1':float(f1_score(y,pred,zero_division=0)),'false_positive_rate':float(fp/(fp+tn)) if fp+tn else None,
        'alert_rate':float(pred.mean()),'confusion_matrix':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--csv',type=Path,required=True);parser.add_argument('--subset-note',default='Full input file');args=parser.parse_args()
    required=set(CATEGORICAL+['Amount','Time','Date','Is_laundering'])
    columns=pd.read_csv(args.csv,nrows=0).columns
    if not required<=set(columns):raise ValueError(f'Missing columns: {required-set(columns)}')
    df=pd.read_csv(args.csv,usecols=list(required),dtype={**{k:'category' for k in CATEGORICAL+['Time','Date']},'Amount':'float32','Is_laundering':'int8'})
    print(f'Loaded full file: {len(df):,} rows',flush=True)
    if not required<=set(df): raise ValueError(f'Missing columns: {required-set(df)}')
    if df[list(required)].isna().any().any(): raise ValueError('Missing required AML features; review source')
    df['timestamp']=pd.to_datetime(df.Date.astype(str)+' '+df.Time.astype(str))
    # Split on distinct timestamps: no identical timestamp crosses a partition.
    times=np.sort(df.timestamp.unique()); first=times[int(len(times)*.6)];second=times[int(len(times)*.8)]
    parts=[df[df.timestamp<first],df[(df.timestamp>=first)&(df.timestamp<second)],df[df.timestamp>=second]]
    for p in parts:
        if set(p.Is_laundering.unique())!={0,1} or p.Is_laundering.sum()<20: raise ValueError('Each temporal split requires both classes and at least 20 positives')
    train,val,test=parts; prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',dtype=np.float32),CATEGORICAL),('numeric','passthrough',NUMERIC)])
    x=prep.fit_transform(frame(train)); y=train.Is_laundering.astype(int)
    model=XGBClassifier(n_estimators=180,max_depth=4,learning_rate=.08,subsample=.85,colsample_bytree=.9,n_jobs=4,random_state=4242,scale_pos_weight=float((y==0).sum()/y.sum()),eval_metric='logloss')
    print(f'Training on {len(train):,} rows; validation {len(val):,}; test {len(test):,}',flush=True)
    model.fit(x,y)
    val_scores=model.predict_proba(prep.transform(frame(val)))[:,1]
    precision,recall,thresholds=precision_recall_curve(val.Is_laundering,val_scores)
    f1=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    threshold=float(thresholds[int(f1.argmax())])
    scores=model.predict_proba(prep.transform(frame(test)))[:,1]
    report={'model':'XGBoost binary AML baseline','dataset':'https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml',
        'input_sha256':hashlib.sha256(args.csv.read_bytes()).hexdigest(),'input_rows':len(df),'subset_note':args.subset_note,
        'excluded_leakage_columns':['Is_laundering (target only)','Laundering_type','Sender_account','Receiver_account'],
        'features':CATEGORICAL+NUMERIC,'categorical_domain':{k:df[k].value_counts().to_dict() for k in CATEGORICAL},'split':'Chronological 60/20/20 on distinct timestamps; training features fitted only on train',
        'time_ranges':{name:[str(p.timestamp.min()),str(p.timestamp.max())] for name,p in zip(['train','validation','test'],parts)},
        'threshold':threshold,'threshold_selection':'Maximum validation F1; demonstration operating point, not an approved banking policy',
        'validation':evaluate(val.Is_laundering,val_scores,threshold),'test':evaluate(test.Is_laundering,scores,threshold),
        'limitations':'Synthetic AML detection, not confirmed fraud. Time split includes recurring accounts; IDs are not features. No external real-world validation, no calibrated probabilities. Statement scoring must abstain unless required features are supplied and domain suitability reviewed.'}
    Path('models').mkdir(exist_ok=True);Path('reports').mkdir(exist_ok=True)
    joblib.dump({'model':model,'preprocessor':prep,'threshold':threshold,'features':CATEGORICAL+NUMERIC},'models/aml.joblib')
    Path('reports/aml-metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
