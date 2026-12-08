"""Notebook-inspired training with the original joblib bundle interface.
Reference: gbiamgaurav/aml-prediction, Kaggle version 5 (Apache-2.0).
"""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve,precision_score,recall_score,f1_score,confusion_matrix,accuracy_score
from sklearn.model_selection import GridSearchCV,TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder,RobustScaler
from xgboost import XGBClassifier
from ledgerlens.aml_features import CATEGORICAL,BASE_NUMERIC,EXTRA_NUMERIC,FEATURES,engineer

SEED=4242
NUMERIC=BASE_NUMERIC+EXTRA_NUMERIC

def frame(df):
    timestamp=df['timestamp'] if 'timestamp' in df else pd.to_datetime(df['Date'].astype(str)+' '+df['Time'].astype(str),errors='raise')
    amount=pd.to_numeric(df.Amount,errors='raise')
    if (amount<0).any():raise ValueError('Negative amount in SAML-D')
    base=df[CATEGORICAL].copy()
    base['log_amount']=np.log1p(amount).astype('float32');base['hour']=timestamp.dt.hour.astype('float32');base['day_of_week']=timestamp.dt.dayofweek.astype('float32')
    return engineer(base,timestamp)

def preprocessor():
    return ColumnTransformer([
        ('categorical',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1,dtype=np.float32))]),CATEGORICAL),
        ('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',RobustScaler())]),NUMERIC),
    ],sparse_threshold=0)

def evaluate(y,scores,threshold):
    pred=scores>=threshold;tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'rows':len(y),'positives':int(sum(y)),'positive_rate':float(np.mean(y)),'accuracy':float(accuracy_score(y,pred)),
        'pr_auc_average_precision':float(average_precision_score(y,scores)),'roc_auc':float(roc_auc_score(y,scores)),
        'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),
        'f1':float(f1_score(y,pred,zero_division=0)),'false_positive_rate':float(fp/(fp+tn)) if fp+tn else None,
        'alert_rate':float(pred.mean()),'confusion_matrix':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}}

def choose_threshold(y,scores,target_recall=.87):
    precision,recall,thresholds=precision_recall_curve(y,scores)
    f1=np.divide(2*precision[:-1]*recall[:-1],np.maximum(precision[:-1]+recall[:-1],1e-12))
    eligible=np.flatnonzero(recall[:-1]>=target_recall)
    idx=int(eligible[np.argmax(precision[:-1][eligible])]) if len(eligible) else int(f1.argmax())
    return float(thresholds[idx]),float(thresholds[int(f1.argmax())])

def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--csv',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=Path('.runtime/aml-v2-run'))
    parser.add_argument('--tuning-rows',type=int,default=300000);parser.add_argument('--target-recall',type=float,default=.87)
    parser.add_argument('--sampling-ratio',type=float,default=.10)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True);started=time.time()
    required=CATEGORICAL+['Amount','Time','Date','Is_laundering']
    columns=pd.read_csv(args.csv,nrows=0).columns
    if not set(required)<=set(columns):raise ValueError('Missing SAML-D features')
    df=pd.read_csv(args.csv,usecols=required,dtype={**{k:'category' for k in CATEGORICAL+['Time','Date']},'Amount':'float32','Is_laundering':'int8'})
    if df[required].isna().any().any():raise ValueError('Missing required source values')
    df['timestamp']=pd.to_datetime(df.Date.astype(str)+' '+df.Time.astype(str))
    df.sort_values('timestamp',kind='stable',inplace=True);df.reset_index(drop=True,inplace=True)
    times=np.sort(df.timestamp.unique());first=times[int(len(times)*.6)];second=times[int(len(times)*.8)]
    train=df[df.timestamp<first];validation=df[(df.timestamp>=first)&(df.timestamp<second)];test=df[df.timestamp>=second]
    val_times=np.sort(validation.timestamp.unique());middle=val_times[len(val_times)//2]
    selection=validation[validation.timestamp<middle];calibration=validation[validation.timestamp>=middle]
    for part in (train,selection,calibration,test):
        if part.Is_laundering.sum()<20:raise ValueError('Too few positives in temporal partition')
    domains={k:df[k].value_counts().to_dict() for k in CATEGORICAL}
    ranges={name:[str(p.timestamp.min()),str(p.timestamp.max())] for name,p in [('train',train),('validation',validation),('test',test)]}
    print(f'Full dataset {len(df):,}; train {len(train):,}; validation {len(validation):,}; test {len(test):,}',flush=True)
    print('Training-only notebook-style temporal CV tuning...',flush=True)
    tuning=train.sample(n=min(args.tuning_rows,len(train)),random_state=SEED).sort_values('timestamp')
    x_tune=frame(tuning);y_tune=tuning.Is_laundering.to_numpy();del tuning;gc.collect()
    pipeline=SamplingPipeline([
        ('preprocessor',preprocessor()),
        ('oversampler',SMOTENC(categorical_features=list(range(len(CATEGORICAL))),sampling_strategy=args.sampling_ratio,random_state=SEED,k_neighbors=3)),
        ('model',XGBClassifier(n_estimators=150,n_jobs=4,random_state=SEED,eval_metric='logloss',subsample=.85,colsample_bytree=.9,tree_method='hist')),
    ])
    search=GridSearchCV(pipeline,{'model__max_depth':[4,8,16],'model__learning_rate':[.1,.2,.3]},scoring={'roc_auc':'roc_auc','average_precision':'average_precision'},refit='average_precision',cv=TimeSeriesSplit(n_splits=2),n_jobs=1,verbose=2,error_score='raise')
    search.fit(x_tune,y_tune)
    tuning_results=[{'params':p,'mean_cv_average_precision':float(ap),'mean_cv_roc_auc':float(auc)} for p,ap,auc in zip(search.cv_results_['params'],search.cv_results_['mean_test_average_precision'],search.cv_results_['mean_test_roc_auc'])]
    (args.output_dir/'tuning.json').write_text(json.dumps({'best_params':search.best_params_,'results':tuning_results},indent=2))
    best={k.replace('model__',''):v for k,v in search.best_params_.items()};del search,x_tune,y_tune;gc.collect()
    print(f'Best training-only CV parameters: {best}',flush=True)
    prep=preprocessor();x=np.asarray(prep.fit_transform(frame(train)),dtype=np.float32);y=train.Is_laundering.to_numpy()
    print(f'Train class counts: normal={int((y==0).sum()):,}; positive={int(y.sum()):,}',flush=True)
    sampler=SMOTENC(categorical_features=list(range(len(CATEGORICAL))),sampling_strategy=args.sampling_ratio,random_state=SEED,k_neighbors=5)
    print('Applying SMOTENC to training rows only...',flush=True)
    x_os,y_os=sampler.fit_resample(x,y);x_os=np.asarray(x_os,dtype=np.float32)
    resampling={'method':'SMOTENC','sampling_strategy':args.sampling_ratio,'original_rows':len(y),'resampled_rows':len(y_os),'original_positives':int(y.sum()),'resampled_positives':int(y_os.sum())}
    del sampler,x;gc.collect()
    x_select=np.asarray(prep.transform(frame(selection)),dtype=np.float32)
    candidates=[];winner=None;winner_ap=-1
    for name in ('smotenc','weighted'):
        if name=='smotenc':sample_x,sample_y,weight=x_os,y_os,1.
        else:
            del x_os,y_os;gc.collect()
            sample_x=np.asarray(prep.transform(frame(train)),dtype=np.float32);sample_y=y;weight=float((y==0).sum()/y.sum())
        print(f'Training full-data candidate {name}...',flush=True)
        model=XGBClassifier(**best,n_estimators=800,early_stopping_rounds=50,n_jobs=4,random_state=SEED,eval_metric='aucpr',subsample=.85,colsample_bytree=.9,tree_method='hist',scale_pos_weight=weight)
        model.fit(sample_x,sample_y,eval_set=[(x_select,selection.Is_laundering)],verbose=100)
        pred=model.predict_proba(x_select)[:,1];ap_score=float(average_precision_score(selection.Is_laundering,pred))
        candidates.append({'name':name,'selection_average_precision':ap_score,'selection_roc_auc':float(roc_auc_score(selection.Is_laundering,pred)),'best_iteration':int(model.best_iteration),'scale_pos_weight':weight})
        joblib.dump(model,args.output_dir/f'{name}-candidate.joblib')
        if ap_score>winner_ap:winner=model;winner_ap=ap_score;winner_name=name
        del sample_x,sample_y;gc.collect()
    print(f'Selected {winner_name} using first validation window only',flush=True)
    calibration_scores=winner.predict_proba(prep.transform(frame(calibration)))[:,1]
    threshold,f1_threshold=choose_threshold(calibration.Is_laundering,calibration_scores,args.target_recall)
    validation_scores=winner.predict_proba(prep.transform(frame(validation)))[:,1]
    test_scores=winner.predict_proba(prep.transform(frame(test)))[:,1]
    test_result=evaluate(test.Is_laundering,test_scores,threshold)
    report={'model':'Notebook-inspired XGBoost AML v2','dataset':'https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml','notebook':'https://www.kaggle.com/code/gbiamgaurav/aml-prediction','notebook_version':5,
        'input_sha256':file_hash(args.csv),'input_rows':len(df),'subset_note':'Full input file; tuning uses a training-only sample; final candidates use every chronological training row',
        'excluded_leakage_columns':['Is_laundering (target only)','Laundering_type','Sender_account','Receiver_account','absolute year'],
        'features':FEATURES,'categorical_domain':domains,'split':'Same chronological 60/20/20 split as v1; validation subdivided for selection and threshold; no synthetic rows in validation/test',
        'time_ranges':ranges,'tuning_rows':args.tuning_rows,'tuning_results':tuning_results,'best_params':best,'candidate_comparison':candidates,'selected_candidate':winner_name,'resampling':resampling,
        'threshold':threshold,'threshold_selection':f'Highest calibration-window precision with recall >= {args.target_recall:.0%}; target adopted from notebook; test never used for tuning',
        'calibration':evaluate(calibration.Is_laundering,calibration_scores,threshold),'validation':evaluate(validation.Is_laundering,validation_scores,threshold),'test':test_result,
        'f1_operating_point':{'threshold':f1_threshold,'calibration':evaluate(calibration.Is_laundering,calibration_scores,f1_threshold),'test':evaluate(test.Is_laundering,test_scores,f1_threshold)},
        'notebook_corrections':['Exclude label-derived Laundering_type','Exclude raw account IDs unavailable at statement inference','Full file instead of notebook 100,000-row sample','Temporal CV with preprocessing and SMOTENC inside each fold','Use SMOTENC for categorical values, not fractional category SMOTE','Never resplit oversampled rows to create test data','Choose threshold on validation, not test','Use average precision for imbalanced model selection; report ROC-AUC too'],
        'limitations':'Synthetic benchmark; scores are uncalibrated. Recall-oriented threshold can increase false alerts. Calendar features and India/INR payment mappings can shift outside training conditions; no claim of real-world fraud accuracy.',
        'elapsed_seconds':round(time.time()-started,2)}
    bundle={'model':winner,'preprocessor':prep,'threshold':threshold,'features':FEATURES,'schema_version':2,'metadata':{'notebook':report['notebook'],'selected_candidate':winner_name,'threshold_policy':report['threshold_selection']}}
    candidate=args.output_dir/'aml.joblib';joblib.dump(bundle,candidate,compress=3)
    loaded=joblib.load(candidate);probe=frame(test.iloc[:32]);expected=winner.predict_proba(prep.transform(probe))
    np.testing.assert_allclose(expected,loaded['model'].predict_proba(loaded['preprocessor'].transform(probe)))
    (args.output_dir/'aml-metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'candidate':str(candidate),'selected_candidate':winner_name,'threshold':threshold,'test':test_result,'test_at_f1_threshold':report['f1_operating_point']['test'],'elapsed_seconds':report['elapsed_seconds']},indent=2),flush=True)

if __name__=='__main__':main()
