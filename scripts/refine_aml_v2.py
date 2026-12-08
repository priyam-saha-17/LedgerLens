"""Validation-selected encoder/depth/weight ablations after notebook reproduction.
The original temporal test is a reused benchmark, not a new independent test.
"""
import gc
import json
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,RobustScaler
from sklearn.metrics import average_precision_score,roc_auc_score
from xgboost import XGBClassifier
from scripts.train_aml_v2 import frame,evaluate,choose_threshold,CATEGORICAL,NUMERIC,FEATURES,file_hash

def main():
    started=time.time();out=Path('.runtime/aml-v2-refined');out.mkdir(exist_ok=True)
    cols=CATEGORICAL+['Amount','Date','Time','Is_laundering']
    df=pd.read_csv('data/SAML-D.csv',usecols=cols,dtype={**{c:'category' for c in CATEGORICAL+['Date','Time']},'Amount':'float32','Is_laundering':'int8'})
    df['timestamp']=pd.to_datetime(df.Date.astype(str)+' '+df.Time.astype(str));df.sort_values('timestamp',kind='stable',inplace=True)
    times=np.sort(df.timestamp.unique());first=times[int(len(times)*.6)];second=times[int(len(times)*.8)]
    train=df[df.timestamp<first];val=df[(df.timestamp>=first)&(df.timestamp<second)];test=df[df.timestamp>=second]
    val_times=np.sort(val.timestamp.unique());middle=val_times[len(val_times)//2];selection=val[val.timestamp<middle];cal=val[val.timestamp>=middle]
    report=json.loads(Path('.runtime/aml-v2-run/aml-metrics.json').read_text())
    prep=ColumnTransformer([
        ('categorical',OneHotEncoder(handle_unknown='ignore',dtype=np.float32),CATEGORICAL),
        ('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',RobustScaler())]),NUMERIC),
    ])
    print(f'Encoding all {len(train):,} original training rows for full-data ablations...',flush=True)
    x=prep.fit_transform(frame(train));y=train.Is_laundering.to_numpy();xs=prep.transform(frame(selection))
    candidates=list(report['candidate_comparison']);best_ap=-1;winner=None;winner_prep=None;winner_name=None
    # Notebook variants remain eligible; compare on exactly the same selection window.
    ordinal=joblib.load('.runtime/aml-v2-run/aml.joblib')['preprocessor']
    ordinal_xs=ordinal.transform(frame(selection))
    for name in ('smotenc','weighted'):
        model=joblib.load(f'.runtime/aml-v2-run/{name}-candidate.joblib')
        score=float(average_precision_score(selection.Is_laundering,model.predict_proba(ordinal_xs)[:,1]))
        if score>best_ap:winner=model;winner_prep=ordinal;winner_name=name;best_ap=score
    del ordinal_xs;gc.collect()
    specs=[('onehot_depth8_weight32',8,32.),('onehot_depth12_weight16',12,16.),('onehot_depth8_unweighted',8,1.),('onehot_depth8_weighted',8,float((y==0).sum()/y.sum()))]
    for name,depth,weight in specs:
        print(f'Training {name}...',flush=True)
        model=XGBClassifier(n_estimators=1000,early_stopping_rounds=60,max_depth=depth,learning_rate=.08,scale_pos_weight=weight,
            subsample=.85,colsample_bytree=.9,n_jobs=4,random_state=4242,eval_metric='aucpr',tree_method='hist')
        model.fit(x,y,eval_set=[(xs,selection.Is_laundering)],verbose=100)
        scores=model.predict_proba(xs)[:,1];ap=float(average_precision_score(selection.Is_laundering,scores))
        record={'name':name,'selection_average_precision':ap,'selection_roc_auc':float(roc_auc_score(selection.Is_laundering,scores)),'best_iteration':int(model.best_iteration),'max_depth':depth,'scale_pos_weight':weight}
        candidates.append(record);joblib.dump(model,out/f'{name}.joblib')
        (out/'candidate-progress.json').write_text(json.dumps(candidates,indent=2))
        print(json.dumps(record),flush=True)
        if ap>best_ap:winner=model;winner_prep=prep;winner_name=name;best_ap=ap
        gc.collect()
    del x,xs;gc.collect()
    cal_scores=winner.predict_proba(winner_prep.transform(frame(cal)))[:,1]
    recall_threshold,f1_threshold=choose_threshold(cal.Is_laundering,cal_scores,.87)
    val_scores=winner.predict_proba(winner_prep.transform(frame(val)))[:,1]
    test_scores=winner.predict_proba(winner_prep.transform(frame(test)))[:,1]
    report.update(model='Notebook-inspired XGBoost AML v2 — validation-selected ablations',selected_candidate=winner_name,candidate_comparison=candidates,
        threshold=f1_threshold,threshold_selection='Maximum F1 on separate chronological calibration window; 87% recall operating point retained as diagnostic because of false-alert volume',
        calibration=evaluate(cal.Is_laundering,cal_scores,f1_threshold),validation=evaluate(val.Is_laundering,val_scores,f1_threshold),test=evaluate(test.Is_laundering,test_scores,f1_threshold),
        recall_operating_point={'threshold':recall_threshold,'calibration':evaluate(cal.Is_laundering,cal_scores,recall_threshold),'test':evaluate(test.Is_laundering,test_scores,recall_threshold)},
        f1_operating_point={'threshold':f1_threshold,'calibration':evaluate(cal.Is_laundering,cal_scores,f1_threshold),'test':evaluate(test.Is_laundering,test_scores,f1_threshold)},
        benchmark_note='The same historical test benchmark has been inspected for earlier models; not a new independent final evaluation. Candidate selection and threshold fitting use validation only.',
        refinement_elapsed_seconds=round(time.time()-started,2),final_params={k:None if isinstance(v,float) and not np.isfinite(v) else v for k,v in winner.get_params().items()})
    report['limitations']='Synthetic, reused temporal benchmark; no calibrated probabilities or real-world fraud validation. Calendar features and India/INR payment mappings may shift. High recall can generate excessive false alerts.'
    bundle={'model':winner,'preprocessor':winner_prep,'threshold':f1_threshold,'features':FEATURES,'schema_version':2,
        'metadata':{'notebook':report['notebook'],'selected_candidate':winner_name,'threshold_policy':report['threshold_selection']}}
    joblib.dump(bundle,out/'aml.joblib',compress=3);(out/'aml-metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'selected_candidate':winner_name,'selection_average_precision':best_ap,'threshold':f1_threshold,'test':report['test'],'recall_diagnostic':report['recall_operating_point']['test']},indent=2),flush=True)

if __name__=='__main__':main()
