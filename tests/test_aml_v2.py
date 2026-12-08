from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from ledgerlens import aml
from ledgerlens.aml_features import CATEGORICAL,FEATURES,engineer
from scripts.train_aml_v2 import frame,preprocessor,choose_threshold
from scripts.promote_aml import json_safe

def raw():
    return pd.DataFrame({
        'Payment_currency':['Indian rupee','UK pounds'], 'Received_currency':['Indian rupee','Euro'],
        'Sender_bank_location':['India','UK'],'Receiver_bank_location':['India','France'],
        'Payment_type':['ACH','Cheque'],'Amount':[1234.56,500.],
        'Date':['2024-01-01','2024-01-07'],'Time':['13:20:00','00:00:00'],
        'Laundering_type':['LABEL_MUST_NOT_LEAK','LABEL_MUST_NOT_LEAK'], 'Is_laundering':[1,0],
        'Sender_account':['private-id','another-id'],
    })

def test_notebook_features_exclude_target_typology_and_ids():
    d=raw();x=frame(d)
    assert list(x.columns)==FEATURES
    assert not any(c in x for c in ('Laundering_type','Is_laundering','Sender_account','Year'))
    d['Laundering_type']='different';d['Is_laundering']=1-d.Is_laundering
    pd.testing.assert_frame_equal(x,frame(d))
    assert x.iloc[0]['month']==1 and x.iloc[0]['iso_week']==1
    assert x.iloc[0]['same_country']==1 and x.iloc[1]['same_country']==0
    assert x.iloc[1]['is_weekend']==1

def test_training_and_statement_inference_features_match(monkeypatch):
    expected=frame(raw().iloc[:1])
    class Prep:
        def transform(self,actual):
            pd.testing.assert_frame_equal(expected,actual,check_dtype=False,atol=1e-6)
            return actual
    class Model:
        def predict_proba(self,x):return np.array([[.2,.8]])
    monkeypatch.setattr(aml,'load_bundle',lambda:({'model':Model(),'preprocessor':Prep(),'threshold':.7,'features':FEATURES},'v2-test'))
    result=aml.score([dict(id='tx',date='2024-01-01',description='UPI/DR/TEST',timestamp_raw='01/01/2024 01:20:00 PM',debit_paise=123456,credit_paise=0)],{'currency':'INR'})
    assert result[0]['flagged']

def test_preprocessing_supports_unknown_categories_and_missing_time():
    prep=preprocessor().fit(frame(raw()))
    test=frame(raw().iloc[:1]);test.loc[0,'Payment_type']='__unknown__'
    test.loc[0,['hour','hour_sin','hour_cos']]=np.nan
    transformed=prep.transform(test)
    assert transformed.shape==(1,len(FEATURES)) and np.isfinite(transformed).all()
    assert transformed[0,CATEGORICAL.index('Payment_type')]==-1

def test_threshold_recall_target_uses_supplied_validation_labels():
    y=np.array([0,1,0,1,0,1]);scores=np.array([.1,.2,.3,.7,.5,.9])
    threshold,_=choose_threshold(y,scores,target_recall=.87)
    assert np.mean(scores[y==1]>=threshold)>=.87

def test_bundle_cache_refreshes_when_artifact_is_replaced(tmp_path,monkeypatch):
    path=tmp_path/'aml.joblib';joblib.dump({'marker':1},path)
    monkeypatch.setattr(aml,'MODEL_PATH',path)
    first,first_hash=aml.load_bundle()
    candidate=tmp_path/'new.joblib';joblib.dump({'marker':222},candidate);candidate.replace(path)
    second,second_hash=aml.load_bundle()
    assert first['marker']==1 and second['marker']==222 and first_hash!=second_hash

def test_saved_legacy_artifact_keeps_working(monkeypatch):
    monkeypatch.setattr(aml,'MODEL_PATH',Path('models/archive/aml-v1.joblib'))
    result=aml.score([dict(id='legacy',date='2024-01-01',description='UNMAPPED',debit_paise=10000,credit_paise=0)],{'currency':'INR'})
    assert 0<=result[0]['model_score']<=1

def test_model_metadata_stays_json_serializable_for_metrics_api():
    import json
    cleaned=json_safe({'params':{'missing':float('nan')},'scores':[.1,float('inf')]})
    assert json.loads(json.dumps(cleaned,allow_nan=False))=={'params':{'missing':None},'scores':[.1,None]}
