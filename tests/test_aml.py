import numpy as np
import pytest
from ledgerlens import aml,store

def transaction(description='UPI/DR/123456789012/TEST',timestamp='01-01-2024 13:20:00'):
    return {'id':'test-tx','date':'2024-01-01','description':description,'timestamp_raw':timestamp,'debit_paise':123456,'credit_paise':0}

def test_india_features_are_explicit_and_amount_is_in_rupees(monkeypatch):
    class Preprocessor:
        def transform(self,frame):
            row=frame.iloc[0]
            assert row['Sender_bank_location']==row['Receiver_bank_location']=='India'
            assert row['Payment_currency']==row['Received_currency']=='Indian rupee'
            assert row['Payment_type']=='ACH'
            assert row['log_amount']==pytest.approx(np.log1p(1234.56))
            assert row['hour']==13 and row['day_of_week']==0
            return frame
    class Model:
        def predict_proba(self,frame):return np.array([[.01,.99]])
    monkeypatch.setattr(aml,'load_bundle',lambda:({'model':Model(),'preprocessor':Preprocessor(),'threshold':.96},'test-model'))
    result=aml.score([transaction()],{'currency':'INR'})[0]
    assert result['flagged'] and result['model_score']==.99
    assert 'Adapter:' in result['input_evidence']['payment_mapping']

@pytest.mark.parametrize('raw,expected',[('01/01/2024 12:20:00 AM',0),('01/01/2024 12:20:00 PM',12),('01/01/2024 01:20:00 PM',13),('01-01-2024 23:59:00',23)])
def test_printed_time_parsing(raw,expected):assert aml.source_hour(transaction(timestamp=raw))[0]==expected

def test_missing_time_and_unknown_rail_are_not_fabricated():
    t=transaction('UNSPECIFIED PAYMENT',timestamp='')
    assert np.isnan(aml.source_hour(t)[0])
    assert aml.payment_type(t)[0]=='__unknown__'

def test_unsupported_or_ambiguous_currency_requires_confirmation():
    with pytest.raises(ValueError):aml.score([transaction()],{'currency':'$'})

def test_model_incident_is_idempotent_and_closed_status_preserved(tmp_path,monkeypatch):
    monkeypatch.setattr(store,'DB_PATH',str(tmp_path/'db.sqlite'));store.init()
    with store.connect() as c:c.execute('INSERT INTO statements(id,filename,source_path,payload) VALUES(?,?,?,?)',('sid','test.json','test.json','{}'))
    assessment={'transaction_id':'tid','model_version':'model-v1','model_score':.99,'threshold':.96,'flagged':True}
    store.save_aml('sid',[assessment]);store.save_aml('sid',[assessment])
    with store.connect() as c:
        assert c.execute('SELECT count(*) FROM incidents').fetchone()[0]==1
        c.execute("UPDATE incidents SET status='closed'")
    store.save_aml('sid',[assessment])
    with store.connect() as c:assert c.execute('SELECT status FROM incidents').fetchone()[0]=='closed'
    assert store.load_aml('sid')['tid']['model_score']==.99

def test_actual_full_dataset_model_scores_missing_time():
    result=aml.score([transaction(timestamp='')],{'currency':'INR'})[0]
    assert 0<=result['model_score']<=1
    assert result['input_evidence']['hour'] is None
