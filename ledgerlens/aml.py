"""Source-currency statement adapter for the full-dataset SAML-D model."""
import hashlib
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from ledgerlens.aml_features import engineer
from ledgerlens.currency import resolve_currency,scale,SAML_CURRENCIES,country_name
from ledgerlens.international import financial_text,unicode_text

MODEL_PATH=Path('models/aml.joblib')
FEATURES=['Payment_currency','Received_currency','Sender_bank_location','Receiver_bank_location','Payment_type','log_amount','hour','day_of_week']

def load_bundle():
    path=Path(MODEL_PATH);stat=path.stat()
    return _load_bundle(str(path.resolve()),stat.st_mtime_ns,stat.st_size)

@lru_cache(maxsize=1)
def _load_bundle(path,mtime_ns,size):
    return joblib.load(path),hashlib.sha256(Path(path).read_bytes()).hexdigest()

def payment_type(tx):
    text=financial_text(tx['description']).upper()
    if any(s in text for s in ('WITHDRAWAL','ATM WDL','CASH WDL')):return 'Cash Withdrawal','Explicit withdrawal narration'
    if tx['credit_paise'] and ('CASH' in text or 'BNA' in text):return 'Cash Deposit','Cash credit narration'
    if re.search(r'\b(CHQ|CHEQUE|CLG)\b',text):return 'Cheque','Cheque/clearing narration'
    if 'CREDIT CARD' in text:return 'Credit card','Explicit credit-card narration'
    if 'DEBIT CARD' in text:return 'Debit card','Explicit debit-card narration'
    if re.search(r'\b(UPI|NEFT|RTGS|IMPS|NACH|ECS|ACH)\b',text):return 'ACH','Adapter: Indian domestic transfer rails represented by the model’s ACH category'
    return '__unknown__','Unmapped payment narration; categorical encoder uses its trained unknown-value handling'

def source_hour(tx):
    raw=unicode_text(tx.get('timestamp_raw',''))
    match=re.search(r'\b(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(AM|PM)?\b',raw,re.I)
    if not match:return np.nan,'Not printed; hour is missing, not imputed'
    hour,minute,second=int(match[1]),int(match[2]),int(match[3] or 0)
    ampm=(match[4] or '').upper()
    if minute>59 or second>59 or (ampm and not 1<=hour<=12) or (not ampm and hour>23):return np.nan,'Invalid printed time; hour is missing'
    if ampm:hour=hour%12+(12 if ampm=='PM' else 0)
    return hour,'Parsed from printed transaction timestamp'

def score(transactions,account):
    currency=resolve_currency(account.get('currency'))
    country=country_name(account.get('country'))
    if country=='__unknown__' and currency=='INR' and account.get('schema_version',1)==1:country='India'  # Legacy records retain their previously declared scope.
    bundle,version=load_bundle()
    records=[];evidence=[]
    for tx in transactions:
        payment,mapping=payment_type(tx);hour,time_source=source_hour(tx)
        amount=(tx['credit_paise']+tx['debit_paise'])/scale(currency)
        payment_currency=resolve_currency(tx.get('payment_currency',currency));received_currency=resolve_currency(tx.get('received_currency',currency))
        legacy=account.get('schema_version',1)==1
        sender_default=country if legacy or tx['debit_paise'] else '__unknown__'
        receiver_default=country if legacy or tx['credit_paise'] else '__unknown__'
        sender=country_name(tx.get('sender_country',sender_default));receiver=country_name(tx.get('receiver_country',receiver_default))
        records.append(dict(Payment_currency=SAML_CURRENCIES.get(payment_currency,'__unknown__'),Received_currency=SAML_CURRENCIES.get(received_currency,'__unknown__'),Sender_bank_location=sender,Receiver_bank_location=receiver,Payment_type=payment,
            log_amount=float(np.log1p(amount)),hour=hour,day_of_week=datetime.fromisoformat(tx['date']).weekday()))
        evidence.append({'geography':f'Sender {sender}; receiver {receiver}. Account/document metadata or legacy declared scope; missing countries stay unknown.',
            'currency':f'Account {currency}; payment {payment_currency}; received {received_currency}. Unspecified sides use account billing currency as an explicit adapter assumption; actual counterparty currency is not established. No FX conversion.',
            'currency_code':currency,'minor_unit':account.get('minor_unit',len(str(scale(currency)))-1),'sender_country':sender,'receiver_country':receiver,
            'payment_type':payment,'payment_mapping':mapping,'hour':None if np.isnan(hour) else int(hour),'time_source':time_source,
            'amount_paise':tx['credit_paise']+tx['debit_paise'],'date':tx['date']})
    if not records:return []
    frame=pd.DataFrame(records,columns=FEATURES)
    for name in ('log_amount','hour','day_of_week'):frame[name]=frame[name].astype('float32')
    required=bundle.get('features',FEATURES)
    if any(name not in frame for name in required):
        frame=engineer(frame,[tx['date'] for tx in transactions])
    frame=frame[required]
    predictions=bundle['model'].predict_proba(bundle['preprocessor'].transform(frame))[:,1]
    threshold=float(bundle['threshold'])
    return [{'transaction_id':tx['id'],'model_version':version,'model_score':float(value),'threshold':threshold,'flagged':bool(value>=threshold),
        'label':'Potential AML risk — analyst review required' if value>=threshold else 'Below model alert threshold',
        'input_evidence':ev,'limitations':'Full SAML-D synthetic benchmark model applied to source-currency statement inputs. Missing countries, times and unsupported categories reduce input coverage. Score is uncalibrated; below threshold does not establish that a transaction is legitimate.'}
        for tx,value,ev in zip(transactions,predictions,evidence)]
