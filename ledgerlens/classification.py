import re
from pathlib import Path
import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from ledgerlens.international import financial_text,script_language

CATEGORIES = ['salary','business_receipts','internal_transfers','refunds_reversals','loan_instalments','common_expenses','loan_disbursements','other']
CONCEPTS = {
 'payroll': r'\b(salary|payroll|wages?|sal credit)\b',
 'trade': r'\b(invoice|inv|customer payment|sales|receipt|collection)\b',
 'own_account': r'\b(self|own|my accounts|linked account|sweep)\b',
 'reversal': r'\b(reversal|reversed|refund|reimbursement)\b',
 'repayment': r'\b(emi|instalment|installment|repayment|loan payment)\b',
 'disbursal': r'\b(disbursal|disbursement|loan proceeds|personal loan|release)\b',
 'spending': r'\b(bill|purchase|rent|utility|utilities|subscription|withdrawal|wdl|charges|gst)\b',
}

def normalise(text):
    return re.sub(r'\d+', ' NUM ', financial_text(text).lower())

def features(vectorizer, descriptions, amounts, fit=False):
    texts = [normalise(s) for s in descriptions]
    x = vectorizer.fit_transform(texts) if fit else vectorizer.transform(texts)
    amounts = np.asarray(amounts, dtype=float)
    concepts=np.array([[bool(re.search(pattern,t)) for pattern in CONCEPTS.values()] for t in texts],dtype=float)
    # Constrain the small tree model to stable lexical concepts. The character
    # vocabulary is retained as an audit artefact, not used as a template shortcut.
    return np.column_stack([np.sign(amounts),np.log1p(abs(amounts)),concepts]).astype(np.float32)

def classify(transactions, model_path='models/classifier.joblib',currency='INR',minor_unit=2,language=None):
    if not transactions: return
    if not Path(model_path).exists():
        for tx in transactions:
            tx.update(original_category='other',category='other',confidence=0.0,classification_reason='Model unavailable; manual classification required',needs_review=True)
        return
    bundle = joblib.load(model_path)
    x = features(bundle['vectorizer'],[t['description'] for t in transactions],[(t['credit_paise']-t['debit_paise'])/(10**minor_unit) for t in transactions])
    scores = bundle['model'].predict_proba(x)
    for tx, probs in zip(transactions,scores):
        idx = int(probs.argmax()); category = bundle['classes'][idx]; confidence = float(probs[idx])
        # A narration prediction cannot establish account ownership or genuine income.
        matched=[name for name,pattern in CONCEPTS.items() if re.search(pattern,financial_text(tx['description']).lower())]
        detected=language if language and language!='auto' else script_language(tx['description'])
        tx.update(original_category=category,category=category,confidence=confidence,
            classification_reason=f'XGBoost direction + amount + narration concepts ({", ".join(matched) or "none"}); predicted {category}; score {confidence:.3f}. Synthetic training; score is not a calibrated probability.',
            needs_review=confidence < .8 or category in ('internal_transfers','other') or (detected!='en' and not matched),
            detected_language=detected,classification_currency=currency)
