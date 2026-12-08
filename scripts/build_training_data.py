"""Indian narration adapter over mbazouz's generated customer histories.
Upstream semantic labels are used as gold only, never as model inputs.
"""
import hashlib
import json
import random
from pathlib import Path
import pandas as pd

SEED = 4242
TEMPLATES = {
 'salary': ['NEFT SALARY {name} PAYROLL {ref}', 'IMPS BRN SALARY TRF BY {name}', 'NACH PAY {name} MONTHLY WAGES {ref}', 'NEFT {ref} SAL CREDIT {name}'],
 'business_receipts': ['NEFT Cr-{ref}-{name} INV RECEIPT', 'IMPS CUSTOMER PAYMENT {name} {ref}', 'RTGS SALES COLLECTION {name} {ref}', 'UPI/CR/{ref}/{name}/INVOICE SETTLEMENT'],
 'internal_transfers': ['NEFT SELF TRANSFER TO OWN A/C {ref}', 'IMPS OWN ACCOUNT TRANSFER {ref}', 'TRANSFER BETWEEN MY ACCOUNTS {ref}', 'SWEEP TO LINKED ACCOUNT {ref}'],
 'refunds_reversals': ['REVERSAL UPI/{ref}/{name}', 'REFUND ORDER {ref} {name}', 'REVERSED PAYMENT {ref}', 'REIMBURSEMENT FAILED TXN {ref}'],
 'loan_instalments': ['NACH EMI {name} LOAN {ref}', 'ACH DR LOAN REPAYMENT {ref}', 'ECS INSTALMENT {name} {ref}', 'MANDATE LOAN PAYMENT {ref}'],
 'common_expenses': ['UPI/DR/{ref}/{name}', 'NEFT Dr-{ref}-{name} BILL PAYMENT', 'CARD PURCHASE {name} {ref}', 'NACH {name} REGULAR BILL {ref}'],
 'loan_disbursements': ['LOAN DISBURSAL {name} {ref}', 'NEFT CREDIT PERSONAL LOAN {ref}', 'LENDER LOAN PROCEEDS {name} {ref}', 'LOAN DISBURSEMENT RELEASE {ref}'],
 'other': ['NEFT Cr-{ref}-{name}', 'CASH DEPOSIT {ref}', 'IMPS TRANSFER {name} {ref}', 'UPI/CR/{ref}/{name}'],
}

def gold(row):
    sub = str(row['subcategory']).lower(); cat = str(row['category']).lower()
    if sub == 'pension': return 'other'
    if str(row['is_transfer']).lower() == 'true': return 'internal_transfers'
    if sub in ('freelance','freelance_income','revenu_independant') or 'CLIENT' in row['label'].upper(): return 'business_receipts'
    if str(row['is_salary']).lower() == 'true': return 'salary'
    if sub in ('mortgage','auto_loan','personal_loan','consumer_credit','revolving_credit','credit_immobilier','credit_auto','credit_conso') or row['label'].startswith('DD LOAN'): return 'loan_instalments'
    if row['amount'] < 0: return 'common_expenses'
    return 'other'

def main():
    source = Path('data/generated/upstream/transactions.csv')
    df = pd.read_csv(source, keep_default_na=False)
    rng = random.Random(SEED)
    customers = sorted(df.customer_id.unique()); rng.shuffle(customers)
    splitmap = {c: ('train' if i < len(customers)*.65 else 'validation' if i < len(customers)*.8 else 'test') for i,c in enumerate(customers)}
    records = []
    for _, row in df.iterrows():
        target = gold(row); split = splitmap[row.customer_id]
        # Template 3 is held out of training. Test includes familiar and unseen narration families.
        template = rng.choice([0,1,2] if split == 'train' else [0,1,2,3])
        ref = str(rng.randrange(10**11, 10**12))
        name = rng.choice(['AARAV TRADERS','KAVYA SERVICES','TECH SOLUTIONS','RETAIL STORES','HOUSING RENT','POWER UTILITY','MOBILE BILL','CARD SETTLEMENT'])
        amount = round(abs(float(row.amount))*100, 2) # Explicit synthetic GBP->INR scale, not a live FX rate.
        records.append({'customer_id':row.customer_id, 'date':row.timestamp[:10], 'description':TEMPLATES[target][template].format(name=name,ref=ref),
            'amount': amount if row.amount > 0 else -amount, 'category':target, 'split':split, 'unseen_template':template==3, 'origin':'upstream_indian_adapter'})
    # Missing categories are added as explicit synthetic scenarios, per customer split.
    for c in customers:
        split = splitmap[c]
        for target, sign in [('refunds_reversals',1),('loan_disbursements',1),('loan_instalments',-1),('business_receipts',1),('other',1)]:
            for month in range(1,13):
                template = rng.choice([0,1,2] if split == 'train' else [0,1,2,3])
                actual_sign = rng.choice([-1,1]) if target=='refunds_reversals' else sign
                records.append({'customer_id':c,'date':f'2024-{month:02d}-15','description':TEMPLATES[target][template].format(name='INDIA FINANCE',ref=rng.randrange(10**11,10**12)),
                    'amount':actual_sign*rng.randint(500,250000),'category':target,'split':split,'unseen_template':template==3,'origin':'level1_scenario_extension'})
    out = pd.DataFrame(records); out.to_csv('data/generated/classification.csv', index=False)
    manifest = {'seed':SEED,'upstream_repository':'https://github.com/mbazouz/synthetic-bank-dataset','upstream_commit':'7418fa18ebc261c81a0133ead633d63e84a03cf9',
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'rows':len(out),'class_counts':out.category.value_counts().to_dict(),
        'split_counts':out.split.value_counts().to_dict(),'currency':'INR','amount_scale':100,'note':'Synthetic localisation adapter, not a validated Indian banking simulator; held-out customers and narration family. No real-data accuracy implied.'}
    Path('reports/training-data.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps(manifest,indent=2))

if __name__ == '__main__': main()
