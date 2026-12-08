from ledgerlens.analysis import monthly_analysis

def tx(id,date,category,credit=0,debit=0,description='Test',balance=0):
    return dict(id=id,date=date,category=category,credit_paise=credit,debit_paise=debit,description=description,balance_paise=balance,needs_review=False)

def test_transfers_loans_and_reversals_do_not_inflate_income():
    rows=[tx('salary','2024-01-01','salary',credit=5000000),tx('transfer','2024-01-02','internal_transfers',credit=5000000),tx('loan','2024-01-03','loan_disbursements',credit=10000000),tx('refund','2024-01-04','refunds_reversals',credit=10000)]
    a=monthly_analysis(rows,{}, {'status':'passed'})
    assert a['totals']['credits_paise']==20010000
    assert a['totals']['estimated_income_paise']==5000000
    assert len(a['months'][0]['income_excluded'])==3

def test_paired_credit_reversal_excludes_original_credit():
    rows=[tx('income','2024-01-01','business_receipts',credit=50000,description='UPI/CR/123456789012'),tx('reversed','2024-01-02','refunds_reversals',debit=50000,description='REVERSAL 123456789012')]
    a=monthly_analysis(rows,{}, {'status':'passed'})
    assert a['totals']['estimated_income_paise']==0 and rows[0]['paired_transaction_id']=='reversed'

def test_missing_month_is_not_zero_income():
    a=monthly_analysis([tx('one','2024-01-01','salary',credit=10000),tx('two','2024-03-01','salary',credit=20000)],{'period_start':'2024-01-01','period_end':'2024-03-31'},{'status':'passed'})
    assert a['months_without_transactions']==['2024-02']
    assert len(a['months'])==2

def test_correction_changes_income_without_changing_credits():
    row=tx('one','2024-01-01','salary',credit=5000000)
    a=monthly_analysis([row],{}, {'status':'passed'})
    row['category']='internal_transfers'
    b=monthly_analysis([row],{}, {'status':'passed'})
    assert a['totals']['estimated_income_paise']==5000000 and b['totals']['estimated_income_paise']==0
    assert a['totals']['credits_paise']==b['totals']['credits_paise']

def test_recurring_named_utility_bill_can_change_amount():
    rows=[tx('one','2024-01-09','common_expenses',debit=134760,description='NEFT Dr-123456789012-UTILITY PAYMENT'),tx('two','2024-02-09','common_expenses',debit=335268,description='NEFT Dr-234567890123-UTILITY PAYMENT')]
    a=monthly_analysis(rows,{}, {'status':'passed'})
    assert a['totals']['recurring_obligations_paise']==470028
