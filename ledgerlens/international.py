"""Unicode-aware statement labels and financial narration normalization."""
import re
import unicodedata
from functools import lru_cache

def unicode_text(value):
    text=unicodedata.normalize('NFKC',str(value or ''))
    result=[]
    for c in text:
        if unicodedata.category(c)=='Cf':continue
        if unicodedata.category(c)=='Mn' and ('ARABIC' in unicodedata.name(c,'')):continue
        if c=='ـ':continue
        try:result.append(str(unicodedata.decimal(c)))
        except (TypeError,ValueError):result.append(c)
    return ''.join(result).replace('\u00a0',' ').replace('\u202f',' ')

def label_text(value):
    return re.sub(r'[^\w]+',' ',unicode_text(value).casefold()).strip()

LABELS={
 'date':['txn date','transaction date','txn posted date','date','التاريخ','تاريخ المعاملة','تاريخ العملية','تاريخ القيد','तारीख','दिनांक'],
 'value_date':['value date','تاريخ القيمة','मूल्य तिथि'],
 'description':['description','narration','particulars','details','الوصف','البيان','التفاصيل','وصف العملية','विवरण'],
 'debit':['debit','withdrawal','withdrawals','مدين','المدين','سحب','المسحوبات','خصم','مبلغ الخصم','नामे'],
 'credit':['credit','deposit','deposits','دائن','الدائن','إيداع','ايداع','الايداعات','مبلغ الايداع','जमा'],
 'balance':['balance','available balance','running balance','الرصيد','الرصيد المتاح','शेष'],
 'direction':['cr/dr','dr/cr','مدين دائن','دائن مدين'],
 'amount':['transaction amount','amount','المبلغ','مبلغ المعاملة','राशि'],
 'reference':['transaction id','cheque no','reference','reference no','رقم المعاملة','المرجع','رقم المرجع','رقم الشيك','संदर्भ'],
 'holder':['account holders name','account holder','account holder name','اسم صاحب الحساب','اسم العميل','صاحب الحساب','खाताधारक'],
 'account_number':['account number','account no','رقم الحساب','खाता संख्या'],
 'currency':['account currency','currency','العملة','عملة الحساب','मुद्रा'],
 'period':['searched by','period','statement period','الفترة','فترة الكشف','فترة الحساب','अवधि'],
 'opening_balance':['opening balance','الرصيد الافتتاحي','الرصيد االفتتاحي','رصيد افتتاحي','प्रारंभिक शेष'],
 'closing_balance':['closing balance','الرصيد الختامي','رصيد ختامي','अंतिम शेष'],
 'country':['bank country','country','بلد البنك','الدولة','देश'],
}

def variants(value):
    norm=label_text(value)
    return {norm,norm[::-1],' '.join(word[::-1] for word in norm.split())}

@lru_cache(maxsize=512)
def canonical_label(value):
    candidates=variants(value)
    # Longer phrases first: opening balance must not become plain balance.
    aliases=sorted(((label_text(alias),key) for key,items in LABELS.items() for alias in items),key=lambda x:len(x[0]),reverse=True)
    for alias,key in aliases:
        if any(candidate==alias or candidate.replace(' ','')==alias.replace(' ','') or re.search(r'(?<!\w)'+re.escape(alias)+r'(?!\w)',candidate) for candidate in candidates):return key
    return None

LEXICON={
 'salary':['راتب','الراتب','رواتب','أجر','اجور','वेतन','तनख्वाह','salaire','salario','nómina'],
 'invoice receipt':['دفعة عميل','مدفوعات العملاء','فاتورة مبيعات','تحصيل مبيعات','ايرادات مبيعات','ग्राहक भुगतान','बिक्री प्राप्ति'],
 'own account transfer':['تحويل بين حساباتي','تحويل لحسابي','تحويل ذاتي','स्वयं हस्तांतरण','अपने खाते'],
 'refund reversal':['استرداد','إرجاع','ارجاع','عكس القيد','إلغاء المعاملة','الغاء المعاملة','वापसी','प्रतिवर्तन','remboursement'],
 'loan repayment emi':['قسط قرض','سداد قرض','اقساط','ऋण किस्त','ऋण भुगतान'],
 'loan disbursement':['صرف قرض','منح قرض','تمويل قرض','ऋण वितरण'],
 'rent bill utility':['إيجار','ايجار','كهرباء','مياه','فاتورة','رسوم','اشتراك','किराया','बिजली','शुल्क','loyer'],
 'cash deposit':['ايداع نقدي','إيداع نقدي','नकद जमा'],
 'cash withdrawal':['سحب نقدي','سحب صراف','نकद निकासी'],
 'cheque':['شيك','चेक'],
 'credit card':['بطاقة ائتمان','بطاقة ائتمانية','क्रेडिट कार्ड'],
 'debit card':['بطاقة خصم','بطاقة مدين','डेबिट कार्ड'],
 'insufficient funds returned':['رصيد غير كاف','عدم كفاية الرصيد','شيك مرتجع','अपर्याप्त शेष'],
}

@lru_cache(maxsize=1)
def _lexicon():return [(marker,[label_text(term) for term in terms]) for marker,terms in LEXICON.items()]

def financial_text(value):
    original=unicode_text(value)
    if original.isascii():
        latin={'salaire':'salary','salario':'salary','loyer':'rent bill utility','remboursement':'refund reversal'}
        markers=[marker for term,marker in latin.items() if re.search(r'\b'+term+r'\b',original.casefold())]
        return original+(' '+' '.join(markers) if markers else '')
    forms=variants(original)
    markers=[]
    for marker,terms in _lexicon():
        if any(any(term in form for form in forms) for term in terms):markers.append(marker)
    return original+' '+' '.join(markers)

def script_language(value):
    text=unicode_text(value)
    if re.search(r'[\u0600-\u06ff]',text):return 'ar'
    if re.search(r'[\u0900-\u097f]',text):return 'hi'
    if re.search(r'[A-Za-z]',text):return 'en'
    return 'und'
