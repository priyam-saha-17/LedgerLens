"""Exact source-currency parsing; no FX conversion and no ambiguous-symbol guesses."""
from decimal import Decimal
import re
from babel.core import get_global
from babel.numbers import get_currency_precision
from ledgerlens.international import unicode_text

SYMBOLS={'₹':'INR','US$':'USD','د.إ':'AED','د.إ.':'AED','دإ':'AED','€':'EUR','£':'GBP','JP¥':'JPY','CN¥':'CNY','ر.س':'SAR','ر.ق':'QAR','د.ك':'KWD','د.ب':'BHD','ر.ع':'OMR','ر.ع.':'OMR','रुपये':'INR',
    'درهم إماراتي':'AED','درهم اماراتي':'AED','دولار أمريكي':'USD','دولار امريكي':'USD','روبية هندية':'INR','ريال سعودي':'SAR'}
AMBIGUOUS={'$':{'USD','CAD','AUD','SGD','HKD','NZD'},'¥':{'JPY','CNY'},'Rs':{'INR','PKR','LKR','NPR'},'Rs.':{'INR','PKR','LKR','NPR'},'Dhs':{'AED','MAD'},'DH':{'AED','MAD'}}
SAML_CURRENCIES={'INR':'Indian rupee','AED':'Dirham','USD':'US dollar','EUR':'Euro','GBP':'UK pounds','TRY':'Turkish lira','CHF':'Swiss franc','PKR':'Pakistani rupee','NGN':'Naira','JPY':'Yen','MAD':'Moroccan dirham','MXN':'Mexican Peso','ALL':'Albanian lek'}
COUNTRIES={'IN':'India','INDIA':'India','AE':'UAE','UAE':'UAE','UNITED ARAB EMIRATES':'UAE','الإمارات':'UAE','الامارات':'UAE','US':'USA','USA':'USA','UNITED STATES':'USA','GB':'UK','UK':'UK','UNITED KINGDOM':'UK','FR':'France','DE':'Germany','JP':'Japan','PK':'Pakistan','TR':'Turkey','CH':'Switzerland','NG':'Nigeria','ES':'Spain','IT':'Italy','MA':'Morocco','AT':'Austria','MX':'Mexico','AL':'Albania','NL':'Netherlands'}

def country_name(value):
    if not value:return '__unknown__'
    value=unicode_text(value).strip();return COUNTRIES.get(value.upper(),value)

def currency_codes(value):
    text=unicode_text(value);codes=set()
    for code in re.findall(r'(?<![A-Za-z])([A-Z]{3})(?![A-Za-z])',text.upper()):
        if code in get_global('all_currencies'):codes.add(code)
    for symbol,code in SYMBOLS.items():
        if symbol in text:codes.add(code)
    return codes

def resolve_currency(value=None,override=None):
    codes=currency_codes(value or '')
    if override:
        selected=unicode_text(override).strip().upper()
        if selected not in get_global('all_currencies'):raise ValueError('Provide a valid ISO currency code, for example AED or USD')
        if codes and codes!={selected}:raise ValueError(f'Currency override {selected} conflicts with printed currency {sorted(codes)}')
        if value and not codes:
            for symbol,choices in AMBIGUOUS.items():
                if symbol in unicode_text(value) and selected not in choices:
                    raise ValueError(f'Currency override {selected} conflicts with printed symbol {symbol}')
        return selected
    if len(codes)==1:return next(iter(codes))
    if len(codes)>1:raise ValueError(f'Multiple source currencies found: {sorted(codes)}; select the account currency')
    if value and any(symbol in unicode_text(value) for symbol in AMBIGUOUS):raise ValueError('Ambiguous currency symbol; confirm an ISO code such as USD, AED, or INR')
    raise ValueError('Account currency could not be identified; confirm an ISO currency code')

def precision(currency):return get_currency_precision(currency)
def scale(currency):return 10**precision(currency)

def amount_minor(value,currency,blank=False,number_locale='auto'):
    if value is None or str(value).strip() in ('','-','—'):
        if blank:return 0
        raise ValueError('Required monetary value is missing')
    text=unicode_text(value).strip()
    printed=currency_codes(text)
    if printed and printed!={currency}:raise ValueError(f'Monetary value has currency {sorted(printed)} but account currency is {currency}')
    # Strip only recognized codes/symbols, retaining unknown OCR letters as errors.
    for code in printed:text=re.sub(re.escape(code),'',text,flags=re.I)
    for symbol in sorted(SYMBOLS,key=len,reverse=True):text=text.replace(symbol,'')
    for symbol,choices in sorted(AMBIGUOUS.items(),key=lambda x:len(x[0]),reverse=True):
        if currency in choices:text=text.replace(symbol,'')
    text=text.strip().replace('−','-').replace('٬',',').replace('٫','.')
    negative=text.startswith('(') and text.endswith(')')
    if negative:text='-'+text[1:-1]
    text=re.sub(r'\s+','',text)
    if number_locale in ('de','fr','decimal_comma') or ('.' in text and ',' in text and text.rfind(',')>text.rfind('.')):
        text=text.replace('.','').replace(',','.')
    else:
        if ',' in text:
            integer=text.lstrip('-').split('.')[0]
            if not re.fullmatch(r'\d{1,3}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+',integer):
                if text.count(',')==1 and len(text.split(',')[1])==precision(currency):text=text.replace(',','.')
                else:raise ValueError(f'Ambiguous digit grouping: {value!r}')
            else:text=text.replace(',','')
    if not re.fullmatch(r'-?\d+(?:\.\d+)?',text):raise ValueError(f'Ambiguous monetary value: {value!r}')
    result=Decimal(text)*scale(currency)
    if result!=result.to_integral_value():raise ValueError(f'Amount has more than {precision(currency)} decimal places for {currency}')
    return int(result)
