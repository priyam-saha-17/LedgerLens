"""Create tracking notebooks that train the same feature/model contracts as the app."""
from pathlib import Path
import textwrap
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]

def md(s):return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s):return nbf.v4.new_code_cell(textwrap.dedent(s).strip())
SETUP="""
from pathlib import Path
import os, sys, json, hashlib, platform
ROOT=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'ledgerlens/aml.py').exists())
os.chdir(ROOT)
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.runtime/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib, sklearn, xgboost
from IPython.display import display
%matplotlib inline
np.random.seed(4242)
print({'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'xgboost':xgboost.__version__})
def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk:=f.read(1024*1024):h.update(chunk)
    return h.hexdigest()
"""

def classification():
    return [
    md('''# Transaction classification — executed training record

    This notebook trains the application classifier using its shared `features()` function.
    It records provenance, distributions, nine engineered inputs, training, per-class metrics,
    model export, and multilingual inference checks. Original narrations are retained.
    The labels are synthetic; perfect synthetic scores do not establish real-bank accuracy.'''),
    code(SETUP),
    md('## 1. Data provenance and split coverage'),
    code('''
    data_path=ROOT/'data/generated/classification.csv'
    df=pd.read_csv(data_path)
    manifest=json.loads((ROOT/'reports/training-data.json').read_text())
    display(pd.Series({'rows':len(df),'sha256':sha256(data_path),'source':manifest['upstream_repository'],'seed':manifest['seed']}))
    display(pd.crosstab(df['category'],df['split']))
    display(df[['description','amount','category','split']].head(8))
    customers={name:set(df.loc[df.split==name,'customer_id']) for name in ['train','validation','test']}
    assert not(customers['train']&customers['validation'] or customers['train']&customers['test'] or customers['validation']&customers['test'])
    print('Customer separation: PASS')
    '''),
    code('''
    fig,ax=plt.subplots(figsize=(9,4))
    df.category.value_counts().sort_values().plot.barh(ax=ax,color='#397d69')
    ax.set(title='Synthetic training class distribution',xlabel='Records');fig.tight_layout();plt.show()
    '''),
    md('''## 2. Shared feature engineering

    The model uses direction, log absolute amount, and seven financial narration concepts.
    The TF-IDF vocabulary is retained in the legacy bundle for audit compatibility; it is
    not a tree-model input. Arabic/common multilingual terms are normalized by the same
    shared function used by application inference. Unknown narration requires review.'''),
    code('''
    from ledgerlens.classification import features,CONCEPTS,classify
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix,ConfusionMatrixDisplay
    from xgboost import XGBClassifier
    train=df[df.split=='train'];validation=df[df.split=='validation'];test=df[df.split=='test']
    encoder=LabelEncoder().fit(df.category)
    vectorizer=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),max_features=2000,min_df=3,sublinear_tf=True)
    x_train=features(vectorizer,train.description,train.amount,fit=True)
    y_train=encoder.transform(train.category)
    feature_names=['direction','log_absolute_amount',*CONCEPTS]
    display(pd.DataFrame(x_train[:8],columns=feature_names))
    print('Training matrix:',x_train.shape)
    '''),
    md('## 3. Train the application model'),
    code('''
    counts=np.bincount(y_train);weights=len(y_train)/(len(counts)*counts[y_train])
    model=XGBClassifier(n_estimators=80,max_depth=3,learning_rate=.1,subsample=.9,colsample_bytree=1,n_jobs=4,random_state=4242,eval_metric='mlogloss')
    display(pd.Series(model.get_params()).dropna())
    model.fit(x_train,y_train,sample_weight=weights)
    print('Training complete.')
    '''),
    md('## 4. Validation, customer holdout, and unseen narration templates'),
    code('''
    report={'model':'XGBoost multiclass; 7 stable lexical concepts + direction + log amount; 80 trees, depth 3','seed':4242,'classes':encoder.classes_.tolist(),
        'limitations':'Synthetic development benchmark; not independent real-bank validation. Shared multilingual term normalization is not universal semantic translation.'}
    results=[]
    for name,part in [('validation',validation),('test',test),('unseen_template_test',test[test.unseen_template])]:
        truth=encoder.transform(part.category);pred=model.predict(features(vectorizer,part.description,part.amount))
        report[name]={'rows':len(part),'accuracy':float(accuracy_score(truth,pred)),'macro_f1':float(f1_score(truth,pred,average='macro')),
            'per_class':classification_report(truth,pred,target_names=encoder.classes_,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(truth,pred).tolist()}
        results.append({'split':name,**{k:report[name][k] for k in ['rows','accuracy','macro_f1']}})
    display(pd.DataFrame(results).set_index('split'))
    display(pd.DataFrame(report['test']['per_class']).T)
    fig,ax=plt.subplots(figsize=(10,7));ConfusionMatrixDisplay(np.array(report['test']['confusion_matrix']),display_labels=encoder.classes_).plot(ax=ax,xticks_rotation=60,cmap='Greens',colorbar=False)
    ax.set_title('Classification customer holdout');fig.tight_layout();plt.show()
    '''),
    md('## 5. Export the same joblib contract and verify reload'),
    code('''
    bundle={'model':model,'vectorizer':vectorizer,'classes':encoder.classes_.tolist()}
    destination=ROOT/'models/classifier.joblib';archive=ROOT/'models/archive/classifier-before-notebooks.joblib'
    archive.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists() and not archive.exists():archive.write_bytes(destination.read_bytes())
    temporary=destination.with_suffix('.pending');joblib.dump(bundle,temporary);os.replace(temporary,destination)
    loaded=joblib.load(destination)
    np.testing.assert_allclose(model.predict_proba(x_train[:16]),loaded['model'].predict_proba(x_train[:16]))
    (ROOT/'reports/classification-metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print({'artifact':'models/classifier.joblib','keys':list(loaded),'sha256':sha256(destination),'reload':'PASS'})
    '''),
    md('## 6. Same application inference: Arabic, AED, and source preservation'),
    code('''
    examples=[{'id':'ar-salary','date':'2024-01-01','description':'راتب شهري من الشركة','credit_paise':500000,'debit_paise':0},
              {'id':'ar-rent','date':'2024-01-02','description':'إيجار شهري','credit_paise':0,'debit_paise':150000},
              {'id':'ar-refund','date':'2024-01-03','description':'استرداد قيمة مشتريات','credit_paise':25000,'debit_paise':0}]
    classify(examples,currency='AED',minor_unit=2,language='ar')
    display(pd.DataFrame(examples)[['description','category','confidence','detected_language','classification_currency','needs_review']])
    assert examples[0]['category']=='salary'
    print('Original Unicode narrations retained; same classifier used by the upload pipeline.')
    '''),
    ]

def aml():
    return [
    md('''# AML risk — executed pipeline training record

    This notebook trains and exports the same 18-feature joblib contract used by statement
    uploads. It follows the application-selected notebook-inspired XGBoost recipe. As requested,
    fields unavailable from statements (`Laundering_type`, raw account IDs) are excluded.
    The reference is [AML Prediction](https://www.kaggle.com/code/gbiamgaurav/aml-prediction).
    Evaluation is a reused synthetic chronological benchmark, not real-world validation.'''),
    code(SETUP),
    md('## 1. Full dataset, schema and target distribution'),
    code('''
    from ledgerlens.aml_features import CATEGORICAL,FEATURES
    from scripts.train_aml_v2 import frame,evaluate,choose_threshold
    from sklearn.base import clone
    from sklearn.metrics import precision_recall_curve,roc_curve,ConfusionMatrixDisplay
    csv=ROOT/'data/SAML-D.csv'
    columns=CATEGORICAL+['Amount','Date','Time','Is_laundering']
    df=pd.read_csv(csv,usecols=columns,dtype={**{c:'category' for c in CATEGORICAL+['Date','Time']},'Amount':'float32','Is_laundering':'int8'})
    df['timestamp']=pd.to_datetime(df.Date.astype(str)+' '+df.Time.astype(str));df.sort_values('timestamp',kind='stable',inplace=True)
    print({'rows':len(df),'sha256':sha256(csv),'columns_loaded':columns})
    display(df.Is_laundering.value_counts().rename(index={0:'normal',1:'labelled laundering'}).to_frame('rows'))
    display(df.head())
    assert 'Laundering_type' not in df and 'Sender_account' not in df
    '''),
    md('## 2. Shared feature engineering and temporal partitions'),
    code('''
    times=np.sort(df.timestamp.unique());first=times[int(len(times)*.6)];second=times[int(len(times)*.8)]
    train=df[df.timestamp<first];validation=df[(df.timestamp>=first)&(df.timestamp<second)];test=df[df.timestamp>=second]
    vt=np.sort(validation.timestamp.unique());middle=vt[len(vt)//2]
    selection=validation[validation.timestamp<middle];calibration=validation[validation.timestamp>=middle]
    display(pd.DataFrame([{'split':name,'rows':len(part),'positives':int(part.Is_laundering.sum()),'start':str(part.timestamp.min()),'end':str(part.timestamp.max())}
        for name,part in [('train',train),('model selection',selection),('threshold calibration',calibration),('test',test)]]))
    display(frame(train.head()).T)
    print('Application feature order:',FEATURES)
    '''),
    md('''## 3. Recorded tuning history and selected recipe

    The following table is the stored earlier experiment history, not a claim that the
    grid is rerun in this cell. The next cell performs a fresh full-data fit of the selected
    recipe. SMOTENC was evaluated but did not win; validation selected weighted, one-hot,
    depth-8 XGBoost. Training and inference share the feature function.'''),
    code('''
    previous_report=json.loads((ROOT/'reports/aml-metrics.json').read_text())
    deployed=joblib.load(ROOT/'models/aml.joblib')
    display(pd.DataFrame(previous_report.get('candidate_comparison',[])))
    parameters=deployed['model'].get_params()
    display(pd.Series({k:parameters.get(k) for k in ['max_depth','learning_rate','n_estimators','early_stopping_rounds','scale_pos_weight','subsample','colsample_bytree','random_state']}))
    '''),
    md('## 4. Fresh training on every original chronological training row'),
    code('''
    preprocessor=clone(deployed['preprocessor']);model=clone(deployed['model'])
    x_train=preprocessor.fit_transform(frame(train));y_train=train.Is_laundering.to_numpy()
    x_selection=preprocessor.transform(frame(selection))
    print('Train matrix:',x_train.shape,'selection matrix:',x_selection.shape)
    model.fit(x_train,y_train,eval_set=[(x_selection,selection.Is_laundering)],verbose=50)
    print({'best_iteration':int(model.best_iteration),'prediction_rounds':int(model.best_iteration)+1})
    del x_train,x_selection
    import gc;gc.collect()
    '''),
    md('## 5. Select threshold on calibration; evaluate on the chronological benchmark'),
    code('''
    calibration_scores=model.predict_proba(preprocessor.transform(frame(calibration)))[:,1]
    recall_threshold,threshold=choose_threshold(calibration.Is_laundering,calibration_scores,.87)
    test_scores=model.predict_proba(preprocessor.transform(frame(test)))[:,1]
    validation_scores=model.predict_proba(preprocessor.transform(frame(validation)))[:,1]
    metrics=evaluate(test.Is_laundering,test_scores,threshold)
    recall_metrics=evaluate(test.Is_laundering,test_scores,recall_threshold)
    display(pd.DataFrame([{'operating_point':'calibration-F1','threshold':threshold,**{k:metrics[k] for k in ['precision','recall','f1','pr_auc_average_precision','roc_auc','alert_rate']}},
                          {'operating_point':'87% calibration recall diagnostic','threshold':recall_threshold,**{k:recall_metrics[k] for k in ['precision','recall','f1','pr_auc_average_precision','roc_auc','alert_rate']}}]).set_index('operating_point'))
    display(pd.Series(metrics['confusion_matrix']))
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    p,r,_=precision_recall_curve(test.Is_laundering,test_scores);axes[0].plot(r,p);axes[0].set(xlabel='Recall',ylabel='Precision',yscale='log',title='AML precision–recall')
    fpr,tpr,_=roc_curve(test.Is_laundering,test_scores);axes[1].plot(fpr,tpr);axes[1].plot([0,1],[0,1],'--',color='grey');axes[1].set(xlabel='False-positive rate',ylabel='Recall',title='AML ROC')
    fig.tight_layout();plt.show()
    '''),
    md('## 6. Export the same bundle, test reload, and update the pipeline report'),
    code('''
    bundle={'model':model,'preprocessor':preprocessor,'threshold':threshold,'features':FEATURES,'schema_version':2,
            'metadata':{'training_notebook':'notebooks/02_aml_risk.ipynb','selected_candidate':previous_report.get('selected_candidate'),'threshold_policy':'Maximum F1 on calibration window'}}
    destination=ROOT/'models/aml.joblib';archive=ROOT/'models/archive/aml-before-notebooks.joblib'
    if not archive.exists():archive.write_bytes(destination.read_bytes())
    temporary=destination.with_suffix('.pending');joblib.dump(bundle,temporary,compress=3)
    check=joblib.load(temporary);probe=frame(test.head(16))
    np.testing.assert_allclose(model.predict_proba(preprocessor.transform(probe)),check['model'].predict_proba(check['preprocessor'].transform(probe)))
    os.replace(temporary,destination)
    report=previous_report.copy();report.update(model='Notebook-trained XGBoost AML — shared statement pipeline',threshold=threshold,test=metrics,
        validation=evaluate(validation.Is_laundering,validation_scores,threshold),calibration=evaluate(calibration.Is_laundering,calibration_scores,threshold),
        recall_operating_point={'threshold':recall_threshold,'test':recall_metrics},artifact_sha256=sha256(destination),
        training_notebook='notebooks/02_aml_risk.ipynb',features=FEATURES,
        limitations='Synthetic reused temporal benchmark; scores are uncalibrated. Source-currency mapping and multilingual term normalization are not evidence of universal language or currency generalisation.')
    (ROOT/'reports/aml-metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print({'artifact':'models/aml.joblib','keys':list(check),'sha256':sha256(destination),'reload':'PASS'})
    '''),
    md('## 7. The same application inference for Arabic/AED and English/USD'),
    code('''
    from ledgerlens.aml import score
    samples=[({'currency':'AED','country':'UAE','schema_version':2},'سحب نقدي'),
             ({'currency':'USD','country':'USA','schema_version':2},'Credit card purchase')]
    outputs=[]
    for account,description in samples:
        tx={'id':'notebook-demo','date':'2024-01-01','description':description,'debit_paise':12500,'credit_paise':0}
        result=score([tx],account)[0]
        outputs.append({'currency':account['currency'],'description':description,'model_score':result['model_score'],'flagged':result['flagged'],**result['input_evidence']})
    display(pd.DataFrame(outputs))
    print('No laundering typology or raw account IDs are fabricated. No FX conversion is applied.')
    '''),
    ]

def main():
    directory=ROOT/'notebooks';directory.mkdir(exist_ok=True)
    for filename,cells in [('01_transaction_classification.ipynb',classification()),('02_aml_risk.ipynb',aml())]:
        notebook=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (LedgerLens .venv)','language':'python','name':'python3'},'language_info':{'name':'python'}})
        nbf.write(notebook,directory/filename);print(directory/filename)

if __name__=='__main__':main()
