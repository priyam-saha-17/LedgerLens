import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from ledgerlens.classification import features

def main():
    df = pd.read_csv('data/generated/classification.csv'); train=df[df.split=='train']; val=df[df.split=='validation']; test=df[df.split=='test']
    enc=LabelEncoder().fit(df.category); vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),max_features=2000,min_df=3,sublinear_tf=True)
    x=features(vec,train.description,train.amount,fit=True); y=enc.transform(train.category)
    counts=np.bincount(y); weights=len(y)/(len(counts)*counts[y])
    model=XGBClassifier(n_estimators=80,max_depth=3,learning_rate=.1,subsample=.9,colsample_bytree=1,n_jobs=4,random_state=4242,eval_metric='mlogloss')
    model.fit(x,y,sample_weight=weights)
    report={'model':'XGBoost multiclass; 7 stable lexical concepts + direction + log amount; 80 trees, depth 3','seed':4242,'classes':enc.classes_.tolist(),'limitations':'Synthetic development evaluation only; customer split and one unseen narration template. The benchmark informed feature refinement, so this is not an untouched final test. Features are deliberately rule-like lexical concepts; high synthetic scores do not imply semantic understanding or real-statement accuracy. Independent statement labels are still needed.'}
    for name,part in [('validation',val),('test',test),('unseen_template_test',test[test.unseen_template])]:
        pred=model.predict(features(vec,part.description,part.amount)); truth=enc.transform(part.category)
        report[name]={'rows':len(part),'accuracy':accuracy_score(truth,pred),'macro_f1':f1_score(truth,pred,average='macro'),'per_class':classification_report(truth,pred,target_names=enc.classes_,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(truth,pred).tolist()}
    Path('models').mkdir(exist_ok=True); joblib.dump({'model':model,'vectorizer':vec,'classes':enc.classes_.tolist()},'models/classifier.joblib')
    Path('reports/classification-metrics.json').write_text(json.dumps(report,indent=2)); print(json.dumps({k:v if k not in ('test','validation','unseen_template_test') else {a:b for a,b in v.items() if a in ('rows','accuracy','macro_f1')} for k,v in report.items()},indent=2))

if __name__=='__main__': main()
