"""Compare old/new ranking and alert trade-offs on identical temporal holdouts."""
import argparse
import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from scripts.train_aml_v2 import frame,evaluate,choose_threshold,CATEGORICAL

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--candidate',type=Path,default=Path('models/aml.joblib'))
    args=parser.parse_args()
    cols=CATEGORICAL+['Amount','Time','Date','Is_laundering']
    df=pd.read_csv('data/SAML-D.csv',usecols=cols,dtype={**{k:'category' for k in CATEGORICAL+['Time','Date']},'Amount':'float32','Is_laundering':'int8'})
    df['timestamp']=pd.to_datetime(df.Date.astype(str)+' '+df.Time.astype(str))
    times=np.sort(df.timestamp.unique());first=times[int(len(times)*.6)];second=times[int(len(times)*.8)]
    validation=df[(df.timestamp>=first)&(df.timestamp<second)];val_times=np.sort(validation.timestamp.unique())
    calibration=validation[validation.timestamp>=val_times[len(val_times)//2]];test=df[df.timestamp>=second]
    x_cal=frame(calibration);x_test=frame(test)
    result={'evaluation':'Identical natural-prevalence chronological test rows; thresholds chosen on the same calibration window','models':{}}
    os.environ.setdefault('MPLCONFIGDIR',str(Path('.runtime/matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4.4))
    for name,path in [('v1',Path('models/archive/aml-v1.joblib')),('v2',args.candidate)]:
        bundle=joblib.load(path);features=bundle['features']
        cal=bundle['model'].predict_proba(bundle['preprocessor'].transform(x_cal[features]))[:,1]
        scores=bundle['model'].predict_proba(bundle['preprocessor'].transform(x_test[features]))[:,1]
        threshold,f1_threshold=choose_threshold(calibration.Is_laundering,cal,.87)
        result['models'][name]={'artifact':str(path),'saved_threshold':bundle['threshold'],'saved_operating_point':evaluate(test.Is_laundering,scores,bundle['threshold']),
            'matched_87pct_calibration_recall':{'threshold':threshold,'test':evaluate(test.Is_laundering,scores,threshold)},
            'calibration_f1_operating_point':{'threshold':f1_threshold,'test':evaluate(test.Is_laundering,scores,f1_threshold)}}
        precision,recall,thresholds=precision_recall_curve(test.Is_laundering,scores)
        take=np.unique(np.linspace(0,len(precision)-1,min(4000,len(precision))).astype(int))
        ax[0].plot(recall[take],precision[take],label=f'{name}: AP={result["models"][name]["saved_operating_point"]["pr_auc_average_precision"]:.3f}')
        order=np.argsort(scores)[::-1];rank_y=test.Is_laundering.to_numpy()[order]
        cumulative=np.cumsum(rank_y);points=np.unique(np.geomspace(1,len(scores),2500).astype(int))-1
        ax[1].plot((points+1)/len(scores),cumulative[points]/rank_y.sum(),label=name)
    ax[0].set(xlabel='Recall',ylabel='Precision',yscale='log',ylim=(1e-3,1),title='Precision–recall on the same temporal benchmark')
    ax[1].set(xlabel='Fraction of transactions alerted',ylabel='Recall',xscale='log',xlim=(1e-5,1),title='Recall versus analyst alert volume')
    for a in ax:a.grid(alpha=.2);a.legend()
    fig.tight_layout();fig.savefig('reports/aml-model-comparison.png',dpi=180);plt.close(fig)
    Path('reports/aml-model-comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
