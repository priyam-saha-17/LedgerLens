"""Validate and atomically install a trained AML bundle at its stable path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import math
import joblib
from ledgerlens import aml

def json_safe(value):
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,list):return [json_safe(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    return value

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--candidate-dir',type=Path,default=Path('.runtime/aml-v2-run'))
    args=parser.parse_args();source=args.candidate_dir/'aml.joblib';report_path=args.candidate_dir/'aml-metrics.json'
    bundle=joblib.load(source);required={'model','preprocessor','threshold','features'}
    if not required<=bundle.keys():raise ValueError('Missing legacy joblib bundle keys')
    if not 0<=float(bundle['threshold'])<=1:raise ValueError('Invalid threshold')
    report=json_safe(json.loads(report_path.read_text()))
    if bundle['features']!=report['features']:raise ValueError('Artifact/report feature mismatch')
    if 'final_params' in report:
        report['notebook_cv_best_params']=report.get('best_params')
        params=bundle['model'].get_params()
        report['best_params']={key:params[key] for key in ('max_depth','learning_rate','n_estimators','scale_pos_weight')}
        report['best_params']['best_iteration']=int(bundle['model'].best_iteration)
        report['oversampling_used_in_final_model']=report.get('selected_candidate')=='smotenc'
        report['final_training_rows']=report['resampling']['resampled_rows'] if report['oversampling_used_in_final_model'] else report['resampling']['original_rows']
    # Exercise actual statement inference with and without a printed time.
    original=aml.MODEL_PATH
    try:
        aml.MODEL_PATH=source
        sample=[{'id':'probe-1','date':'2024-01-01','description':'UPI/DR/DEMO','timestamp_raw':'01/01/2024 01:20:00 PM','debit_paise':123456,'credit_paise':0},
                {'id':'probe-2','date':'2024-01-02','description':'UNMAPPED NARRATION','debit_paise':0,'credit_paise':500000}]
        scores=aml.score(sample,{'currency':'INR'})
        if len(scores)!=2 or not all(0<=s['model_score']<=1 for s in scores):raise ValueError('Inference smoke check failed')
    finally:aml.MODEL_PATH=original
    destination=Path('models/aml.joblib');temporary=destination.with_suffix('.pending')
    shutil.copyfile(source,temporary);os.replace(temporary,destination)
    report['artifact_sha256']=hashlib.sha256(destination.read_bytes()).hexdigest()
    report['deployment']={'artifact':str(destination),'schema_version':bundle.get('schema_version',1),'legacy_bundle_keys_preserved':sorted(required)}
    metrics=Path('reports/aml-metrics.json');pending=metrics.with_suffix('.pending')
    pending.write_text(json.dumps(report,indent=2,allow_nan=False));os.replace(pending,metrics)
    print(json.dumps({'installed':str(destination),'sha256':report['artifact_sha256'],'threshold':bundle['threshold'],'schema_version':bundle.get('schema_version',1)}))

if __name__=='__main__':main()
