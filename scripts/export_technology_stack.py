"""Record the installed libraries and exported model configuration for the UI guide."""
import importlib.metadata
import json
from pathlib import Path
import platform
import sqlite3
import subprocess
import joblib

ROOT=Path(__file__).resolve().parents[1]

def main():
    packages=['fastapi','uvicorn','xgboost','scikit-learn','numpy','scipy','pandas','joblib',
              'pdfplumber','pypdfium2','pytesseract','opencv-python','Babel','openpyxl',
              'nbformat','nbclient','ipykernel','matplotlib','python-multipart','imbalanced-learn','psycopg']
    versions={name:importlib.metadata.version(name) for name in packages}
    frontend={name:json.loads((ROOT/'web/node_modules'/name/'package.json').read_text())['version']
              for name in ['react','react-dom','vite','lucide-react']}
    models={}
    for name in ['classifier','aml']:
        bundle=joblib.load(ROOT/f'models/{name}.joblib');model=bundle['model'];params=model.get_params()
        record={key:params.get(key) for key in ['max_depth','learning_rate','n_estimators','scale_pos_weight']}
        record['class']=type(model).__module__+'.'+type(model).__name__
        record['prediction_rounds']=model.best_iteration+1 if name=='aml' else model.get_booster().num_boosted_rounds()
        record['raw_features']=len(bundle['features']) if name=='aml' else 9
        if name=='aml':
            record['threshold']=float(bundle['threshold'])
            record['encoded_features']=len(bundle['preprocessor'].get_feature_names_out())
        models[name]=record
    tesseract=subprocess.check_output(['tesseract','--version'],text=True).splitlines()[0].split()[-1]
    output={'python':platform.python_version(),'sqlite':sqlite3.sqlite_version,'tesseract':tesseract,
            'packages':versions,'frontend':frontend,'models':models}
    path=ROOT/'web/technology-stack.json';path.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print('Updated web/technology-stack.json from installed libraries and saved models.')

if __name__=='__main__':main()
