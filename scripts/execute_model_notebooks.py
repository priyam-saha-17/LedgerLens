"""Execute each notebook locally and preserve completed cell outputs on disk."""
import argparse
import json
import os
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('paths',nargs='*');args=parser.parse_args()
    jupyter=ROOT/'.runtime/jupyter';kernel=jupyter/'kernels/ledgerlens';kernel.mkdir(parents=True,exist_ok=True)
    (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'LedgerLens','language':'python','env':{'PYTHONPATH':str(ROOT),'MPLCONFIGDIR':str(ROOT/'.runtime/matplotlib')}}))
    os.environ['JUPYTER_PATH']=str(jupyter);os.environ['JUPYTER_RUNTIME_DIR']=str(jupyter/'runtime');os.environ['IPYTHONDIR']=str(ROOT/'.runtime/ipython')
    paths=[ROOT/p for p in args.paths] if args.paths else sorted((ROOT/'notebooks').glob('*.ipynb'))
    for path in paths:
        notebook=nbformat.read(path,as_version=4)
        def checkpoint(**kwargs):nbformat.write(notebook,path)
        client=NotebookClient(notebook,timeout=2400,kernel_name='ledgerlens',resources={'metadata':{'path':str(ROOT)}},on_cell_complete=checkpoint)
        print(f'Executing {path.name}',flush=True)
        try:client.execute()
        finally:nbformat.write(notebook,path)
        code=[c for c in notebook.cells if c.cell_type=='code'];errors=[o for c in code for o in c.get('outputs',[]) if o.get('output_type')=='error']
        if errors:raise RuntimeError(f'{path.name} contains failed cell outputs')
        print(f'Saved {path.name}: {len(code)} executed code cells; {sum(len(c.get("outputs",[])) for c in code)} outputs',flush=True)

if __name__=='__main__':main()
