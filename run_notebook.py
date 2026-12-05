"""Re-execute the delivered notebook with explicit input paths.

python run_notebook.py --data "/path/Data Collector_WANGCUI _ LU YINHAI" \
    --uci "/path/online_retail_II.xlsx"
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import nbformat
from nbclient import NotebookClient

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--data',type=Path,required=True)
ap.add_argument('--uci',type=Path,required=True)
ap.add_argument('--rule',choices=['delivered','placed'],default='delivered')
ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'reexecuted_results')
args=ap.parse_args()
assert (args.data/'cleaned_orders_features.csv').is_file(), 'Supply the extracted original data folder.'
assert args.uci.is_file(), 'Supply the UCI workbook.'
folder=Path(__file__).resolve().parent
args.out.mkdir(parents=True,exist_ok=True)
os.environ['TEAM05_DATA']=str(args.data.resolve())
os.environ['TEAM05_UCI']=str(args.uci.resolve())
os.environ['TEAM05_OUTPUT']=str(args.out.resolve())
os.environ['TEAM05_ORDER_RULE']=args.rule
os.environ['MPLCONFIGDIR']=str(args.out.resolve()/'.matplotlib')
os.environ['IPYTHONDIR']=str(args.out.resolve()/'.ipython')
os.environ['JUPYTER_RUNTIME_DIR']=str(args.out.resolve()/'.jupyter_runtime')
notebook=nbformat.read(folder/'Team05_Executed_Analysis.ipynb',as_version=4)
with tempfile.TemporaryDirectory(prefix='team05_kernel_') as temp:
    kernel=Path(temp)/'kernels/team05_portable';kernel.mkdir(parents=True)
    (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
        'display_name':'Team05 Python','language':'python'}))
    os.environ['JUPYTER_PATH']=temp
    NotebookClient(notebook,timeout=900,kernel_name='team05_portable',resources={'metadata':{'path':str(folder)}}).execute()
dest=folder/'Team05_Reexecuted_Analysis.ipynb'
nbformat.write(notebook,dest)
print('Executed notebook:',dest)
print('Saved tables and figures:',args.out.resolve())
