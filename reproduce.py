"""Run checkpoint inference and build the complete supported results set."""
from pathlib import Path
import argparse,json,os,sys,subprocess,time,shutil
R=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--torch-python',default=sys.executable)
ap.add_argument('--tf-python',default=os.environ.get('HST_TF_PYTHON',''))
a=ap.parse_args()
from bootstrap import ensure_artifacts
ensure_artifacts()
logs=R/'outputs/logs';logs.mkdir(parents=True,exist_ok=True)
report={'steps':[],'passed':False}
def run(label,exe,script,extra=()):
 cmd=[exe,str(R/script),*extra];print(label,flush=True);t=time.time()
 with (logs/(label+'.log')).open('w') as f:p=subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT)
 report['steps'].append({'step':label,'command':cmd,'returncode':p.returncode,'seconds':round(time.time()-t,2)})
 (R/'outputs/run_report.json').write_text(json.dumps(report,indent=2))
 if p.returncode:
  print((logs/(label+'.log')).read_text()[-6000:]);raise SystemExit(p.returncode)
if (R/'models/hst_refnet.py').exists():
 candidates=[Path(sys.prefix).parent/'hst-refnet-tf/bin/python',R/'.venv-tf/bin/python',Path(sys.prefix)/'envs/tflow_2.12/bin/python']
 tf=a.tf_python or next((str(x) for x in candidates if x.exists()),a.torch_python)
 run('proposed',tf,'verification/reproduce.py')
 run('keras_comparisons',tf,'verification/infer_comparisons.py',['--backend','keras'])
 run('torch_comparisons',a.torch_python,'verification/infer_comparisons.py',['--backend','torch'])
 run('keras3_lstm',a.torch_python,'verification/infer_lstm_keras3.py')
 run('tables_and_figures',a.torch_python,'scripts/build_results.py')
else:
 for label,path,extra in [('proposed','verification/reproduce.py',()),('comparisons','verification/infer_comparisons.py',()),('ablations','verification/infer_ablations.py',()),('A4_inference','verification/replicate_A4.py',('--infer-only',)),('tables_and_figures','scripts/build_results.py',()),('validation','scripts/verify_results.py',())]:run(label,a.torch_python,path,extra)
report['passed']=True
(R/'outputs/run_report.json').write_text(json.dumps(report,indent=2))
print('Complete. See outputs/run_report.json and README.md for generated tables and figures.',flush=True)
