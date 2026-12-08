"""Proposed HST-RefNet inference from included or freshly trained checkpoints."""
import os
os.environ.update(TF_CPP_MIN_LOG_LEVEL='2',OMP_NUM_THREADS='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='1')
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
from pathlib import Path
import argparse,json
import numpy as np,tensorflow as tf
from tcn import TCN
from models.hst_refnet import edRVFL_SC,prepare_tcn_input,sanitize_arrays
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--checkpoint-dir',type=Path);p.add_argument('--output',type=Path,default=R/'outputs/proposed');a=p.parse_args();
from bootstrap import ensure_artifacts
ensure_artifacts();a.output.mkdir(parents=True,exist_ok=True)
d=a.checkpoint_dir or R/'Experiments/HST-RefNet';c=a.checkpoint_dir or R/'checkpoints/calibrator'
config=json.loads((c/('calibrator_config.json' if a.checkpoint_dir else 'config.json')).read_text());cal=edRVFL_SC(**config['hyperparameters'],deep_boosting=config['deep_boosting']);w=np.load(c/'fitted_calibrator.npz');cal.weight_array=[w[f'W_{i}'] for i in range(cal.Lmax)];cal.beta_computed=[w[f'beta_{i}'] for i in range(cal.Lmax)]
load=sanitize_arrays(np.load(R/'data/X_load_test_T48_K6_S6.npy'));feat=np.load(R/'data/X_feat_test_T48_K6_S6.npy',mmap_mode='r');models=[tf.keras.models.load_model(d/f'best_tcn{i}_model.h5',custom_objects={'TCN':TCN},compile=False) for i in [1,2]];pred=[]
if a.checkpoint_dir and (a.checkpoint_dir/'training_config.json').exists() and json.loads((a.checkpoint_dir/'training_config.json').read_text()).get('smoke'):load=load[:64]
for start in range(0,len(load),64):
 stop=min(start+64,len(load));x=sanitize_arrays(prepare_tcn_input(np.moveaxis(feat[start:stop],-1,1),load[start:stop]));stages=[m(x,training=False).numpy() for m in models];pred.append(cal.predict(sanitize_arrays(np.concatenate([load[start:stop],*stages],axis=1))))
s=json.loads((R/'data/scaling_stats.json').read_text())['load'];np.save(a.output/'Y_pred_test.npy',np.concatenate(pred)*s['var']**.5+s['mean']);print(a.output)
