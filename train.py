"""Train both TCN stages and the closed-form calibrator from scratch."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
from pathlib import Path
import argparse,json,sys
import numpy as np
import tensorflow as tf
from models.hst_refnet import build_tcn_model,compute_hard_example_weights,edRVFL_SC,sanitize_arrays
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=R/'training_runs/HST-RefNet');p.add_argument('--data',type=Path,default=R/'data');p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=1000);p.add_argument('--patience',type=int,default=10);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--smoke',action='store_true',help='Train on 128/64/64 windows for a quick executable check; not a reported experiment.');a=p.parse_args()
from bootstrap import ensure_artifacts
ensure_artifacts()
if a.output.exists() and any(a.output.iterdir()):raise SystemExit('Output directory must be empty to protect existing checkpoints.')
a.output.mkdir(parents=True,exist_ok=True);tf.keras.utils.set_random_seed(a.seed)
for g in tf.config.list_physical_devices('GPU'):tf.config.experimental.set_memory_growth(g,True)
loads={};targets={};features={}
for split in ['train','val','test']:
 n=128 if split=='train' else 64
 loads[split]=sanitize_arrays(np.load(a.data/f'X_load_{split}_T48_K6_S6.npy'))
 targets[split]=sanitize_arrays(np.load(a.data/f'Y_load_{split}_T48_K6_S6.npy'))
 features[split]=np.load(a.data/f'X_feat_{split}_T48_K6_S6.npy',mmap_mode='r')
 if a.smoke:loads[split]=loads[split][:n];targets[split]=targets[split][:n]
class Windows(tf.keras.utils.Sequence):
 def __init__(self,split,shuffle=False,weights=None):self.split=split;self.shuffle=shuffle;self.weights=weights;self.indices=np.arange(len(loads[split]));self.on_epoch_end()
 def __len__(self):return (len(self.indices)+a.batch_size-1)//a.batch_size
 def on_epoch_end(self):
  if self.shuffle:np.random.shuffle(self.indices)
 def __getitem__(self,i):
  idx=self.indices[i*a.batch_size:(i+1)*a.batch_size];s=self.split
  feat=np.moveaxis(features[s][idx],-1,1);x=np.concatenate([feat.reshape(len(idx),48,-1),loads[s][idx,:,None]],axis=-1);x=sanitize_arrays(x)
  return (x,targets[s][idx]) if self.weights is None else (x,targets[s][idx],self.weights[idx])
def predict(model,split):
 seq=Windows(split)
 return np.concatenate([model(seq[i][0],training=False).numpy() for i in range(len(seq))])
stage_preds=[];weights=None
for i in [1,2]:
 params=json.loads((R/f'configs/tcn{i}_best_hyperparameters.json').read_text())
 dim=int(np.prod(features['train'].shape[1:-1]))+1
 model=build_tcn_model(dim,48,6,params,name_suffix=f'_{i}')
 path=a.output/f'best_tcn{i}_model.h5'
 callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=a.patience,restore_best_weights=True),tf.keras.callbacks.ModelCheckpoint(str(path),monitor='val_loss',save_best_only=True)]
 hist=model.fit(Windows('train',True,weights),validation_data=Windows('val'),epochs=a.epochs,callbacks=callbacks,verbose=2,workers=1,use_multiprocessing=False)
 (a.output/f'tcn{i}_history.json').write_text(json.dumps(hist.history,indent=2))
 model=tf.keras.models.load_model(path,custom_objects={'TCN':__import__('tcn').TCN},compile=False)
 preds={s:predict(model,s) for s in loads};stage_preds.append(preds)
 for s,v in preds.items():np.save(a.output/f'Y_hat{i}_{s}_norm.npy',v)
 if i==1:weights=compute_hard_example_weights(targets['train'],preds['train'])
 del model;tf.keras.backend.clear_session()
xs={s:sanitize_arrays(np.concatenate([loads[s],stage_preds[0][s],stage_preds[1][s]],axis=1)) for s in loads}
params=json.loads((R/'configs/edrvfl_best_hyperparameters.json').read_text());np.random.seed(a.seed)
cal=edRVFL_SC(**params,deep_boosting=.9).train(xs['train'],targets['train'])
np.savez_compressed(a.output/'fitted_calibrator.npz',**{f'W_{i}':w for i,w in enumerate(cal.weight_array)},**{f'beta_{i}':w for i,w in enumerate(cal.beta_computed)})
(a.output/'calibrator_config.json').write_text(json.dumps({'hyperparameters':params,'deep_boosting':.9,'seed':a.seed},indent=2))
stat=json.loads((a.data/'scaling_stats.json').read_text())['load']
for s in loads:np.save(a.output/f'Y_pred_{s}.npy',cal.predict(xs[s])*stat['var']**.5+stat['mean'])
(a.output/'training_config.json').write_text(json.dumps({**vars(a),'output':str(a.output),'data':str(a.data),'selection':'minimum validation loss','stage2':'original hard-example weighted load-target training'},indent=2))
print('Saved both TCN checkpoints and fitted calibrator to',a.output)
