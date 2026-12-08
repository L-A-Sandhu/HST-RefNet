import os,sys,json,traceback,argparse,importlib,inspect
os.environ.update(CUDA_VISIBLE_DEVICES="0",TF_CPP_MIN_LOG_LEVEL="2",OMP_NUM_THREADS="2",TF_NUM_INTRAOP_THREADS="2",TF_NUM_INTEROP_THREADS="1",OPENBLAS_NUM_THREADS="1")
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
out=ROOT/"generated";out.mkdir(exist_ok=True)
ap=argparse.ArgumentParser();ap.add_argument("--backend",choices=["torch","keras"],required=True);args=ap.parse_args()
load=np.load(ROOT/"data/X_load_test_T48_K6_S6.npy");load=np.nan_to_num(load,nan=0,posinf=0,neginf=0).astype("float32")
feat=np.moveaxis(np.load(ROOT/"data/X_feat_test_T48_K6_S6.npy",mmap_mode="r"),-1,1)
stats=json.loads((ROOT/"data/scaling_stats.json").read_text());mu=stats["load"]["mean"];sd=stats["load"]["var"]**.5
clean=lambda x:np.nan_to_num(x,nan=0,posinf=0,neginf=0).astype("float32")
names=["S-Mamba-LM","S-Mamba-LO","TimeXer-LM","TimeXer-LO","iTransformer-LO"] if args.backend=="torch" else ["ConvLSTM-LM","CORESTL-LM","IDBO-CNN-BiLSTM","LSTM-LM","LSTM-LO","TCN-LM","TCN-LO","EMD-SE-LO","VMD-BiLSTM-LO"]
names=[n for n in names if n in json.loads((ROOT/"verified_models.json").read_text()) and not (n=="LSTM-LM" and args.backend=="keras")]
if os.environ.get("INFER_MODELS"):names=[n for n in names if n in os.environ["INFER_MODELS"].split(",")]
report_path=out/f"{args.backend}_comparison_verification.json"
report=json.loads(report_path.read_text()) if report_path.exists() else {}
if args.backend=="torch":
 import torch
 torch.set_num_threads(2)
else:
 import tensorflow as tf
 for gpu in tf.config.list_physical_devices("GPU"):tf.config.experimental.set_memory_growth(gpu,True)
 from tcn import TCN
 from src.train_cnn_se_convlstm_lstm_optuna import Attention
for name in names:
 d=ROOT/"comparison_models"/name
 try:
  if args.backend=="torch":
   if name=="iTransformer-LO":
    mod=importlib.import_module("src.train_itransformer_load_only");p=json.loads((d/"best_hyperparameters_parsed.json").read_text())
    dm=mod._adjust_d_model(p["d_model"],p["num_heads"])
    model=mod.iTransformerSingleOutput(48,1,6,dm,p["num_heads"],p["num_layers"],max(dm,int(dm*p["ff_mult"])),p["dropout_rate"],p["lr"],device="cpu")
    model.load_state_dict(torch.load(d/"best_itransformer_load_only.pth",map_location="cpu",weights_only=True));pred=model.predict(load[:,:,None],64)
   else:
    is_mamba=name.startswith("S-Mamba");lm=name.endswith("LM")
    mod=importlib.import_module("src."+("train_smamba_optuna" if lm else "train_smamba_load_only") if is_mamba else "src."+("train_timexer_optuna" if lm else "train_timexer_load_only"))
    p=json.loads((d/"best_hyperparameters.json").read_text());x=clean(mod.prepare_features_avg(feat,load)) if lm else load[:,:,None]
    kw=dict(context_length=48,prediction_length=6,d_model=p["d_model"],e_layers=p["e_layers"],d_ff=int(p["d_model"]*p["d_ff_ratio"]),dropout=p["dropout"],lr=p["lr"],checkpoint_dir=str(out/"scratch"))
    if is_mamba:
     kw["d_state"]=p["d_state"]
     if lm:kw["num_variates"]=x.shape[-1]
     model=mod.SMambaSingleOutput(**kw)
    else:
     kw.update(patch_len=mod._valid_patch_len(48,p["patch_len"]),n_heads=p["n_heads"]);kw["stride"]=kw["patch_len"]
     if lm:kw["num_exo"]=x.shape[-1]-1
     model=mod.TimeXerSingleOutput(**kw)
    model.model.load_state_dict(torch.load(d/"best_model.pth",map_location="cpu",weights_only=True));model.device=torch.device("cpu");model.model.to("cpu");pred=model.predict(x,64)
  elif name=="VMD-BiLSTM-LO":
   from src.train_idbo_vmd_idbo_bilstm_longhorizon import build_imf_test_from_past
   p=json.loads((d/"best_hyperparameters_raw.json").read_text())
   v=p["vmd"];xs=build_imf_test_from_past(load,**v)
   pred=np.zeros((len(load),6),np.float32)
   for i,x in enumerate(xs):pred+=tf.keras.models.load_model(d/f"best_imf_{i+1}.h5",compile=False).predict(clean(x),batch_size=16,verbose=0).astype("float32")
  elif name=="EMD-SE-LO":
   # Recover the historical GRU stacking implementation retained as comments.
   source=(ROOT/"src/train_emd_stack_ensemble.py").read_text().split("\n")[:747]
   historical="\n".join(line[2:] if line.startswith("# ") else line for line in source)
   historical=historical[:historical.index('if __name__ == "__main__":')]
   ns={"__name__":"historical_emd"}
   exec(compile(historical,"historical_emd","exec"),ns)
   linear,nonlinear=ns["build_emd_components"](load,max_imfs=None,verbose=False)
   inputs=[clean(linear),clean(nonlinear),load[:,:,None]]
   hp=json.loads((d/"best_hparams.json").read_text());branch=[]
   for group,x in zip(["linear","nonlinear","global"],inputs):
    model=ns["build_gru_branch"](48,1,6,units=hp[group+"_units"],dropout=hp["dropout"],name=group+"_gru")
    model.load_weights(d/(group+"_gru_best.h5"));branch.append(model.predict(x,batch_size=64,verbose=0))
   stack=np.stack(branch,axis=1);weights=np.load(d/"meta_weights.npy")
   pred=np.zeros((len(load),6),np.float32)
   for h in range(6):pred[:,h]=np.concatenate([stack[:,:,h],np.ones((len(load),1),np.float32)],axis=1)@weights[h]
  else:
   files=list(d.glob("*.h5"));f=next((f for f in files if ("single" in f.name if name=="CORESTL-LM" else "single" not in f.name)),files[0])
   model=tf.keras.models.load_model(f,custom_objects={"TCN":TCN,"Attention":Attention},compile=False)
   shape=model.input_shape
   if isinstance(shape,list):
    inputs=[]
    for sh in shape:
     inputs.append(clean(feat) if len(sh)==5 else load[:,:,None] if len(sh)==3 else load)
   elif len(shape)==3:
    inputs=clean(np.concatenate([feat.reshape(len(load),48,-1),load[:,:,None]],axis=-1)) if shape[-1]>1 else load[:,:,None]
   else:raise ValueError(str(shape))
   pred=model.predict(inputs,batch_size=4 if name in ["ConvLSTM-LM","CORESTL-LM","IDBO-CNN-BiLSTM"] else 64,verbose=0)
  den=(pred*sd+mu).astype("float32");saved=np.load(d/"Y_pred_test.npy")
  diff=float(np.max(np.abs(den-saved)));rmse_ref=float(np.sqrt(np.mean((np.load(d/"Y_true_test.npy")-saved)**2)));rmse_new=float(np.sqrt(np.mean((np.load(d/"Y_true_test.npy")-den)**2)));ok=bool(np.allclose(den,saved,rtol=1e-5,atol=.05) or (diff<.002*mu and abs(rmse_new-rmse_ref)/max(rmse_ref,1e-8)<.001))
  report[name]={"status":"passed" if ok else "mismatch","max_abs_MW":diff}
  od=out/"predictions"/name;od.mkdir(parents=True,exist_ok=True);np.save(od/"Y_pred_test.npy",den);np.save(od/"Y_true_test.npy",np.load(d/"Y_true_test.npy"))
 except Exception as e:report[name]={"status":"error","error":str(e),"traceback":traceback.format_exc()}
 (out/f"{args.backend}_comparison_verification.json").write_text(json.dumps(report,indent=2))
 print(name,report[name],flush=True)
 if args.backend=="keras":tf.keras.backend.clear_session()
sys.exit(0 if all(r["status"]=="passed" for r in report.values()) else 1)
