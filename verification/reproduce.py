import os
os.environ.update(CUDA_VISIBLE_DEVICES="-1",TF_CPP_MIN_LOG_LEVEL="2",OMP_NUM_THREADS="2",TF_NUM_INTRAOP_THREADS="2",TF_NUM_INTEROP_THREADS="1")
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import tensorflow as tf
from tcn import TCN
from src.train_tcn_edrvfl import prepare_tcn_input,edRVFL_SC,sanitize_arrays
exp=ROOT/"Experiments/HST-RefNet";out=ROOT/"verification";active=ROOT/"checkpoints/calibrator"
load=np.load(ROOT/"data/X_load_test_T48_K6_S6.npy")
feat=np.moveaxis(np.load(ROOT/"data/X_feat_test_T48_K6_S6.npy",mmap_mode="r"),-1,1)
x=sanitize_arrays(prepare_tcn_input(feat,load))
report={"stages":{},"calibrator_origin":"new fixed-seed training fit","full_checkpoint_inference":False}
stages=[]
for i in [1,2]:
 model=tf.keras.models.load_model(exp/f"best_tcn{i}_model.h5",custom_objects={"TCN":TCN},compile=False)
 pred=model.predict(x,batch_size=32,verbose=0);stages.append(pred)
 saved=np.load(exp/f"Y_hat{i}_test_norm.npy")
 report["stages"][str(i)]={"matches_saved":bool(np.allclose(pred,saved,rtol=1e-4,atol=1e-5)),"max_abs_difference":float(np.max(np.abs(pred-saved)))}
 tf.keras.backend.clear_session()
config=json.loads((active/"config.json").read_text())
cal=edRVFL_SC(**config["hyperparameters"],deep_boosting=config["deep_boosting"])
w=np.load(active/"fitted_calibrator.npz")
cal.weight_array=[w[f"W_{i}"] for i in range(cal.Lmax)];cal.beta_computed=[w[f"beta_{i}"] for i in range(cal.Lmax)]
xx=sanitize_arrays(np.concatenate([load,*stages],axis=1))
stats=json.loads((ROOT/"data/scaling_stats.json").read_text())["load"]
pred=cal.predict(xx)*stats["var"]**.5+stats["mean"]
truth=sanitize_arrays(np.load(ROOT/"data/Y_load_test_T48_K6_S6.npy"))*stats["var"]**.5+stats["mean"]
reference=np.load(active/"Y_pred_test.npy")
report["active_run_prediction_match"]=bool(np.allclose(pred,reference,rtol=1e-5,atol=.05))
report["active_run_max_forecast_difference_MW"]=float(np.max(np.abs(pred-reference)))
values={k:[] for k in ["NRMSE","NMAE","MAPE","WAPE","SMAPE","R2"]}
for h in range(6):
 y=truth[:,h].astype("float64");p=pred[:,h].astype("float64");e=y-p
 values["NRMSE"].append(100*np.sqrt(np.mean(e**2))/np.mean(np.abs(y)))
 values["NMAE"].append(100*np.mean(np.abs(e))/np.mean(np.abs(y)))
 values["MAPE"].append(100*np.mean(np.abs(e/y)))
 values["WAPE"].append(100*np.sum(np.abs(e))/np.sum(np.abs(y)))
 values["SMAPE"].append(200*np.mean(np.abs(e)/(np.abs(y)+np.abs(p))))
 values["R2"].append(1-np.sum(e**2)/np.sum((y-y.mean())**2))
report["metrics_average_six_horizons"]={k:float(np.mean(v)) for k,v in values.items()}
report["normalization"]="original paper convention: per-horizon evaluation mean for normalized errors"
report["full_checkpoint_inference"]=report["active_run_prediction_match"] and all(r["matches_saved"] for r in report["stages"].values())
np.save(out/"HST_RefNet_active_test_predictions.npy",pred)
for i,stage in enumerate(stages,1):np.save(out/f"TCN{i}_test_norm.npy",stage)
(out/"report.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
assert report["full_checkpoint_inference"]
