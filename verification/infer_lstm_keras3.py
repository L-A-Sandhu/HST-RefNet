import os,sys,json
os.environ.update(TF_CPP_MIN_LOG_LEVEL="2",CUDA_VISIBLE_DEVICES="-1",TF_NUM_INTRAOP_THREADS="2",TF_NUM_INTEROP_THREADS="1")
from pathlib import Path
import numpy as np
import tensorflow as tf
for gpu in tf.config.list_physical_devices("GPU"):tf.config.experimental.set_memory_growth(gpu,True)
R=Path(__file__).resolve().parents[1];D=R/"comparison_models/LSTM-LM"
xload=np.load(R/"data/X_load_test_T48_K6_S6.npy")
xf=np.moveaxis(np.load(R/"data/X_feat_test_T48_K6_S6.npy",mmap_mode="r"),-1,1)
x=np.nan_to_num(np.concatenate([xf.reshape(len(xload),48,-1),xload[:,:,None]],axis=-1),nan=0,posinf=0,neginf=0).astype("float32")
model=tf.keras.models.load_model(D/"best_lstm_model.h5",compile=False)
pred=model.predict(x,batch_size=64,verbose=0);stats=json.loads((R/"data/scaling_stats.json").read_text())["load"]
den=(pred*stats["var"]**.5+stats["mean"]).astype("float32")
saved=np.load(D/"Y_pred_test.npy")
truth=np.load(D/"Y_true_test.npy");r0=float(np.sqrt(np.mean((truth-saved)**2)));r1=float(np.sqrt(np.mean((truth-den)**2)));minor=(np.max(np.abs(den-saved))<.002*stats["mean"] and abs(r1-r0)/r0<.001)
result={"LSTM-LM":{"status":"passed" if minor else "mismatch","max_abs_MW":float(np.max(np.abs(den-saved)))}}
od=R/"generated/predictions/LSTM-LM";od.mkdir(parents=True,exist_ok=True)
np.save(od/"Y_pred_test.npy",den);np.save(od/"Y_true_test.npy",np.load(D/"Y_true_test.npy"))
(R/"generated/keras3_comparison_verification.json").write_text(json.dumps(result,indent=2));print(result,flush=True)
