"""Generate tables and figures from fresh checkpoint predictions only."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
R=Path(__file__).resolve().parents[1];O=R/'outputs';(O/'tables').mkdir(parents=True,exist_ok=True);(O/'figures').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
metrics=['NRMSE','NMAE','MAPE','WAPE','SMAPE','R2']
def calc(y,p):
 y=np.asarray(y,dtype='float64');p=np.asarray(p,dtype='float64');e=y-p
 return dict(NRMSE=100*np.sqrt(np.mean(e**2))/np.mean(np.abs(y)),NMAE=100*np.mean(np.abs(e))/np.mean(np.abs(y)),MAPE=100*np.mean(np.abs(e/y)),WAPE=100*np.sum(np.abs(e))/np.sum(np.abs(y)),SMAPE=200*np.mean(np.abs(e)/(np.abs(y)+np.abs(p))),R2=1-np.sum(e**2)/np.sum((y-y.mean())**2))
y=np.load(R/'data/Y_load_test_T48_K6_S6.npy');s=json.loads((R/'data/scaling_stats.json').read_text())['load'];y=y*s['var']**.5+s['mean']
models={}
for name in json.loads((R/'verified_models.json').read_text()):
 d=R/'generated/predictions'/name;truth=np.load(d/'Y_true_test.npy');pred=np.load(d/'Y_pred_test.npy')
 if truth.shape!=y.shape or not np.allclose(truth,y,rtol=1e-5,atol=.05):raise ValueError('Truth alignment mismatch: '+name)
 if not np.isfinite(pred).all():raise ValueError('Nonfinite prediction: '+name)
 models[name]=pred
models['HST-RefNet']=np.load(R/'verification/HST_RefNet_active_test_predictions.npy')
rows=[{'Model':n,'Horizon':h+1,**calc(y[:,h],p[:,h])} for n,p in models.items() for h in range(6)]
hf=pd.DataFrame(rows);hf.to_csv(O/'tables/per_horizon.csv',index=False);avg=hf.groupby('Model',sort=False)[metrics].mean().reset_index();avg.to_csv(O/'tables/average_metrics.csv',index=False)
def table(df,file):
 out=df.copy()
 for m in metrics:
  best=df[m].max() if m=='R2' else df[m].min()
  out[m]=[('\\textbf{'+f'{v:.4f}'+'}') if v==best else f'{v:.4f}' for v in df[m]]
 lines=[r'\begin{tabular}{lrrrrrr}',r'\toprule','Model & '+' & '.join(metrics)+r' \\',r'\midrule']
 for _,row in out.iterrows():lines.append(str(row['Model']).replace('_',r'\_')+' & '+' & '.join(str(row[m]) for m in metrics)+r' \\')
 lines += [r'\bottomrule',r'\end{tabular}']
 (O/'tables'/file).write_text('\n'.join(lines)+'\n')
table(avg,'average_metrics.tex')
stages={f'Stage {i} TCN':np.load(R/f'verification/TCN{i}_test_norm.npy')*s['var']**.5+s['mean'] for i in [1,2]};stages['HST-RefNet']=models['HST-RefNet']
ab=pd.DataFrame([{'Model':n,**{m:np.mean([calc(y[:,h],p[:,h])[m] for h in range(6)]) for m in metrics}} for n,p in stages.items()]);ab.to_csv(O/'tables/stage_ablation.csv',index=False);table(ab,'stage_ablation.tex')
fig,axs=plt.subplots(2,3,figsize=(15,8));colors=plt.get_cmap('tab20')
for ax,m in zip(axs.ravel(),metrics):
 for i,(name,pred) in enumerate(models.items()):
  v=hf[hf.Model==name][m];ax.plot(range(1,7),v,label=name,color='black' if name=='HST-RefNet' else colors(i),lw=2.6 if name=='HST-RefNet' else 1.1,marker='o' if name=='HST-RefNet' else None,ms=3)
 ax.set_title(m+(' (%)' if m!='R2' else ''));ax.set_xlabel('Forecast horizon (hours)');ax.grid(alpha=.18)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=5,bbox_to_anchor=(.5,-.05),frameon=False);fig.tight_layout(rect=(0,.1,1,1))
for ext in ['pdf','png']:fig.savefig(O/f'figures/per_horizon.{ext}',dpi=220)
plt.close(fig)
fig,ax=plt.subplots(figsize=(11,3.8));ax.plot(y[:48].ravel(),label='Observed',color='#283747',lw=1.5);ax.plot(models['HST-RefNet'][:48].ravel(),label='HST-RefNet',color='#b34d32',lw=1.2);ax.set(xlabel='Successive test hours',ylabel='System load (MW)');ax.legend(frameon=False);ax.grid(alpha=.18);fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(O/f'figures/forecast_trace.{ext}',dpi=220)
plt.close(fig)
# Paired tests on disjoint 32-window batches, Holm adjustment across baselines.
blocks=[slice(i,min(i+32,len(y))) for i in range(0,len(y),32) if min(i+32,len(y))-i>=8]
stat=[]
for m in metrics:
 tmp=[]
 proposed=np.array([np.mean([calc(y[b,h],models['HST-RefNet'][b,h])[m] for h in range(6)]) for b in blocks])
 for n,pred in models.items():
  if n=='HST-RefNet':continue
  v=np.array([np.mean([calc(y[b,h],pred[b,h])[m] for h in range(6)]) for b in blocks]);delta=v-proposed
  p=1. if np.allclose(delta,0) else float(wilcoxon(delta,alternative='two-sided',method='auto').pvalue)
  tmp.append({'Model':n,'Metric':m,'p_value':p,'batches':len(blocks)})
 order=np.argsort([x['p_value'] for x in tmp]);running=0.
 for rank,i in enumerate(order):running=max(running,min(1.,tmp[i]['p_value']*(len(order)-rank)));tmp[i]['p_holm']=running
 stat+=tmp
sf=pd.DataFrame(stat);sf.to_csv(O/'tables/wilcoxon_holm.csv',index=False)
fig,axs=plt.subplots(2,3,figsize=(16,9))
for ax,m in zip(axs.ravel(),metrics):
 d=sf[sf.Metric==m];ax.barh(d.Model,-np.log10(np.maximum(d.p_holm,1e-16)),color='#44768b');ax.axvline(-np.log10(.05),color='#b34d32',ls='--',lw=1);ax.set_title(m);ax.set_xlabel('−log10 adjusted p');ax.tick_params(axis='y',labelsize=8)
fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(O/f'figures/wilcoxon_holm.{ext}',dpi=220)
plt.close(fig)
report={'models':len(models),'forecast_origins':len(y),'horizons':6,'metric_aggregation':'mean of six per-horizon metrics','normalized_error_denominator':'per-horizon evaluation mean absolute load','statistics':'two-sided paired Wilcoxon on nonoverlapping 32-window batches; Holm correction per metric','sources':'fresh saved-checkpoint predictions','passed':True}
(O/'results_manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
