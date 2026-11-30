"""Rebuild portfolio figures from saved tables and the separately downloaded dataset."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import bidmc_pipeline as bp

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'results' / 'tables'
F = ROOT / 'results' / 'figures'
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'data'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':100,'savefig.dpi':180,'axes.grid':True,'grid.alpha':.18})
blue, orange, red = '#246a86', '#e59b45', '#bf514b'
def save(fig, n, name):
    fig.tight_layout(); fig.savefig(F / f'Figure_{n:02d}_{name}.png', dpi=180); plt.close(fig)
def table(name): return pd.read_csv(T / name, dtype={'record':str})
def row(df, method):
    mask=(df['split']=='test') & (df['reference']=='ref_hr') & (df['method']==method)
    if 'population' in df: mask &= df.population.eq('all_eligible')
    return df.loc[mask].iloc[0]

files=bp.paths(DATA)
def waves(rid, w):
    d=bp.read_csv(files[rid][0]); start=(w-1)*60
    raw,_,_=bp.wave_window(d,'PLETH',start); ecg,_,_=bp.wave_window(d,'II',start)
    return raw,ecg,bp.filt(raw,.5,8),bp.filt(ecg,.5,40)
raw,ecg,pp,ec=waves('01',1); t=np.arange(len(raw))/125
fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=True)
for a,x,y,label in [(ax[0],ecg,ec,'ECG (mV)'),(ax[1],raw,pp,'PPG (NU)')]:
    a.plot(t,x,label='Raw',color=orange,lw=.8); a.plot(t,y,label='Filtered',color=blue,lw=.9); a.set_ylabel(label+' amplitude'); a.legend(loc='upper right'); a.set_xlim(0,8)
ax[-1].set_xlabel('Time (s)'); fig.suptitle('Figure 1 | Record 01, window 1: raw and filtered signals'); save(fig,1,'waveforms')
p=bp.ppg_peaks(pp); e=bp.ecg_peaks(ec,'neurokit')
fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=True)
for a,x,peaks,label,unit in [(ax[0],ec,e,'ECG R peaks','mV'),(ax[1],pp,p,'PPG pulse peaks','NU')]:
    a.plot(t,x,color=blue,lw=.9); a.scatter(t[peaks],x[peaks],color=red,s=18,zorder=3,label=label); a.legend(); a.set_ylabel('Amplitude ('+unit+')'); a.set_xlim(0,8)
ax[-1].set_xlabel('Time (s)'); fig.suptitle('Figure 2 | Record 01, window 1: peak detection'); save(fig,2,'peak_detection')
base=table('04_window_metrics.csv'); ext=table('16_signal_quality_metrics.csv'); methods=['E0','E1','E2','E3','E4']; rr=[row(base if i<3 else ext,m) for i,m in enumerate(methods)]
fig,ax=plt.subplots(figsize=(10,6)); x=np.arange(5); width=.36
for offset,key,c in [(-width/2,'mae',blue),(width/2,'rmse',orange)]:
    bars=ax.bar(x+offset,[r[key] for r in rr],width,label=key.upper(),color=c); ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
ax.set_xticks(x,methods); ax.set_ylabel('Error (BPM)'); ax.set_title('Figure 3 | Held-out window error (different output sets)'); ax.legend(); ax.set_ylim(0,11)
ax.text(.01,.02,'Coverage: E0–E3 100%; E4 82.69%. E3/E4 are exploratory.',transform=ax.transAxes,fontsize=9); save(fig,3,'mae_rmse')
d=table('15_signal_quality_features.csv'); test=d[(d.split=='test') & d.ref_hr.notna()].copy(); kept=test[test.E4.notna()].copy()
pair=kept.groupby('record')[['ref_hr','E4']].mean(); mean=pair.mean(axis=1); diff=pair.E4-pair.ref_hr; agreement=row(table('17_signal_quality_agreement.csv'),'E4')
fig,ax=plt.subplots(figsize=(10,6)); ax.scatter(mean,diff,color=blue,s=36)
for k,c in [('bias',blue),('loa_lower',red),('loa_upper',red)]: ax.axhline(agreement[k],color=c,ls='--',label=f'{k}: {agreement[k]:.2f} BPM')
ax.set(xlabel='Mean of E4 and reference (BPM)',ylabel='E4 minus reference (BPM)',title='Figure 4 | E4 Bland–Altman: held-out record means (n=13)'); ax.legend(); save(fig,4,'bland_altman')
ag0=table('05_record_agreement.csv'); ag1=table('17_signal_quality_agreement.csv'); ar=[row(ag0 if i<3 else ag1,m) for i,m in enumerate(methods)]
fig,ax=plt.subplots(figsize=(10,6)); vals=np.array([r.icc_a1 for r in ar]); lo=np.array([r.icc_a1_ci_low for r in ar]); hi=np.array([r.icc_a1_ci_high for r in ar]); ax.errorbar(vals,np.arange(5),xerr=[vals-lo,hi-vals],fmt='o',color=blue,ecolor=orange,capsize=4); ax.set_yticks(np.arange(5),methods); ax.invert_yaxis(); ax.set(xlim=(0,1.03),xlabel='ICC(A,1), 95% record bootstrap CI',title='Figure 5 | Held-out record-level agreement (n=13)'); save(fig,5,'icc_ci')
curve=table('09_dev_threshold_curve.csv'); fig,ax=plt.subplots(figsize=(10,6)); ax.plot(curve.sqi_threshold,curve.mae,color=blue,marker='o',ms=3,label='MAE'); ax.set(xlabel='E1 SQI threshold',ylabel='Retained-window MAE (BPM)',title='Figure 6 | Development set: SQI threshold and performance'); ax2=ax.twinx(); ax2.plot(curve.sqi_threshold,curve.output_coverage*100,color=orange,marker='s',ms=3,label='Coverage'); ax2.set_ylabel('Output coverage (%)'); ax.legend(loc='upper left'); ax2.legend(loc='upper right'); save(fig,6,'sqi_threshold')
raw,ecg,pp,ec=waves('40',1); t=np.arange(len(raw))/125; p=bp.ppg_peaks(pp); e=bp.ecg_peaks(ec,'neurokit'); fig,ax=plt.subplots(3,1,figsize=(10,7),sharex=True)
flat=np.abs(np.diff(raw))<=1e-10; edges=np.flatnonzero(np.diff(np.r_[False,flat,False].astype(int))); starts,ends=edges[::2],edges[1::2]; j=np.argmax(ends-starts); left,right=starts[j]/125,ends[j]/125
for a,x,label in [(ax[0],raw,'Raw PPG (NU)'),(ax[1],pp,'Filtered PPG (NU)'),(ax[2],ec,'Filtered ECG (mV)')]: a.plot(t,x,color=blue,lw=.8); a.set_ylabel(label); a.set_xlim(max(0,left-3),min(60,right+3)); a.axvspan(left,right,color=orange,alpha=.25)
ax[1].scatter(t[p],pp[p],color=red,s=12); ax[2].scatter(t[e],ec[e],color=red,s=12); ax[-1].set_xlabel('Time within window (s)'); fig.suptitle(f'Figure 7 | Record 40, window 1: longest flat segment = {(right-left):.3f} s'); save(fig,7,'record_40')
fig,ax=plt.subplots(figsize=(10,6)); bottom=np.zeros(2)
for label,counts,c in [('Within 5 BPM',[int((abs(test.E3-test.ref_hr)<=5).sum()),int((abs(kept.E4-kept.ref_hr)<=5).sum())],blue),('Error > 5 BPM',[int((abs(test.E3-test.ref_hr)>5).sum()),int((abs(kept.E4-kept.ref_hr)>5).sum())],orange),('No output',[int(test.E3.isna().sum()),int(test.E4.isna().sum())],red)]:
    bars=ax.bar(['E3','E4'],counts,bottom=bottom,color=c,label=label); ax.bar_label(bars,labels=[str(n) if n else '' for n in counts],label_type='center',color='white',fontsize=11); bottom+=counts
ax.set(ylabel='Windows (n=104)',title='Figure 8 | Exploratory held-out product outcomes'); ax.legend(loc='lower right'); ax.set_ylim(0,115); save(fig,8,'product_outcomes')
