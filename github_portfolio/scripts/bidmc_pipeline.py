#!/usr/bin/env python3
"""BIDMC ECG/PPG educational benchmark. Offline processing, not a medical device.
Run audit, features, stats, report in order. No raw data modification.
"""
import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FS = 125
WIN = 60
NW = 8
SEED = 42
SQI_THRESHOLD = 0.70
MIN_REF = 48
RATE_MIN, RATE_MAX = 30, 220
METHODS = ['E0', 'E1', 'E2', 'ECG_HR']


def read_csv(path):
    d = pd.read_csv(path, skipinitialspace=True)
    d.columns = [str(c).strip().upper() for c in d.columns]
    d = d.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    # CSV timestamps may have been rounded during export. Only reconstruct
    # when the matching WFDB header and the complete CSV row order support it.
    if re.fullmatch(r'bidmc_\d+_Signals\.csv', path.name):
        d = check_wave_time(d, path)
    return d


def check_wave_time(d, path):
    t = d['TIME [S]'].to_numpy(dtype=float)
    if len(t) < 2 or not np.isfinite(t).all():
        raise ValueError(f'{path}: missing/invalid waveform timestamps')
    dt = np.diff(t)
    grid = np.arange(len(t), dtype=float) / FS
    maxerr = float(np.max(np.abs(t-grid)))
    duplicates = int(np.sum(dt == 0))
    d.attrs.update(raw_time_duplicates=duplicates, raw_time_max_error_s=maxerr,
                   time_reconstructed=False)
    if np.any(dt < 0):
        raise ValueError(f'{path}: decreasing waveform timestamps')
    # Already exact (within floating point tolerance): no repair needed.
    if maxerr <= 1e-7 and duplicates == 0:
        return d
    rid = re.fullmatch(r'bidmc_(\d+)_Signals\.csv', path.name).group(1)
    header_name = f'bidmc{rid}.hea'
    candidates = [path.parent/header_name, path.parent.parent/header_name]
    header = next((h for h in candidates if h.is_file()), None)
    if header is None:
        raise ValueError(f'{path}: cannot validate time reconstruction; missing {header_name}')
    tokens = header.read_text().splitlines()[0].split()
    header_fs = float(tokens[2].split('/')[0])
    header_n = int(tokens[3])
    # Match the five-significant-digit export pattern OR exact timestamps.
    rounded = np.array([float(format(v, '.5g')) for v in grid])
    compatible = np.all((np.abs(t-rounded)<=1e-7) | (np.abs(t-grid)<=1e-7))
    if (header_fs != FS or len(t) != header_n or abs(t[0]) > 1e-7
            or maxerr > 0.005001 or not compatible):
        raise ValueError(f'{path}: unsafe time reconstruction; rows={len(t)}, '
                         f'header_rows={header_n}, fs={header_fs}, '
                         f'max_error_s={maxerr:.8f}, duplicates={duplicates}, '
                         f'rounding_compatible={compatible}')
    d['TIME [S]'] = grid
    d.attrs['time_reconstructed'] = True
    print(f'[TIME REPAIR] {path.name}: rows={len(t)}, duplicates={duplicates}, '
          f'max_error_s={maxerr:.6f}; restored from sample index / {FS}', flush=True)
    return d


def paths(root):
    found = {}
    for p in sorted(root.rglob('bidmc_*_Signals.csv')):
        m = re.fullmatch(r'bidmc_(\d+)_Signals\.csv', p.name)
        if not m:
            continue
        rid = m.group(1).zfill(2)
        q = p.with_name(p.name.replace('_Signals.csv', '_Numerics.csv'))
        if rid in found:
            raise ValueError(f'Duplicate signal file for {rid}: {p}')
        found[rid] = (p, q)
    if not found:
        raise FileNotFoundError(f'No bidmc_*_Signals.csv under {root}')
    return found


def layout(root):
    out = root / 'results'
    for sub in ['tables', 'figures', 'reports']:
        (out/sub).mkdir(parents=True, exist_ok=True)
    return out / 'tables', out / 'figures', out / 'reports'


def audit(root, expected):
    tables, _, _ = layout(root)
    found = paths(root/'data')
    ids = sorted(found)
    if expected and len(ids) != expected:
        raise ValueError(f'Expected {expected} records, found {len(ids)}')
    rng = np.random.default_rng(SEED)
    # Fixed record-level holdout; not a claim of patient-level independence.
    ntest = 13 if len(ids) == 53 else max(1, round(len(ids)*0.25))
    test = set(rng.permutation(ids)[:ntest])
    rows = []
    for rid, (p, q) in found.items():
        if not q.is_file():
            raise FileNotFoundError(q)
        s, n = read_csv(p), read_csv(q)
        for d, req in [(s, ['TIME [S]', 'II', 'PLETH']), (n, ['TIME [S]', 'HR', 'PULSE'])]:
            if not set(req).issubset(d.columns):
                raise ValueError(f'{rid}: missing {set(req)-set(d.columns)}')
            t = d['TIME [S]'].to_numpy()
            if not np.isfinite(t).all() or np.any(np.diff(t)<=0):
                raise ValueError(f'{rid}: invalid or duplicate timestamps in {"Signals" if d is s else "Numerics"}; investigate before analysis')
        dt = np.diff(s['TIME [S]'])
        fs = 1/np.median(dt) if len(dt) else np.nan
        if not np.isclose(fs, FS, rtol=.03):
            raise ValueError(f'{rid}: unexpected sampling frequency {fs}')
        row = dict(record=rid, split='test' if rid in test else 'dev',
                   signals=str(p.relative_to(root)), numerics=str(q.relative_to(root)),
                   n_wave=len(s), n_numeric=len(n), fs_est=fs,
                   wave_t0=s['TIME [S]'].min(), wave_t1=s['TIME [S]'].max(),
                   numeric_t0=n['TIME [S]'].min(), numeric_t1=n['TIME [S]'].max(),
                   wave_gap_count=int((dt>1.5/FS).sum()),
                   raw_wave_time_duplicates=s.attrs.get('raw_time_duplicates', 0),
                   raw_wave_time_max_error_s=s.attrs.get('raw_time_max_error_s', 0.),
                   wave_time_reconstructed=s.attrs.get('time_reconstructed', False))
        for d, cols in [(s,['II','PLETH']), (n,['HR','PULSE','SPO2','RESP'])]:
            for c in cols:
                row[f'{c}_missing_fraction'] = d[c].isna().mean() if c in d else np.nan
        rows.append(row)
    manifest = pd.DataFrame(rows)
    manifest.to_csv(tables/'01_manifest.csv', index=False)
    (root/'results'/'config.json').write_text(json.dumps(dict(fs=FS,window_s=WIN,windows_per_record=NW,seed=SEED,sqi_threshold=SQI_THRESHOLD,min_ref_seconds=MIN_REF,rate_range=[RATE_MIN,RATE_MAX],interpolate_max_gap_s=.2,ecg_band=[.5,40],ppg_band=[.5,8],butter_order=4), indent=2))
    print(manifest.groupby('split').size().to_string())
    print(manifest[['n_wave','n_numeric','fs_est','II_missing_fraction','PLETH_missing_fraction','HR_missing_fraction']].describe().to_string())


def short_fill(x, max_gap=25):
    """Only interpolate short interior missing runs; do not extrapolate."""
    x = np.asarray(x, float).copy()
    bad = ~np.isfinite(x)
    frac = bad.mean()
    if frac > .01:
        return None, frac, 'missing_gt_1pct'
    edges = np.flatnonzero(np.diff(np.r_[False, bad, False]))
    for a,b in zip(edges[::2], edges[1::2]):
        if a==0 or b==len(x) or b-a>max_gap:
            return None, frac, 'long_or_edge_gap'
        x[a:b] = np.linspace(x[a-1],x[b],b-a+2)[1:-1]
    return x, frac, 'ok'


def wave_window(d, col, start):
    t = d['TIME [S]'].to_numpy()
    a = np.searchsorted(t, start-1e-7)
    b = np.searchsorted(t, start+WIN-1e-7)
    x = d[col].to_numpy()[a:b]
    idx = np.rint((t[a:b]-start)*FS).astype(int)
    if len(idx) and ((idx<0).any() or (idx>=WIN*FS).any() or len(np.unique(idx))!=len(idx) or np.max(np.abs(t[a:b]-start-idx/FS))>.003):
        return None, np.nan, 'irregular_time_grid'
    grid = np.full(WIN*FS,np.nan)
    grid[idx]=x
    return short_fill(grid)


def ref_window(d,col,start):
    if col not in d:
        return np.nan,0
    subset=d[(d['TIME [S]']>=start+1)&(d['TIME [S]']<start+WIN-1)]
    x=subset[col]
    # Same 1 s edge trim as rate(). Monitor numerics are 1 Hz; count distinct seconds.
    good=x.between(RATE_MIN,RATE_MAX) if col in ['HR','PULSE'] else x.notna()
    sec=np.floor(subset.loc[good,'TIME [S]']).nunique()
    return (float(x[good].mean()) if sec>=MIN_REF else np.nan),int(sec)


def filt(x, low, high):
    sos = signal.butter(4,[low,high],btype='bandpass',fs=FS,output='sos')
    return signal.sosfiltfilt(sos,x)


def ppg_peaks(x):
    # Identical detector for raw and filtered waveforms; threshold relative to amplitude.
    scale = np.percentile(x,95)-np.percentile(x,5)
    if scale<=1e-10:
        return np.array([],dtype=int)
    p,_=signal.find_peaks(x,distance=int(np.ceil(FS*60/RATE_MAX)),prominence=.25*scale)
    return p


def ecg_peaks(x,engine):
    if engine=='neurokit':
        import neurokit2 as nk
        _,info=nk.ecg_peaks(x,sampling_rate=FS,method='neurokit',correct_artifacts=False)
        return np.asarray(info['ECG_R_Peaks'],int)
    # Simple explicit fallback used for smoke tests, not a validated QRS detector.
    y=np.abs(filt(x,5,25))
    scale=np.percentile(y,99)-np.median(y)
    if scale<=1e-10:
        return np.array([],dtype=int)
    return signal.find_peaks(y,distance=int(np.ceil(FS*60/RATE_MAX)),prominence=.35*scale)[0]


def rate(peaks):
    # Trim 1 s at both edges for offline filter boundary transients.
    p=np.asarray(peaks)
    p=p[(p>=FS)&(p<(WIN-1)*FS)]
    if len(p)<3 or (p[-1]-p[0])/FS<.8*(WIN-2):
        return np.nan
    rr=np.diff(p)/FS
    value=60/rr.mean()
    return float(value) if RATE_MIN<=value<=RATE_MAX else np.nan


def quality(raw, clean, peaks):
    """Heuristic SQI: beat shape similarity, valid interval fraction, flat-step check.
    Not a labeled artifact classifier. Uses no reference HR/PR values.
    """
    p=np.asarray(peaks)
    p=p[(p>=FS)&(p<(WIN-1)*FS)]
    rr=np.diff(p)/FS
    if len(rr)<5:
        return 0.,np.nan,np.nan,np.nan
    valid=(rr>=60/RATE_MAX)&(rr<=60/RATE_MIN)
    beats=[]
    for a,b,ok in zip(p[:-1],p[1:],valid):
        if not ok or b-a<4:
            continue
        z=np.interp(np.linspace(0,1,100),np.linspace(0,1,b-a),clean[a:b])
        if z.std()>1e-10:
            beats.append((z-z.mean())/z.std())
    flat=float(np.mean(np.abs(np.diff(raw))<=1e-10))
    if len(beats)<4:
        return 0.,np.nan,float(valid.mean()),flat
    beats=np.asarray(beats)
    template=np.median(beats,axis=0)
    template-=template.mean()
    denom=np.linalg.norm(beats,axis=1)*np.linalg.norm(template)
    corr=np.divide(beats@template,denom,out=np.zeros(len(beats)),where=denom>0)
    shape=float(np.clip(np.median(corr),0,1))
    sqi=shape*float(valid.mean())*(1-flat)
    return float(sqi),shape,float(valid.mean()),flat


def savefig(fig,path):
    fig.tight_layout(); fig.savefig(path,dpi=180,bbox_inches='tight'); plt.close(fig)


def waveform_plot(raw,clean,peaks,ecg,ep,rid,w,figures):
    t=np.arange(WIN*FS)/FS
    fig,axs=plt.subplots(3,1,figsize=(10,6),sharex=True)
    for ax,x,title in zip(axs,[raw,clean,ecg],['Raw PPG','Filtered PPG and detected peaks','Filtered ECG and detected R peaks']):
        if x is not None: ax.plot(t,x,lw=.8)
        ax.set_ylabel(title); ax.grid(alpha=.2)
    for ax,x,p in [(axs[1],clean,peaks),(axs[2],ecg,ep)]:
        if x is not None and len(p): ax.scatter(t[p],x[p],s=10,zorder=3)
    axs[-1].set(xlim=(0,10),xlabel='Time within window (s)')
    fig.suptitle(f'Record {rid}, window {w} (first 10 s)')
    savefig(fig,figures/f'waveform_{rid}_{w}.png')


def features(root,engine):
    tables, figures, _=layout(root)
    m=pd.read_csv(tables/'01_manifest.csv',dtype={'record':str})
    rows=[]; plotted=set()
    for row in m.itertuples(index=False):
        s,n=read_csv(root/row.signals),read_csv(root/row.numerics)
        rid=row.record
        for w in range(NW):
            start=w*WIN
            raw,pm,ps=wave_window(s,'PLETH',start)
            eraw,em,es=wave_window(s,'II',start)
            ref,nref=ref_window(n,'HR',start)
            pulse,npulse=ref_window(n,'PULSE',start)
            r=dict(record=rid,split=row.split,window=w+1,start_s=start,end_s=start+WIN,
                   ref_hr=ref,ref_pulse=pulse,ref_hr_seconds=nref,ref_pulse_seconds=npulse,
                   ppg_missing_fraction=pm,ecg_missing_fraction=em,ppg_status=ps,ecg_status=es,
                   E0=np.nan,E1=np.nan,E2=np.nan,ECG_HR=np.nan,PPG_SQI=np.nan,ECG_SQI=np.nan,
                   shape_corr=np.nan,valid_interval_fraction=np.nan,flat_fraction=np.nan,
                   ppg_amplitude=np.nan,mean_rr_s=np.nan,ppg_mean_interval_s=np.nan,
                   ppg_raw_peaks=0,ppg_filtered_peaks=0,ecg_r_peaks=0,e2_status='no_ppg',ecg_engine=engine)
            clean=ec=None; pp=ep=np.array([],dtype=int)
            if raw is not None:
                clean=filt(raw,.5,8)
                p0,pp=ppg_peaks(raw),ppg_peaks(clean)
                r.update(E0=rate(p0),E1=rate(pp),ppg_raw_peaks=len(p0),ppg_filtered_peaks=len(pp),ppg_amplitude=float(np.percentile(clean,95)-np.percentile(clean,5)))
                if len(pp)>1: r['ppg_mean_interval_s']=float(np.diff(pp).mean()/FS)
                sqi,shape,iv,flat=quality(raw,clean,pp)
                r.update(PPG_SQI=sqi,shape_corr=shape,valid_interval_fraction=iv,flat_fraction=flat)
                r['e2_status']='invalid_rate' if not np.isfinite(r['E1']) else ('low_sqi' if sqi<SQI_THRESHOLD else 'accepted')
                if r['e2_status']=='accepted': r['E2']=r['E1']
            if eraw is not None:
                ec=filt(eraw,.5,40)
                try:
                    ep=ecg_peaks(ec,engine)
                    r['ECG_HR']=rate(ep)
                    r['ecg_r_peaks']=len(ep)
                    if len(ep)>1: r['mean_rr_s']=float(np.diff(ep).mean()/FS)
                    r['ECG_SQI']=quality(eraw,ec,ep)[0]
                    if not np.isfinite(r['ECG_HR']): r['ecg_status']='invalid_rate'
                except (ValueError,IndexError,ZeroDivisionError) as e:
                    r['ecg_status']=f'peak_error:{type(e).__name__}'
            rows.append(r)
            # Deterministic examples per split, including poor-quality examples when available.
            if raw is not None and clean is not None:
                tag=(row.split, 'low' if r['PPG_SQI']<SQI_THRESHOLD else 'high')
                if tag not in plotted:
                    waveform_plot(raw,clean,pp,ec,ep,rid,w+1,figures); plotted.add(tag)
        print(f'{rid}: {NW} windows',flush=True)
    d=pd.DataFrame(rows)
    d.to_csv(tables/'02_window_features.csv',index=False)
    print(d.groupby('split')[['ref_hr','E0','E1','E2','ECG_HR']].count().to_string())


def icc_a1(a,b):
    """Two-way absolute-agreement single-measurement ICC(A,1) point estimate."""
    x=np.column_stack([a,b]); n,k=x.shape
    if n<3: return np.nan
    mu=x.mean(); rr=x.mean(axis=1); cc=x.mean(axis=0)
    msr=k*np.sum((rr-mu)**2)/(n-1)
    msc=n*np.sum((cc-mu)**2)/(k-1)
    mse=np.sum((x-rr[:,None]-cc[None,:]+mu)**2)/((n-1)*(k-1))
    den=msr+(k-1)*mse+k*(msc-mse)/n
    return (msr-mse)/den if abs(den)>1e-12 else np.nan


def agree_values(ref,est):
    d=est-ref; bias=d.mean(); sd=d.std(ddof=1)
    return np.array([bias,bias-1.96*sd,bias+1.96*sd,icc_a1(ref,est)])


def record_agreement(d,method,refcol='ref_hr',bootstrap=2000):
    pair=d.dropna(subset=[method,refcol]).groupby('record')[[refcol,method]].mean()
    a,b=pair[refcol].to_numpy(),pair[method].to_numpy()
    n=len(a)
    if n<3: return {'records':n},pair
    v=agree_values(a,b)
    rng=np.random.default_rng(SEED)
    bs=np.array([agree_values(a[i],b[i]) for i in rng.integers(0,n,size=(bootstrap,n))])
    out=dict(records=n,mean_ref=a.mean(),mean_est=b.mean(),record_mean_mae=np.abs(b-a).mean(),record_mean_rmse=np.sqrt(np.mean((b-a)**2)))
    for j,key in enumerate(['bias','loa_lower','loa_upper','icc_a1']):
        good=bs[:,j][np.isfinite(bs[:,j])]
        lo,hi=np.percentile(good,[2.5,97.5]) if len(good) else (np.nan,np.nan)
        out.update({key:v[j],key+'_ci_low':lo,key+'_ci_high':hi,key+'_bootstrap_valid':len(good)})
    if np.std(a)>0 and np.std(b)>0:
        out['pearson_r']=stats.pearsonr(a,b).statistic
        out['spearman_r']=stats.spearmanr(a,b).statistic
    diff=b-a
    out['shapiro_p']=stats.shapiro(diff).pvalue if np.std(diff)>0 else np.nan
    if np.std((a+b)/2)>0:
        fit=stats.linregress((a+b)/2,diff)
        out.update(proportional_bias_slope=fit.slope,proportional_bias_p=fit.pvalue)
    return out,pair


def window_metrics(d,method,refcol='ref_hr'):
    eligible=d[refcol].notna(); valid=eligible&d[method].notna()
    err=(d.loc[valid,method]-d.loc[valid,refcol]).to_numpy()
    return dict(total_windows=len(d),ref_valid_windows=int(eligible.sum()),output_windows=int(d[method].notna().sum()),paired_windows=int(valid.sum()),
                paired_records=d.loc[valid,'record'].nunique(),output_coverage=d[method].notna().mean(),ref_eligible_coverage=valid.sum()/eligible.sum() if eligible.any() else np.nan,
                mae=np.mean(np.abs(err)) if len(err) else np.nan,rmse=np.sqrt(np.mean(err**2)) if len(err) else np.nan,
                bias_window=np.mean(err) if len(err) else np.nan,within_5bpm=np.mean(np.abs(err)<=5) if len(err) else np.nan,
                joint_success_le5= np.sum(np.abs(err)<=5)/eligible.sum() if eligible.any() else np.nan)


def ba_plot(pair,method,refcol,out,figures,label):
    if len(pair)<3: return
    a,b=pair[refcol],pair[method]; m=(a+b)/2; d=b-a
    bias=d.mean(); sd=d.std(ddof=1)
    fig,ax=plt.subplots(figsize=(6,4.5)); ax.scatter(m,d,alpha=.75)
    for y,name in [(bias,'Bias'),(bias-1.96*sd,'Lower LoA'),(bias+1.96*sd,'Upper LoA')]:
        ax.axhline(y,ls='-' if name=='Bias' else '--',label=f'{name}: {y:.2f}')
    ax.set(xlabel='Mean of methods (BPM)',ylabel='Estimate - reference (BPM)',title=f'{label}: {method} vs {refcol} (record means)'); ax.legend(fontsize=8)
    savefig(fig,figures/f'BA_{label}_{method}_{refcol}.png')
    fig,ax=plt.subplots(figsize=(5,5)); ax.scatter(a,b,alpha=.75); low=min(a.min(),b.min()); high=max(a.max(),b.max()); ax.plot([low,high],[low,high],'--'); ax.set(xlabel=f'{refcol} (BPM)',ylabel=f'{method} (BPM)',title=f'{label}: paired record means'); ax.set_aspect('equal',adjustable='box'); savefig(fig,figures/f'scatter_{label}_{method}_{refcol}.png')


def regression(d,tables,figures):
    import statsmodels.formula.api as smf
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, r2_score
    z=d.dropna(subset=['E1','ref_hr','PPG_SQI']).copy()
    z['abs_error']=(z.E1-z.ref_hr).abs()
    if z.record.nunique()<3 or z.PPG_SQI.nunique()<2:
        print('Regression skipped: insufficient groups or SQI variation'); return
    # Exploratory all-record association, cluster-robust SE at record level.
    mod=smf.ols('abs_error ~ PPG_SQI',data=z).fit(cov_type='cluster',cov_kwds={'groups':z.record})
    ci=mod.conf_int(); pd.DataFrame({'term':mod.params.index,'coef':mod.params.values,'p_value':mod.pvalues.values,'ci_low':ci.iloc[:,0].values,'ci_high':ci.iloc[:,1].values}).to_csv(tables/'07_regression.csv',index=False)
    nfold=min(5,z.record.nunique()); cv=GroupKFold(n_splits=nfold)
    pred=cross_val_predict(LinearRegression(),z[['PPG_SQI']],z.abs_error,groups=z.record,cv=cv)
    pd.DataFrame([dict(records=z.record.nunique(),windows=len(z),group_cv_folds=nfold,cv_mae=mean_absolute_error(z.abs_error,pred),cv_r2=r2_score(z.abs_error,pred),ols_r2=mod.rsquared)]).to_csv(tables/'08_regression_cv.csv',index=False)
    fig,ax=plt.subplots(figsize=(6,4)); ax.scatter(z.PPG_SQI,z.abs_error,alpha=.35); x=np.linspace(z.PPG_SQI.min(),z.PPG_SQI.max(),100); ax.plot(x,mod.predict(pd.DataFrame({'PPG_SQI':x}))); ax.set(xlabel='PPG SQI',ylabel='Absolute error (BPM)',title='Exploratory SQI-error association'); savefig(fig,figures/'SQI_error_regression.png')


def analyze(root):
    tables,figures,_=layout(root)
    d=pd.read_csv(tables/'02_window_features.csv',dtype={'record':str})
    if d.duplicated(['record','window']).any(): raise ValueError('Duplicate record/window')
    cols=['ref_hr','ref_pulse','E0','E1','E2','ECG_HR','PPG_SQI','ECG_SQI']
    # Window distribution is descriptive only; inferential analysis uses records/groups.
    d.groupby('split')[cols].describe().to_csv(tables/'03_descriptive.csv')
    d.groupby(['split','ppg_status','e2_status'],dropna=False).size().rename('windows').reset_index().to_csv(tables/'03_qc_counts.csv',index=False)
    metrics=[]; agreement=[]; tests=[]; pairs=[]
    for label,sub in [('dev',d[d.split=='dev']),('test',d[d.split=='test']),('all_exploratory',d)]:
        if sub.empty: continue
        common=sub.dropna(subset=['ref_hr','E0','E1','E2'])
        for population,ds in [('all_eligible',sub),('common_E0_E1_E2',common)]:
            for method in METHODS[:3]:
                metrics.append(dict(split=label,population=population,method=method,reference='ref_hr',**window_metrics(ds,method)))
        for method,ref in [(m,'ref_hr') for m in METHODS]+[('E1','ref_pulse'),('E1','ECG_HR')]:
            if (method,ref) not in [(m,'ref_hr') for m in METHODS[:3]]:
                metrics.append(dict(split=label,population='all_eligible',method=method,reference=ref,**window_metrics(sub,method,ref)))
            result,pair=record_agreement(sub,method,ref)
            agreement.append(dict(split=label,method=method,reference=ref,**result))
            if len(pair):
                p=pair.reset_index().rename(columns={ref:'reference_value',method:'estimate_value'}); p['split']=label; p['method']=method;p['reference']=ref; pairs.append(p)
            if label in ['test','all_exploratory'] and (method,ref) in [('E1','ref_hr'),('E2','ref_hr'),('ECG_HR','ref_hr')]: ba_plot(pair,method,ref,result,figures,label)
        # Main filter test: compare record-mean absolute errors on common E0/E1 windows.
        p=sub.dropna(subset=['E0','E1','ref_hr']).copy()
        p['ae0']=(p.E0-p.ref_hr).abs();p['ae1']=(p.E1-p.ref_hr).abs()
        g=p.groupby('record')[['ae0','ae1']].mean(); delta=g.ae1-g.ae0
        if len(delta)>=3:
            n=len(delta); se=delta.std(ddof=1)/np.sqrt(n); half=stats.t.ppf(.975,n-1)*se
            nz=delta[np.abs(delta)>1e-10]; signp=stats.binomtest(int((nz<0).sum()),len(nz),.5).pvalue if len(nz) else 1.
            tests.append(dict(split=label,records=n,common_windows=len(p),mean_E0_MAE=g.ae0.mean(),mean_E1_MAE=g.ae1.mean(),mean_change=delta.mean(),change_ci_low=delta.mean()-half,change_ci_high=delta.mean()+half,paired_t_p=stats.ttest_rel(g.ae1,g.ae0).pvalue if se>0 else np.nan,sign_test_p=signp,shapiro_p=stats.shapiro(delta).pvalue if delta.std()>0 else np.nan))
        # Coverage vs accuracy curve: dev exploratory only, no test threshold selection.
        if label=='dev':
            curve=[]
            for th in np.arange(0,1.01,.05):
                z=sub.copy();z['gated']=z.E1.where(z.PPG_SQI>=th)
                curve.append(dict(sqi_threshold=th,**window_metrics(z,'gated')))
            c=pd.DataFrame(curve); c.to_csv(tables/'09_dev_threshold_curve.csv',index=False)
            fig,ax=plt.subplots(figsize=(6,4));ax.plot(c.ref_eligible_coverage*100,c.mae,'o-');ax.set(xlabel='Coverage among reference-valid windows (%)',ylabel='MAE (BPM)',title='Development set: quality gating trade-off');savefig(fig,figures/'coverage_accuracy_dev.png')
    pd.DataFrame(metrics).to_csv(tables/'04_window_metrics.csv',index=False)
    pd.DataFrame(agreement).to_csv(tables/'05_record_agreement.csv',index=False)
    pd.DataFrame(tests).to_csv(tables/'06_paired_filter_test.csv',index=False)
    if pairs: pd.concat(pairs,ignore_index=True).to_csv(tables/'05_record_pairs.csv',index=False)
    regression(d,tables,figures)
    import seaborn as sns
    if d.PPG_SQI.notna().any():
        fig,ax=plt.subplots(figsize=(6,4)); sns.histplot(data=d,x='PPG_SQI',hue='split',bins=20,element='step',ax=ax); ax.axvline(SQI_THRESHOLD,ls='--'); ax.set(title='PPG signal quality distribution'); savefig(fig,figures/'sqi_distribution.png')
    # Matplotlib comparison plot on held-out windows.
    test=d[d.split=='test']; vals=[(test[m]-test.ref_hr).abs().dropna().to_numpy() for m in METHODS[:3]]
    if all(len(v)>0 for v in vals):
        fig,ax=plt.subplots(figsize=(6,4));ax.boxplot(vals,tick_labels=METHODS[:3],showmeans=True);ax.set(ylabel='Absolute error (BPM)',title='Test set: available windows (different coverage)');savefig(fig,figures/'test_error_boxplot.png')
    print(pd.DataFrame(metrics).query("split=='test' and population=='all_eligible' and reference=='ref_hr'")[['method','paired_windows','mae','rmse','ref_eligible_coverage','joint_success_le5']].to_string(index=False))


def report(root):
    tables,figures,reports=layout(root)
    d=pd.read_csv(tables/'02_window_features.csv',dtype={'record':str})
    m=pd.read_csv(tables/'04_window_metrics.csv'); a=pd.read_csv(tables/'05_record_agreement.csv'); t=pd.read_csv(tables/'06_paired_filter_test.csv') if (tables/'06_paired_filter_test.csv').stat().st_size>1 else pd.DataFrame()
    def block(df): return '```text\n'+df.round(4).to_string(index=False)+'\n```\n'
    p=m[(m.split=='test')&(m.population=='all_eligible')&(m.reference=='ref_hr')]
    q=a[(a.split=='test')&(a.reference=='ref_hr')]
    text='# BIDMC ECG/PPG analysis report\n\n'
    text+=f'{d.record.nunique()} records; {len(d)} planned windows; ECG engine: {d.ecg_engine.iloc[0]}. Fixed SQI threshold {SQI_THRESHOLD}.\n\n'
    text+='## Held-out window-level descriptive performance\n'+block(p)
    text+='## Held-out record-mean agreement\n'+block(q)
    text+='## Paired filter comparison (record level)\n'+block(t)
    for fn in ['07_regression.csv','08_regression_cv.csv']:
        if (tables/fn).exists(): text+='## Exploratory regression\n'+block(pd.read_csv(tables/fn))
    text+='## Figures\n'+''.join(f'\n![{p.stem}](../figures/{p.name})\n' for p in sorted(figures.glob('*.png')))
    text+='\n## Interpretation limits\n- Monitor HR is a comparator, not expert-adjudicated truth. Reference numerics are averaged over the inner 58 seconds of each 60-second window, consistent with the peak boundary trim. PPG pulse rate and ECG heart rate can differ physiologically.\n- ICU records are not wearable motion recordings; artifact rules and 5 BPM are exploratory engineering criteria.\n- Windows within a record are dependent; agreement is calculated on record means, not instantaneous readings. Percentile bootstrap CIs resample records; small held-out samples yield uncertain intervals.\n- E2 selectively abstains. Compare coverage and joint success, not only MAE. Common E0/E1/E2 windows make E1 and E2 numerically identical.\n- The fixed split is by record; verify whether patient identities are distinct before claiming patient-level validation.\n- Offline zero-phase filtering is not a real-time implementation. No clinical or regulatory validation is claimed.\n'
    (reports/'analysis_report.md').write_text(text,encoding='utf-8')
    print(reports/'analysis_report.md')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['audit','features','stats','report','all']);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--expected-records',type=int,default=53);p.add_argument('--ecg-engine',choices=['neurokit','scipy'],default='neurokit');args=p.parse_args();root=args.root.resolve()
    if args.stage in ['audit','all']: audit(root,args.expected_records)
    if args.stage in ['features','all']: features(root,args.ecg_engine)
    if args.stage in ['stats','all']: analyze(root)
    if args.stage in ['report','all']: report(root)

if __name__=='__main__': main()
