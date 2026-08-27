#!/usr/bin/env python3
"""Summarize the auxiliary full-tail CNN/consistency reverberation sweep.

The script validates repeat completeness, writes a condition-by-method summary,
paired differences, and compact tables corresponding to manuscript Tables 3-4.
"""
from __future__ import annotations
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

CONDITIONS=[('anechoic',0.000),('rt60_0.30',0.294),('rt60_0.45',0.439),('rt60_0.60',0.608)]
METHOD_FROM_RUN=[
 ('plain','consistency_only','consistency-only'),
 ('plain','srp_x_consistency','SRP×consistency'),
 ('plain','srp_phat_fair','SRP-PHAT'),
 ('plain','cnn_srp_plain','CNN-plain'),
 ('geometry','cnn_srp_geometry_regularized','CNN-geometry'),
]
METRICS=['precision_5','recall_5','f1_5','matched_mae_deg','pmae5_deg']

def ci(v):
    a=pd.to_numeric(v,errors='coerce').dropna().to_numpy(float)
    if not len(a): return math.nan,math.nan,math.nan,0
    m=float(a.mean())
    if len(a)==1:return m,math.nan,math.nan,1
    se=float(a.std(ddof=1)/np.sqrt(len(a))); q=float(student_t.ppf(.975,len(a)-1))
    return m,m-q*se,m+q*se,len(a)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('root',type=Path); ap.add_argument('--expected-repeats',type=int,required=True); a=ap.parse_args()
    rows=[]; raw={}
    for tag,measured in CONDITIONS:
        for run,method,label in METHOD_FROM_RUN:
            p=a.root/tag/run/'result_test_results.csv'
            if not p.exists(): raise SystemExit(f'Missing {p}')
            d=pd.read_csv(p); d=d[d['split'].astype(str)=='test'].copy() if 'split' in d else d
            d=d[d.method.astype(str)==method].copy()
            reps=sorted(pd.to_numeric(d['repeat'],errors='coerce').dropna().astype(int).unique())
            if len(reps)!=a.expected_repeats: raise SystemExit(f'{tag}/{label}: expected {a.expected_repeats} repeats, got {reps}')
            raw[(tag,label)]=d
            rec={'condition_tag':tag,'measured_t30_s':measured,'method':method,'method_label':label,'repeats':len(reps)}
            for m in METRICS:
                mean,lo,hi,n=ci(d[m]); rec[m+'_mean']=mean; rec[m+'_ci95_low']=lo; rec[m+'_ci95_high']=hi; rec[m+'_n']=n
            rows.append(rec)
    summary=pd.DataFrame(rows)
    summary.to_csv(a.root/'cnn_reverb_summary.csv',index=False)
    pairs=[]
    for tag,measured in CONDITIONS:
        for target,reference,desc in [('CNN-plain','SRP-PHAT','CNN-plain minus SRP'),('CNN-geometry','SRP-PHAT','CNN-geometry minus SRP'),('CNN-geometry','CNN-plain','geometry minus plain')]:
            td=raw[(tag,target)]; rd=raw[(tag,reference)]
            z=td.merge(rd,on='repeat',suffixes=('_t','_r'),validate='one_to_one')
            for m in METRICS:
                mean,lo,hi,n=ci(pd.to_numeric(z[m+'_t'],errors='coerce')-pd.to_numeric(z[m+'_r'],errors='coerce'))
                pairs.append({'condition_tag':tag,'measured_t30_s':measured,'comparison':desc,'metric':m,'repeats':n,'mean_difference':mean,'ci95_low':lo,'ci95_high':hi,'significant':bool(n>1 and math.isfinite(lo) and (lo>0 or hi<0))})
    pd.DataFrame(pairs).to_csv(a.root/'cnn_reverb_paired_differences.csv',index=False)
    g=summary[summary.condition_tag=='anechoic'].set_index('method_label')
    order=['consistency-only','SRP×consistency','CNN-geometry','CNN-plain','SRP-PHAT']
    table3=[]
    for lab in order:
        r=g.loc[lab]; table3.append({'method':lab,'precision_5':r.precision_5_mean,'recall_5':r.recall_5_mean,'f1_5':r.f1_5_mean,'matched_mae_deg':r.matched_mae_deg_mean,'fn_penalized_mae_deg':r.pmae5_deg_mean})
    pd.DataFrame(table3).to_csv(a.root/'table3_anechoic.csv',index=False)
    piv=summary.pivot(index='measured_t30_s',columns='method_label',values='f1_5_mean').reset_index()
    piv=piv[['measured_t30_s','consistency-only','SRP×consistency','SRP-PHAT','CNN-plain','CNN-geometry']]
    piv.to_csv(a.root/'table4_reverberation_f1.csv',index=False)
    print(f'CNN companion summaries written to {a.root}; rows={len(summary)} paired={len(pairs)}')
if __name__=='__main__': main()
