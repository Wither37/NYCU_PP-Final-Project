import csv,sys,json,statistics as st
D=sys.argv[1]
for s in('s1','inmem'):
  for k in(10,50):
    b=f'{D}/{s}_n40k_d50_k{k}'
    R=list(csv.DictReader(open(b+'_cuda_gpu_trace.csv')))
    nm=[c for c in R[0] if c=='Name'][0]; du=[c for c in R[0] if c.startswith('Duration')][0]; sc=[c for c in R[0] if c.startswith('Start')][0]
    f={'ns':1e-6,'us':1e-3,'ms':1,'s':1e3}
    u=du[du.index('(')+1:-1] if '(' in du else 'ns'; us=sc[sc.index('(')+1:-1] if '(' in sc else 'ns'
    for key,per in(('accum_rows',55 if s=='s1' else 1),('accum_cols',45)):
      x=sorted((float(r[sc])*f[us],float(r[du])*f[u],r[nm]) for r in R if key in r[nm])
      if not x: continue
      it=[sum(a[1] for a in x[i:i+per]) for i in range(0,len(x),per)]
      sp=[x[i+per-1][0]+x[i+per-1][1]-x[i][0] for i in range(0,len(x)-per+1,per)]
      print(s,k,key,'calls',len(x),'iters',len(it),'iter1 %.3f med2+ %.3f min %.3f max %.3f span %.3f'%(it[0],st.median(it[1:]),min(it[1:]),max(it[1:]),st.median(sp[1:])),{a[2] for a in x})
    j=json.load(open(b+'.json')); print('  json',{a:v for a,v in j.items() if not isinstance(v,(list,dict))})
