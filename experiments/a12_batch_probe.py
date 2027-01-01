"""Exploratory check of study A12: mini-batch size of the CoTM with the update of all classes (validation macro F1 only)."""
import subprocess,sys,json,os,tempfile
from concurrent.futures import ThreadPoolExecutor
d=tempfile.mkdtemp(); J=[]
P={'r52':100,'sector':50,'news20':700}
for ds in ('r52','sector','news20'):
    for B in (64,8,1):
        for s in (2,10):
            for T in (0.1,1.0,10.0):
                if ds=='news20' and B==1 and s==10: continue
                J.append((ds,B,s,T))
def one(j):
    ds,B,s,T=j; o=f'{d}/{ds}_{B}_{s}_{T}.json'
    subprocess.run([sys.executable,'train.py','--fast','--no_test','--dataset',ds,'--readout','cotm','--neg','all','--T',str(T*200),'--clauses','200','--s',str(s),'--P',str(P[ds]),'--epochs','25','--batch',str(B),'--seed','1','--out',o],check=True,stdout=subprocess.DEVNULL)
    e=json.load(open(o))['epochs']; return j,100*max(x['val_f1'] for x in e),e[-1]['sec'],e[-1]['mean_literals']
with ThreadPoolExecutor(30) as ex:
    for r in ex.map(one,J): print(r[0],'val F1 %.1f'%r[1],'%.1f s'%r[2],'lit %.0f'%r[3],flush=True)
