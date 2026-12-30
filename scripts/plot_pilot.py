from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, csv,json
base=Path('reports/v2/pilot3')
out=Path('reports/review1')
def read(name):
    with (base/name).open() as f: return list(csv.DictReader(f))
plt.rcParams.update({'font.family':'Times New Roman','font.size':15,'text.color':'#111111','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.grid':True,'grid.color':'#dce2e8','axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
blue,orange='#245788','#b45425'
fig,ax=plt.subplots(figsize=(10,4.1),layout='constrained')
curves=np.mean([json.loads(r['best_curve']) for r in read('r5_slot_summary.csv')],axis=0)
x,b,w=curves.T
ax.fill_between(x,w,b,color='#e5eef6')
for y,label,c,m in [(b,'Best placement',blue,'o'),(w,'Worst placement',orange,'s')]:
    ax.plot(x,y,lw=2.8,color=c,label=label,marker=m,ms=8)
    ax.annotate(f'{y[0]:.3f}',(1,y[0]),xytext=(12,6),textcoords='offset points')
ax.set(xticks=x,ylim=(.789,.866),ylabel='Mean AUROC',xlabel='Depth groups kept out of eight')
ax.legend(ncol=2,frameon=False,loc='lower right')
fig.savefig(out/'Depth_position.png',dpi=200)
fig,ax=plt.subplots(figsize=(10,4.1),layout='constrained')
rows=read('recovery_fraction.csv')
for offset,reg,label,c in [(-.18,'matched','Trained with gaps',blue),(.18,'clean-trained','Trained on complete scans',orange)]:
    vals=[float(next(r['gain_auroc_points'] for r in rows if r['method']==m and r['regime']==reg)) for m in ['E5-nn','E5-linear','E5-mean']]
    bars=ax.barh(np.arange(3)+offset,vals,.31,label=label,color=c)
    ax.bar_label(bars,fmt='%+.2f',padding=6,fontsize=14)
ax.axvline(0,color='#505050',lw=1)
ax.set(yticks=[0,1,2],yticklabels=['Copy nearest group','Estimate between groups','Use training average'],xlim=(-1.3,1.4),xlabel='Change in AUROC points compared with leaving the gap empty')
ax.invert_yaxis()
ax.yaxis.grid(False)
ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.42,1))
fig.savefig(out/'Recovery_comparison.png',dpi=200)
