"""Alternating correctness and the ensuing accuracy. Run from the repo root."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
from figure_style import TEXT,PALETTE,MUTED,BASELINE,figure_grid,use_style,panel_labels,save

use_style()
mpl.rcParams['svg.hashsalt']='ranking'
base=Path(__file__).resolve().parent
p=np.genfromtxt(base/'data/alternation.csv',names=True,delimiter=',')
z=np.genfromtxt(base/'data/width_curve.csv',names=True,delimiter=',')
blue,red=PALETTE['blue'],PALETTE['red']
fig,(a,b)=figure_grid(1,2,TEXT,ratio=.318,width_ratios=[.95,1.18])
# The lower and upper rows show the actual deterministic label functions.
a.set_ylim(-.62,1.62)
a.set_xlim(0,1)
a.grid(False)
a.set_xticks([0,.25,.5,.75,1],['0','.25','.50','.75','1'])
a.set_yticks([1,0],['World +','World −'])
a.tick_params(axis='y',length=0)
a.spines['left'].set_visible(False)
for j,x in enumerate(p['u'][:-1]):
    l=p['u'][j+1]
    for y,color in [(1,blue),(0,red)]:
        ok=j%2!=y
        a.barh(y,x-l,left=l,height=.75,color=color if ok else '#eeeeee',linewidth=.45,edgecolor='white')
        if x-l>.038:
            a.text((l+x)/2,y,str(int(ok)),weight='bold',ha='center',va='center',
                   color='white' if ok else '#474747',fontsize=7)
a.set_xlabel('Within-question score percentile')
a.get_yticklabels()[0].set_color(blue)
a.get_yticklabels()[1].set_color(red)
b.set_xscale('log',base=2)
b.set_xlim(1,132)
b.set_ylim(-.015,1.015)
b.set_xticks([1,2,4,8,16,32,64,128],[1,2,4,8,16,32,64,128])
b.set_yticks([0,.25,.5,.75,1],['0','.25','.50','.75','1'])
b.axvspan(1,8,facecolor='#efefef',zorder=0)
b.axvline(8,color=BASELINE,linestyle=':',linewidth=.75)
b.text(2.8,.924,'Observed budgets',fontsize=7,ha='center',color='#414141')
k,w=z['K'],z['width']
for sign,color,ls in [(1,blue,'-'),(-1,red,'--')]:
    ok=k>=8
    yy=(1+sign*w)/2
    b.plot(k[ok],yy[ok],color=color,ls=ls,linewidth=1.65)
    at=yy[k==64].item()
    b.scatter([64],[at],color=color,s=17,marker='o' if sign==1 else 's',zorder=5)
    b.annotate(f'{at:.3f}',xy=(64,at),xytext=(-6,6*sign),textcoords='offset points',
               fontsize=8,weight='bold',ha='right',color=color,va='bottom' if sign==1 else 'top')
b.plot(k[k<=8],(1+w[k<=8])/2,color='#282828',lw=1.8)
b.text(2.8,.405,'Both 0.500',color='#333333',ha='center',fontsize=7)
b.set_xlabel('Number of candidates, $K$')
b.set_ylabel('Winner accuracy')
panel_labels([a,b])
save(fig,str(base/'ambiguity'))
