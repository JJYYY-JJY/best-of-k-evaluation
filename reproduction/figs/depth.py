"""Sharp factors and observed ratios at common score and label caps."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
from figure_style import TEXT,PALETTE,BASELINE,figure_grid,use_style,panel_labels,save

use_style()
mpl.rcParams['svg.hashsalt']='ranking'
base=Path(__file__).resolve().parent
scores=np.genfromtxt(base/'data/sharp.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
one=np.genfromtxt(base/'data/depth_curve.csv',names=True,delimiter=',')
blue,red=PALETTE['blue'],PALETTE['red']
fig,(a,b)=figure_grid(1,2,TEXT,ratio=.36,sharey=True,sharex=True)
for ax in (a,b):
    ax.axhline(1,color='#606060',lw=.85,ls=':')
    ax.axvline(24,color=BASELINE,lw=.75,ls='--')
    ax.set_xlim(14.9,65.3)
    ax.set_ylim(.32,2.31)
    ax.set_xlabel('Scored candidates per question, $d$')
    ax.set_xticks([16,24,32,40,48,56,64])
    ax.set_yticks([.5,1,1.5,2])
    ax.text(24,2.2,'$K+L$',ha='center',va='center',color='#414141',fontsize=8,
            bbox=dict(facecolor='white',edgecolor='none',pad=.55))
a.set_ylabel('MSE relative to depth 16')
z=scores[scores['split']=='choice']
a.plot(z['d'],z['guarantee'],color='#272727',marker='s',label='Ties allowed',lw=1.45)
a.plot(z['d'],z['continuous_bound'],color=blue,ls='--',marker='^',label='No ties',lw=1.4)
a.plot(one['d'],one['ratio_to_K'],color=PALETTE['green'],ls='-.',label="One label per slate",lw=1.2)
a.legend(loc='upper left',bbox_to_anchor=(.01,.91),frameon=True,framealpha=1,edgecolor='none',labelspacing=.31,borderpad=.15)
for sub,colour,sym,ls,name in [('code',red,'s','--','Code'),('choice',blue,'o','-','Multiple choice')]:
    v=scores[scores['split']==sub]
    b.fill_between(v['d'],v['low'],v['high'],color=colour,alpha=.12,lw=0)
    b.plot(v['d'],v['ratio'],color=colour,marker=sym,ls=ls,lw=1.55,label=name)
b.legend(loc='upper left',bbox_to_anchor=(.01,.9),frameon=True,framealpha=1,edgecolor='none',labelspacing=.3,borderpad=.2)
panel_labels([a,b])
save(fig,str(base/'depth'))
