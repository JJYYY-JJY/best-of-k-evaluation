"""Signed vote and detectable changes. Run from the repo root."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
from figure_style import TEXT,PALETTE,BASELINE,figure_grid,use_style,panel_labels,save

use_style()
mpl.rcParams['svg.hashsalt']='ranking'
base=Path(__file__).resolve().parent
cfg=json.loads((base/'data/ballot.json').read_text())
data=np.genfromtxt(base/'data/summary.csv',names=True,delimiter=',')
blue,red=PALETTE['blue'],PALETTE['red']
fig,(a,b)=figure_grid(1,2,TEXT,ratio=.351,width_ratios=[.93,1.12])
c=np.array(cfg['C'],dtype=float)
s=c/abs(c).sum()*100
x=np.arange(1,cfg['m']+1)
a.axhline(0,color='#444444',lw=.8)
a.bar(x,s,color=[blue if u>0 else red for u in s],width=.71)
a.set_xticks(x)
a.set_xlim(.35,8.65)
a.set_ylim(-62,47)
a.set_xlabel('Rank in an eight-answer log (8 wins)')
a.set_ylabel('Signed query probability (%)')
a.set_yticks([-50,-25,0,25])
for j,val in zip(x,s):
    if abs(val)>=1:
        a.annotate(f'{val:+.1f}'.replace('-','−'),(j,val),xytext=(0,2 if val>0 else -2),
                   textcoords='offset points',va='bottom' if val>0 else 'top',ha='center',fontsize=7)
a.text(.04,.845,'Use label',color=blue,transform=a.transAxes,weight='bold',fontsize=7)
a.text(.04,.224,'Reverse label',color=red,transform=a.transAxes,weight='bold',fontsize=7)
b.set_xscale('log',base=2)
b.set_xlim(10.7,69)
b.set_ylim(-1,52)
b.set_xticks([12,16,32,64],[12,16,32,64])
for n,clr,marker,ls in [(500,blue,'o','-'),(2000,PALETTE['green'],'s','--'),(8000,PALETTE['purple'],'^','-.')]:
    z=data[data['n']==n]
    b.plot(z['K'],100*z['margin'],color=clr,marker=marker,ls=ls,lw=1.25,label=f'{n:,} logs')
b.plot(z['K'],z['max_abs']*100,ls=':',lw=1.5,marker='x',color='black',label='Largest observed')
b.set_xlabel('Proposed number of candidates, $K$')
b.set_ylabel('Absolute change (percentage points)')
b.legend(loc='upper left',frameon=True,edgecolor='none',framealpha=1,borderpad=.25,labelspacing=.3)
panel_labels([a,b])
save(fig,str(base/'ballot'))
