"""Counterfactual curves and contrasts on the two archive domains."""
import csv
from pathlib import Path
import matplotlib as mpl
import numpy as np
from figure_style import TEXT, BASELINE, PALETTE, figure_grid, panel_labels, use_style, save

use_style()
mpl.rcParams['svg.hashsalt']='ranked-witness'
base=Path(__file__).resolve().parent
c=np.genfromtxt(base/'data/exact_example.csv',delimiter=',',names=True)
rows=[x for x in csv.DictReader((base/'data/observed_cells.csv').open()) if x['nlogs']=='500']
assert len(rows)==119 and c['correction'].max() < 2.e-13
blue,red=PALETTE['blue'],PALETTE['red']
fig,(a,b)=figure_grid(1,2,TEXT,ratio=.358,width_ratios=[1.02,1.05])
k=c['K']
a.set_xscale('log',base=2)
a.set_xticks([1,2,4,8,16,32,64],[1,2,4,8,16,32,64])
a.set_xlim(1,69)
a.set_ylim(27,38.4)
a.set_yticks([28,30,32,34,36,38])
a.axvspan(1,8,facecolor='#eeeeee',zorder=-1)
a.axvline(8,color=BASELINE,ls=':',lw=.8)
a.text(2.8,37.55,'Same law',ha='center',va='top',color='#404040',fontsize=7.5)
a.plot(k[k<=8],c['reference'][k<=8]*100,color='#303030',lw=1.65)
a.scatter([8],[c['reference'][7]*100],zorder=6,marker='o',s=14,color='#303030')
a.annotate('33.23%',(8,33.23),(-2,-7),ha='center',va='top',fontsize=7.5,textcoords='offset points')
for key,col,st,marker,s in [('reference',blue,'-','o',1),('alternative',red,'--','s',-1)]:
    y=c[key]*100
    a.plot(k[k>=8],y[k>=8],color=col,ls=st,lw=1.6)
    a.scatter([64],[y[-1]],marker=marker,color=col,s=14,zorder=4)
    label='Archive' if s==1 else 'Alternative'
    a.annotate(f'{label}  {y[-1]:.2f}%',(64,y[-1]),(-3,4.5*s),
               color=col,ha='right',weight='bold',fontsize=7.25,
               va='bottom' if s==1 else 'top',textcoords='offset points')
a.set_xlabel('Number of candidates, $K$')
a.set_ylabel('Winner accuracy (%)')

b.set_xlim(-1.6,11.6)
b.set_ylim(-8.6,9.4)
b.set_xticks([0,2,4,6,8,10])
b.set_yticks([-8,-4,0,4,8])
for x0,x1,y0,y1 in [(-1.6,0,0,9.4),(0,11.6,-8.6,0)]:
    b.fill_between([x0,x1],y0,y1,facecolor='#efece6',zorder=-5,linewidth=0)
for line in [b.axvline,b.axhline]:
    line(0,color='#5d5d5d',linewidth=.8,zorder=1)
for group,name,col,m in [('choice','Multiple choice',blue,'o'),('code','Code',red,'^')]:
    sub=[x for x in rows if x['domain']==group]
    delta=lambda key: np.array([float(x[key]) for x in sub])*100
    assert np.min(delta('risk'))>=40
    b.scatter(delta('initial'),delta('alternate'),marker=m,color=col,s=18 if m=='o' else 21,
              edgecolors='white',linewidths=.36,alpha=.88,zorder=4,label=name)
b.text(11.1,-7.7,'Opposite signs',ha='right',color='#524538',fontsize=7.5)
b.legend(loc='upper right',frameon=True,edgecolor='none',facecolor='white',framealpha=.94,
         handletextpad=.19,fontsize=7,handlelength=1.2,labelspacing=.25,borderpad=.25)
b.set_xlabel('Archive change (points)')
b.set_ylabel('Alternative change (points)')
panel_labels([a,b])
save(fig,str(base/'witness'))
