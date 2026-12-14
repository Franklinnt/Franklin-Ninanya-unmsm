"""Cuatro figuras científicas. Ejecutar desde cualquier carpeta:
python generar_figuras.py --csv datos/resumen.csv --salida figuras
Los puntos corresponden a resultados del barrido, no a interpolaciones.
"""
import argparse, csv, itertools
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

DOM={'masa':[.3,.6,1.,1.5],'q':[1,2,3,5,10,20],'vinf':[1,10,40],'inc':[0,90,180],'az':[0,90,180,270]}
KEYS=list(DOM); GRID=list(itertools.product(*DOM.values()))
CATS=['Favorable','Preservado, descartado','Perturbado','Colisión / escape probable','Inconcluso / error']
COL=['#087a62','#b37b24','#c25549','#713c78','#818b97']
BLUE='#4084c5'; INK='#23354a'; MARK={0:'o',90:'^',180:'s'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'axes.titlesize':11,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a3afba','text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','mathtext.fontset':'dejavusans'})

def num(r,k):
    try:return float(r[k])
    except (ValueError,TypeError,KeyError):return np.nan

def yes(r,k):return str(r.get(k)).lower()=='true'

def category(r):
    if yes(r,'util_estricto'):return CATS[0]
    if yes(r,'preserva'):return CATS[1]
    if r.get('estado')=='perturbado':return CATS[2]
    if r.get('estado')=='colisión/escape':return CATS[3]
    return CATS[4]

def load(path):
    with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    seen=set()
    for r in rows:
        key=tuple(num(r,k) for k in KEYS)
        if key not in GRID or key in seen:raise ValueError(f'Configuración inválida o repetida: {key}')
        seen.add(key); idx=GRID.index(key)+1
        if int(num(r,'id'))!=idx:raise ValueError(f'ID incorrecto: {idx}')
        r.update(dict(zip(KEYS,key)));r['id']=idx;r['categoria']=category(r)
    if seen!=set(GRID):raise ValueError(f'Se necesitan 864 combinaciones distintas; se encontraron {len(seen)}.')
    return sorted(rows,key=lambda r:r['id'])

def count(rows):return sum(r['categoria']==CATS[0] for r in rows)
def group(rows,k,x):return [r for r in rows if r[k]==x]
def jitter(r,scale=.29):return (((r['id']*.618033988749895)%1)*2-1)*scale

def setup(fig,bottom):
    # Sin título general ni pie editorial: se incorporan en el informe.
    fig.text(.5,.024,bottom,ha='center',va='bottom',fontsize=9,color='#4b6073')
    fig.subplots_adjust(left=.095,right=.98,top=.91,bottom=.23,wspace=.32)

def legend(fig,rows,angles=False):
    if angles:fig.subplots_adjust(bottom=.31)
    h=[Line2D([],[],linestyle='',marker='o',markersize=6,markeredgewidth=0,color=c,label=f'{s} ({sum(r["categoria"]==s for r in rows)})') for s,c in zip(CATS,COL) if any(r['categoria']==s for r in rows)]
    fig.legend(handles=h,loc='lower center',bbox_to_anchor=(.52,.103 if angles else .087),ncol=4,frameon=False,fontsize=9,columnspacing=1.2,handletextpad=.35)
    if angles:
        h=[Line2D([],[],linestyle='',marker=m,markersize=5,color='#516276',label=f'i = {i}°') for i,m in MARK.items()]
        fig.legend(handles=h,loc='lower center',bbox_to_anchor=(.52,.064),ncol=3,frameon=False,fontsize=8.5)

def style(ax):ax.grid(axis='y',alpha=.22,color='#a8b8c7');ax.set_axisbelow(True)
def shade(ax,x,y,w,h):ax.add_patch(Rectangle((x,y),w,h,facecolor=BLUE,alpha=.15,edgecolor=BLUE,linewidth=1.1,linestyle='--',zorder=0))

def scatter(ax,rows,xx,yy,angles=False,small=False):
    n=0
    for s,c in reversed(list(zip(CATS,COL))):
        for i in (DOM['inc'] if angles else [None]):
            rr=[r for r in rows if r['categoria']==s and (i is None or r['inc']==i)]
            pairs=[(xx(r),yy(r)) for r in rr];pairs=[(x,y) for x,y in pairs if np.isfinite(x) and np.isfinite(y)]
            if not pairs:continue
            n+=len(pairs);x,y=zip(*pairs)
            ax.scatter(x,y,marker=MARK[i] if angles else 'o',s=(13 if small else 21) if s!=CATS[0] else (20 if small else 32),c=c,alpha=.54 if s!=CATS[0] else .91,linewidths=.35 if s==CATS[0] else 0,edgecolors='white' if s==CATS[0] else 'none',zorder=4 if s==CATS[0] else 2)
    return n

def ticks(ax,rows,k):
    xs=DOM[k]; ax.set_xticks(range(len(xs)),[f'{x:g}\n{count(group(rows,k,x))}/{len(group(rows,k,x))}' for x in xs]);ax.set_xlim(-.48,len(xs)-.52)

def logscale(ax,which='y',low=.01):
    getattr(ax,'set_'+which+'scale')('symlog',linthresh=low)

def orbital(r):
    # No inventar elementos elípticos cuando hay escape o no están definidos.
    a,e=num(r,'da_c'),num(r,'de_c')
    if 'c' in r.get('escape_probable','').split(',') or not np.isfinite(a) or not np.isfinite(e):return np.nan
    return max(abs(a)/5,abs(e)/.05)

def orbit_panel(ax,rows,xx):
    good=[r for r in rows if np.isfinite(orbital(r))]; bad=[r for r in rows if not np.isfinite(orbital(r))]
    lo,hi=ax.get_xlim();shade(ax,lo,0,hi-lo,1); ax.axhline(1,color=BLUE,lw=.9,ls='--')
    scatter(ax,good,xx,orbital,True,True)
    # Fila de valores no aplicables: coordenada de presentación, no valor físico.
    for s,c in zip(CATS,COL):
        rr=[r for r in bad if r['categoria']==s]
        if rr:ax.scatter([xx(r) for r in rr],[-.12]*len(rr),c=c,marker='x',s=17,alpha=.65,linewidths=.7)
    logscale(ax,low=.1);ax.set_ylim(-.19,max(1.4,max(orbital(r) for r in good)*1.4));
    top=ax.get_ylim()[1]; yt=[-.12,0,.1,1]+[v for v in [10,100,1000,10000] if v<top]
    ax.set_yticks(yt,['N/A','0','0.1','1']+[f'{v:g}' for v in yt[4:]]);style(ax)
    ax.set_ylabel(r'$K_{orb}=\max(|\Delta a|/5\%,\ |\Delta e|/0.05)$');ax.text(.02,.96,f'{len(good)} con métrica · {len(bad)} N/A',transform=ax.transAxes,va='top',fontsize=8.5,bbox=dict(fc='white',ec='none',alpha=.85,pad=2))

def finish(fig,path):fig.savefig(path,dpi=300);plt.close(fig)

def figures(rows,out):
    n=len(rows); f=count(rows)
    # 1. Mass and mass-distance joint result. Exact 36 spots per pair.
    fig,axs=plt.subplots(1,2,figsize=(12.8,5.4),gridspec_kw={'width_ratios':[1,1.2]})
    ax=axs[0];ticks(ax,rows,'masa');shade(ax,-.48,1,3.96,9);ax.axhline(1,c=BLUE,ls='--',lw=.8);ax.axhline(10,c=BLUE,ls='--',lw=.8)
    assert scatter(ax,rows,lambda r:DOM['masa'].index(r['masa'])+jitter(r),lambda r:num(r,'pico_C_c'),True)==n
    logscale(ax,low=.01);ax.set_ylim(0,max(num(r,'pico_C_c') for r in rows)*1.5);ax.set_ylabel('Aporte radiativo directo máximo [%]');ax.set_xlabel('Masa de C [M☉]\n(favorables / ensayos por masa)');ax.set_title('a) Masa y aporte radiativo');style(ax)
    ax=axs[1];ax.set_xlim(-.5,5.5);ax.set_ylim(-.5,3.5)
    for im,m in enumerate(DOM['masa']):
        for iq,q in enumerate(DOM['q']):
            rr=[r for r in rows if r['masa']==m and r['q']==q]; assert len(rr)==36
            ff=count(rr)
            if ff:shade(ax,iq-.43,im-.37,.86,.74)
            # 6 × 6 distinct locations within a pair, purely visual offsets.
            for j,r in enumerate(rr):
                x=iq+(j%6-2.5)*.108;y=im+(j//6-2.5)*.105
                ax.scatter(x,y,s=11,c=COL[CATS.index(r['categoria'])],marker='o',alpha=.9 if r['categoria']==CATS[0] else .68,lw=0,zorder=3)
            ax.text(iq,im+.39,f'{ff}/36',ha='center',va='bottom',fontsize=8,fontweight='bold' if ff else 'normal',color=INK if ff else '#7d8790')
    ax.set_xticks(range(6),[str(q) for q in DOM['q']]);ax.set_yticks(range(4),[str(m) for m in DOM['masa']]);ax.set_xlabel('Distancia nominal q [UA]');ax.set_ylabel('Masa de C [M☉]');ax.set_title('b) Masa y distancia: 36 ensayos por pareja');ax.grid(False)
    setup(fig,'Azul (a): aporte directo entre 1 y 10 %. Azul (b): ≥1 ensayo favorable por pareja masa–distancia.');legend(fig,rows,True);finish(fig,out/'Figura_01_masa.png')
    # 2. Velocity: radiative and orbital response, split by incl using marker.
    fig,axs=plt.subplots(1,2,figsize=(12.8,5.4));ax=axs[0];ticks(ax,rows,'vinf');shade(ax,-.48,0,2.96,10);ax.axhline(10,c=BLUE,ls='--',lw=.9)
    assert scatter(ax,rows,lambda r:DOM['vinf'].index(r['vinf'])+jitter(r),lambda r:num(r,'pico_total_c'),True)==n
    logscale(ax,low=.1);ax.set_ylim(0,max(num(r,'pico_total_c') for r in rows)*1.5);ax.set_ylabel('Variación instantánea total máxima [%]');ax.set_xlabel('Velocidad asintótica [km/s]\n(favorables / ensayos por velocidad)');ax.set_title('a) Respuesta radiativa');style(ax)
    ax=axs[1];ticks(ax,rows,'vinf');orbit_panel(ax,rows,lambda r:DOM['vinf'].index(r['vinf'])+jitter(r));ax.set_xlabel('Velocidad asintótica [km/s]\n(favorables / ensayos por velocidad)');ax.set_title('b) Respuesta orbital posterior')
    setup(fig,'Azul: (a) variación total ≤10 %; (b) K_orb ≤1. N/A: métrica orbital no aplicable o ausente.');legend(fig,rows,True);finish(fig,out/'Figura_02_velocidad.png')
    # 3. Distance and complete angle geometry. All observations retained.
    fig,axs=plt.subplots(1,2,figsize=(13.4,5.4),gridspec_kw={'width_ratios':[1,1.32]});ax=axs[0];ticks(ax,rows,'q');orbit_panel(ax,rows,lambda r:DOM['q'].index(r['q'])+jitter(r));ax.set_xlabel('Distancia nominal q [UA]\n(favorables / ensayos por distancia)');ax.set_title('a) Distancia y perturbación orbital')
    geo=list(itertools.product(DOM['inc'],DOM['az']));ax=axs[1];ax.set_xlim(-.48,11.52);orbit_panel(ax,rows,lambda r:geo.index((r['inc'],r['az']))+jitter(r,.33));ax.set_xticks(range(12),[f'{a:g}°\n{count([r for r in rows if (r["inc"],r["az"])==(i,a)])}/72' for i,a in geo],fontsize=8)
    for j,i in enumerate(DOM['inc']):ax.text(j*4+1.5,1.015,f'i={i}°',transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=9,color='#516276')
    for x in (3.5,7.5):ax.axvline(x,ls=':',color='#8b9bae',lw=.8)
    ax.set_xlabel('Azimut del periastro (agrupado por inclinación)\n(favorables / 72 ensayos por combinación angular)');ax.set_title('b) Geometría del encuentro',pad=22)
    setup(fig,'Azul: K_orb ≤1. N/A: métrica orbital no aplicable o ausente. Desplazamiento horizontal solo visual.');legend(fig,rows,True);fig.subplots_adjust(top=.86);finish(fig,out/'Figura_03_orbitas.png')
    # 4. Global response: full range, plus a detail of the physical acceptance window.
    fig,axs=plt.subplots(1,2,figsize=(12.8,5.4));a=lambda r:num(r,'pico_C_c');d=lambda r:num(r,'pico_total_c')
    for j,ax in enumerate(axs):
        shade(ax,1,0,9,10);ax.axvline(1,c=BLUE,ls=':',lw=.7);ax.axvline(10,c=BLUE,ls=':',lw=.7);ax.axhline(10,c=BLUE,ls=':',lw=.7)
        if j==0:
            assert scatter(ax,rows,a,d)==n;logscale(ax,'x',.01);logscale(ax,'y',.01);ax.set_xlim(0,max(a(r) for r in rows)*1.5);ax.set_ylim(0,max(d(r) for r in rows)*1.5);ax.set_title(f'a) Los {n} ensayos · rango completo')
        else:
            detail=[r for r in rows if 0<=a(r)<=12 and 0<=d(r)<=12];scatter(ax,detail,a,d);ax.set(xlim=(0,12),ylim=(0,12));ax.set_title(f'b) Ampliación · {len(detail)} puntos (incluye {count(detail)} favorables)')
            ax.text(.97,.05,f'{f} favorables / {n}',transform=ax.transAxes,ha='right',fontsize=12,weight='bold',color=COL[0],bbox=dict(fc='white',ec='none',alpha=.9,pad=3))
        ax.set_xlabel('Aporte directo máximo de C [%]');ax.set_ylabel('Variación instantánea total máxima [%]');style(ax)
    setup(fig,'Azul: aporte directo entre 1 y 10 % y variación total ≤10 %. Verde: cumplimiento de todos los criterios.');legend(fig,rows);finish(fig,out/'Figura_04_general.png')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--csv',type=Path,default=Path(__file__).parent/'datos/resumen.csv');ap.add_argument('--salida',type=Path,default=Path(__file__).parent/'figuras');args=ap.parse_args();args.salida.mkdir(parents=True,exist_ok=True)
    rows=load(args.csv);figures(rows,args.salida)
    # CSVs are placed next to the input for convenient independent audit.
    folder=args.salida.parent/'datos';folder.mkdir(exist_ok=True,parents=True)
    fields=['id',*KEYS,'lum_C','temp_C','q_real','pico_C_c','pico_total_c','da_c','de_c','di_c','dS_c','hz_post_c','hz_total_c','categoria']
    for name,rr in [('favorables.csv',[r for r in rows if r['categoria']==CATS[0]]),('catalogo_clasificado.csv',rows)]:
        with (folder/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields if name=='favorables.csv' else list(rows[0]),extrasaction='ignore');w.writeheader();w.writerows(rr)
    print(Counter(r['categoria'] for r in rows));print('Cuatro figuras exportadas en',args.salida)
if __name__=='__main__':main()
