"""Render current MS/SI numerical results to PNGs without fitting or simulation.

These portable redraws use the saved manuscript results. Manual schematics are
copied from the clean documents. Historical plotting implementations remain in
the domain-specific code directories; this is the supported compact-data entry.
"""
from pathlib import Path
import sys,shutil,importlib.util
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from package_paths import ROOT,DATA
S=DATA/'source_data'; A=DATA/'analyses'; COLORS=['#e59626','#9abf37','#69bad3','#5177c4']

def save(fig,path):
    fig.savefig(path,dpi=220,bbox_inches='tight',facecolor='white');plt.close(fig)

def table(path):return pd.read_csv(path)

def main2(out):
    fig,axs=plt.subplots(2,2,figsize=(9,6),layout='constrained')
    titles=['Mean infected counties at day 60','SD infected counties at day 60','Mean invasion speed','SD invasion speed']
    for panel,ax,title in zip('abcd',axs.flat,titles):
        t=table(S/f'Fig2/heatmap_{panel}.csv');value=t.columns[-1];pivot=t.pivot(index='r',columns='R0',values=value).sort_index()
        im=ax.pcolormesh(pivot.columns,1/pivot.index,pivot.values,cmap='Spectral_r',shading='nearest')
        ax.set(yscale='log',xlabel='$R_0$',ylabel='$1/r$',title=f'{panel}. {title}');fig.colorbar(im,ax=ax)
    save(fig,out/'Fig2.png')

def geometry(northeast=True):
    import geopandas as gpd
    from shapely import wkt
    name='Fig3b_northeast_boundaries_WKT.csv' if northeast else 'county_boundaries_WKT.csv'
    t=pd.read_csv(S/'Fig3'/name,dtype={'fips':str});key=next(c for c in t if 'wkt' in c.lower())
    return gpd.GeoDataFrame(t.drop(columns=key),geometry=t[key].map(wkt.loads),crs='EPSG:4269')

def draw_map(ax,geo,values,northeast=True):
    z=geo.copy();lookup=dict(zip(values.county_index.astype(int),values.daily_new_infections))
    # Geometry includes shapefile-only counties; model FIPS are joined explicitly.
    county=table(S/'metadata/county_index_population.csv');county['fips']=county.fips.astype(str).str.zfill(5)
    model=dict(zip(county.fips,county.county_index));z['model_index']=z.fips.astype(str).str.zfill(5).map(model)
    z['value']=z.model_index.map(lookup).fillna(0).clip(lower=1)
    if not northeast:z=z.cx[-125:-66,24:50]
    z.plot(ax=ax,column='value',cmap='YlOrRd',norm=LogNorm(1,max(10,float(z.value.max()))),linewidth=.1,edgecolor='grey')
    ax.set_axis_off()

def spatial(figlabel,out):
    main=figlabel=='3';rvalues=[20.,1.,.1,.025]
    geo=geometry()
    fig,axs=plt.subplots(3,4,figsize=(13,9),layout='constrained')
    main_high=table(S/'Fig3/highlighted_trajectories.csv') if main else None
    for j,r in enumerate(rvalues):
        if main:
            t=table(S/f'Fig3/trajectories_r{r}.csv');h=main_high[np.isclose(main_high.r,r)]
            v=table(S/f'Fig3/day60_county_infections_r{r}.csv');sel=table(S/'Fig3/highlighted_realization_ids.csv');rep=int(sel[np.isclose(sel.r,r)].highlighted_realization_id.iloc[0]);v=v[v.realization_id==rep]
        else:
            allrows=table(DATA/'si_spatial/S1_trajectories.csv');t=allrows[np.isclose(allrows.condition,r)];h=t[t.highlighted==1]
            v=table(DATA/'si_spatial/S1_map_values.csv');v=v[np.isclose(v.condition,r)]
        for _,group in t.groupby('realization_id'):axs[0,j].plot(group.day_index,group.infected_counties,color=COLORS[j],alpha=.15,lw=.4)
        axs[0,j].plot(h.day_index,h.infected_counties,color=COLORS[j],lw=2);axs[0,j].set(title=f'$r={r:g}$',xlabel='Day index',ylabel='Infected counties')
        draw_map(axs[1,j],geo,v);axs[1,j].set_title('Day 60, northeast')
        if main:
            axs[2,0].plot(h.day_index,h.infected_counties,color=COLORS[j],label=f'r={r:g}');axs[2,0].set(xlabel='Day index',ylabel='Highlighted trajectory')
            for ax in axs[2,1:]:ax.set_visible(False)
        else:draw_map(axs[2,j],geometry(False),v,False)
    if main:axs[2,0].legend()
    save(fig,out/f'Fig{figlabel}.png')

def main4(out):
    path=ROOT/'codes/fig4/fig4_plot_original_style.py'
    spec=importlib.util.spec_from_file_location('current_fig4_renderer',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    t=table(S/'Fig4/all_WIS_predictions.csv');t=t[t.displayed_in_main_Fig4==1]
    dfs={r:t[np.isclose(t.R0,float(r))].rename(columns={'lo95':'lo','hi95':'hi','covers95':'covers'}) for r in m.R0S}
    m.RES=out
    # Original renderer writes a PDF as well; the supported entry retains PNG only.
    m.compose(dfs)
    (out/'fig4_original_style.png').replace(out/'Fig4.png')
    (out/'fig4_original_style.pdf').unlink(missing_ok=True)

def main5(out):
    fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for panel,ax in zip('ab',axs):
        t=table(S/f'Fig5{panel}/predictions_median_and_95_intervals.csv')
        for _,r in t.iterrows():
            c='#9e80bf' if np.any(np.isclose(r.true_r,[.06,.3,.6])) else '#87ceeb'
            ax.errorbar(r.true_r,r['median'],yerr=[[r['median']-r.lo95],[r.hi95-r['median']]],fmt='o',color=c,capsize=4)
        ax.plot(t.true_r,t.true_r,'x',color='#ff5100');ax.set(xscale='log',yscale='log',xlabel='True $r$',ylabel='Inferred $r$',title=panel,xlim=(.01,6),ylim=(.01,6) if panel=='a' else (.004,40))
    save(fig,out/'Fig5.png')

def si2(out):
    t=table(DATA/'si_spatial/S2_trajectories.csv');fig,axs=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for j,(lam,g) in enumerate(t.groupby('condition')):
        for _,h in g.groupby('realization_id'):axs[0,j].plot(h.day_index,h.infected_counties,color=COLORS[j],alpha=.15,lw=.4)
        h=g[g.highlighted==1];axs[0,j].plot(h.day_index,h.infected_counties,color=COLORS[j],lw=2);axs[0,j].set_title(f'Poisson mixture, lambda={lam:g}')
        axs[1,0].plot(h.day_index,h.infected_counties,color=COLORS[j],label=f'lambda={lam:g}')
        v=g.groupby('day_index').infected_counties.std(ddof=0);axs[1,1].plot(v.index,v,color=COLORS[j])
    axs[1,0].legend();axs[1,0].set_title('L1 medoid trajectories');axs[1,1].set_title('SD across 300 outbreaks');axs[1,2].set_visible(False)
    for ax in axs.flat:
        if ax.get_visible():ax.set(xlabel='Day index',ylabel='Infected counties')
    save(fig,out/'FigS2.png')

def si3(out):
    t=table(S/'Fig4/original_test_coverage.csv');t=t[(t.method=='wis120')&(~np.isclose(t.true_r,20))]
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for ax,(r0,g) in zip(axs,t.groupby('R0')):
        for r,h in g.groupby('true_r'):ax.plot(h.nominal_coverage,h.empirical_coverage,lw=.8,label=f'{r:g}')
        ax.plot([0,1],[0,1],'--',color='.5');ax.set(title=f'$R_0={r0:g}$',xlabel='Nominal coverage',ylabel='Empirical coverage',xlim=(0,1),ylim=(0,1))
    axs[-1].legend(fontsize=6,ncols=3);save(fig,out/'FigS3.png')

def si5(out):
    fig,axs=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    ref=table(S/'Fig5a/target_generating_Rtx_manuscript_reference.csv').filter(regex='^day_index_').to_numpy()
    for i,panel in enumerate('ab'):
        t=table(S/f'Fig5{panel}/national_inferred_Rt_and_incidence.csv');rcol='true_r' if 'true_r' in t else 'r'
        day=next(c for c in ['day_index','simulation_day'] if c in t);rt=next(c for c in ['inferred_national_Rt','national_inferred_Rt','inferred_Rt','Rt','Rt_inferred','Rt_mean'] if c in t)
        for j,r in enumerate([.025,.1,1.]):
            ax=axs[i,j];g=t[np.isclose(t[rcol],r)];ax.plot(np.arange(60),ref.T,color='.7',alpha=.03,lw=.3)
            ax.plot(g[day],g[rt],color='k' if panel=='a' else '#286bb0',lw=2);ax.set(title=f'Panel {panel}, r={r:g}',xlabel='Day index',ylabel='$R_t$')
    save(fig,out/'FigS5.png')

def si6(out):
    t=table(A/'fig5_wis_calibration_2x7_20261203/results/coverage_curves.csv');fig,axs=plt.subplots(2,7,figsize=(17,5),layout='constrained')
    for i,panel in enumerate('ab'):
        for ax,(r,h) in zip(axs[i],t[t.panel.astype(str).str.replace('Fig5','')==panel].groupby('encoder_context_r')):
            ax.plot(h.nominal_coverage,h.empirical_coverage,color=h.color.iloc[0]);ax.plot([0,1],[0,1],'--',color='.5');ax.set(title=f'{panel}, r={r:g}',xlabel='Nominal',ylabel='Empirical',xlim=(0,1),ylim=(0,1))
    save(fig,out/'FigS6.png')

AXES=['size','split','migrate','migstruct'];STRENGTHS=[0,.1,.25,.5];SC=['#7b8188','#65a7cd','#286bb0','#c44e22']
def si7(out):
    t=table(DATA/'sensitivity/wis_perturbation_repeat/results_all.csv');fig,axs=plt.subplots(4,4,figsize=(11,11),layout='constrained')
    for i,axis in enumerate(AXES):
        for j,s in enumerate(STRENGTHS):
            g=t[(t.axis==('baseline' if s==0 else axis))&np.isclose(t.sigma,s)];ax=axs[i,j]
            ax.scatter(g.r_true,g.r_hat,s=6,color=SC[j],alpha=.2);ax.plot([.01,20],[.01,20],'--',color='.4');ax.set(xscale='log',yscale='log',xlabel='True r',ylabel='Estimated r',title=f'{axis}, s={s:g}',xlim=(.01,20),ylim=(.01,20))
    save(fig,out/'FigS7.png')

def si8(out):
    t=table(DATA/'sensitivity/sensitivity_reliability/reliability_metrics.csv');rs=sorted(t.r_true.unique());fig,axs=plt.subplots(4,len(rs),figsize=(17,10),layout='constrained')
    for i,axis in enumerate(AXES):
        for j,r in enumerate(rs):
            ax=axs[i,j]
            for s,c in zip(STRENGTHS,SC):
                g=t[(t.axis==('baseline' if s==0 else axis))&np.isclose(t.sigma,s)&np.isclose(t.r_true,r)];ax.plot(g.nominal_level,g.observed_coverage,color=c,label=f'{s:g}')
            ax.plot([0,1],[0,1],'--',color='.5');ax.set(title=f'{axis}, r={r:g}',xlim=(0,1),ylim=(0,1))
    axs[0,-1].legend(title='s',fontsize=6);save(fig,out/'FigS8.png')

def si9(out):
    t=table(DATA/'sensitivity/figS5_calibration_20261201/interval_widths_WIS_all_outbreaks.csv');rs=sorted(t.r_true.unique());fig,axs=plt.subplots(len(rs),4,figsize=(11,16),layout='constrained')
    rng=np.random.default_rng(20261205)
    for i,r in enumerate(rs):
        for j,axis in enumerate(AXES):
            ax=axs[i,j];groups=[]
            for s in STRENGTHS:
                g=t[(t.axis==('baseline' if s==0 else axis))&np.isclose(t.sigma,s)&np.isclose(t.r_true,r)];groups.append(np.log(g.upper95.to_numpy()/g.lower95.to_numpy()))
            violin=ax.violinplot(groups,positions=np.arange(4),showmedians=True)
            for k,(body,ys) in enumerate(zip(violin['bodies'],groups)):
                body.set_facecolor(SC[k]);ax.scatter(k+rng.uniform(-.12,.12,len(ys)),ys,s=1,color=SC[k],alpha=.2)
            ax.set(title=f'{axis}, r={r:g}',xticks=np.arange(4),xticklabels=['0','.1','.25','.5'],ylabel='log(upper/lower)')
    save(fig,out/'FigS9.png')

def si10(out):
    t=table(A/'renewal_benchmark_wis_20261204/results/compare_boxplot_wis.csv');rs=sorted(r for r in t.true_r.unique() if not np.isclose(r,.286));fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for k,c in [('gnn','#16a085'),('national','#c0392b'),('outbreak-cities','#e67e22')]:
        ys=[t[np.isclose(t.true_r,r)][k+'_med'].to_numpy() for r in rs];axs[0].plot(rs,[np.median(y) for y in ys],'-s',color=c,label=k)
        axs[0].boxplot(ys,positions=rs,widths=np.array(rs)*.1,manage_ticks=False,boxprops={'color':c},medianprops={'color':c})
        cov=[np.mean((g[k+'_lo']<=r)&(r<=g[k+'_hi'])) for r in rs for g in [t[np.isclose(t.true_r,r)]]];axs[1].plot(rs,cov,'-o',color=c,label=k)
    axs[0].plot([.01,6],[.01,6],'--',color='.5');axs[0].set(xscale='log',yscale='log',xlabel='True r',ylabel='Estimated r',xlim=(.012,6),ylim=(.012,6));axs[0].legend()
    axs[1].axhline(.95,ls='--',color='.5');axs[1].set(xscale='log',xlabel='True r',ylabel='95% interval coverage',ylim=(0,1.05));save(fig,out/'FigS10.png')

def si11(out):
    from scipy.stats import nbinom
    fig,ax=plt.subplots(figsize=(6,4));x=np.arange(201)
    for r,c in zip([20,1,.1,.025],COLORS):ax.plot(x,nbinom.pmf(x,r,r/(r+2.5)),color=c,label=f'r={r:g}')
    ax.set(xlabel='Secondary infections',ylabel='Probability mass',yscale='log',ylim=(1e-7,1));ax.legend();save(fig,out/'FigS11.png')

def si12(out):
    sys.path.insert(0,str(ROOT/'codes/generation_interval'))
    from gi_model import sample_generation_intervals,summarise
    from gi_plot import draw_implied_gi
    sample=sample_generation_intervals(2_000_000,seed=20260909);stats=summarise(sample)
    fig,ax=plt.subplots(figsize=(6,4));draw_implied_gi(ax,sample,stats);save(fig,out/'FigS12.png')

def render(name,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    if name in ['1','S4']:shutil.copyfile(DATA/f'artwork/Fig{name}_0.png',out/f'Fig{name}.png')
    elif name in ['3','S1']:spatial(name,out)
    else:globals().get('main'+name,globals().get('si'+name.removeprefix('S')))(out)
    return out/f'Fig{name}.png'
