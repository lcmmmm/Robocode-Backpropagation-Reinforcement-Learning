"""Rebuild all Part 3 graphs/statistics solely from saved measurements."""
from pathlib import Path
import argparse,csv,json,math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results'));args=p.parse_args()
    results=ROOT/args.results;figdir=ROOT/'figures';figdir.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(figdir/f'{name}.pdf',bbox_inches='tight');fig.savefig(figdir/f'{name}.png',bbox_inches='tight');plt.close(fig)
    # Three precise architecture options (schematics, not generated imagery).
    fig,axes=plt.subplots(3,1,figsize=(7,3.8))
    def box(ax,x,y,w,h,text):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02',facecolor='#eef3f7',edgecolor='#245b8a'));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10)
    def arrow(ax,x,y,u,v):ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='->',mutation_scale=12,color='#555555'))
    for ax in axes:ax.set_xlim(0,10);ax.set_ylim(0,2);ax.axis('off')
    for i,title in enumerate(['Option 1: one state-action scalar regressor (selected)','Option 2: one shared network with six outputs','Option 3: six independent action-specific networks']):axes[i].set_title(title,loc='left',fontsize=11)
    box(axes[0],.2,.55,2.4,.8,'State (6) + action (6)\n12 inputs');box(axes[0],3.6,.55,2.4,.8,'H tanh units');box(axes[0],7,.55,2.6,.8,'Linear output\nQ(s, a)');arrow(axes[0],2.7,.95,3.5,.95);arrow(axes[0],6.1,.95,6.9,.95)
    box(axes[1],.2,.55,2.4,.8,'State only\n6 inputs');box(axes[1],3.6,.55,2.4,.8,'H shared units');box(axes[1],7,.55,2.6,.8,'6 linear outputs\nQ(s, a0) ... Q(s, a5)');arrow(axes[1],2.7,.95,3.5,.95);arrow(axes[1],6.1,.95,6.9,.95)
    box(axes[2],.2,.55,2.4,.8,'State only\n6 inputs');box(axes[2],3.6,.25,2.4,1.4,'6 separate MLPs\n(each 6-H-1)');box(axes[2],7,.55,2.6,.8,'6 scalar predictions\nChoose largest');arrow(axes[2],2.7,.95,3.5,.95);arrow(axes[2],6.1,.95,6.9,.95)
    save(fig,'architectures')
    grid=pd.read_csv(ROOT/'offline/grid.csv');curves=pd.read_csv(ROOT/'offline/curves.csv');selected=pd.read_csv(ROOT/'offline/selected.csv').iloc[0]
    grouped=grid.groupby(['hidden','lr','momentum']).agg(val_rmse=('val_rmse','mean'),failures=('best_epoch',lambda x:int((x<0).sum()))).reset_index()
    fig,axes=plt.subplots(1,2,figsize=(7,2.6))
    for ax,mom in zip(axes,[0,.9]):
        heatmap = grouped.loc[grouped['momentum'] == mom].pivot(
            index='hidden', columns='lr', values='val_rmse')
        vals = heatmap.loc[[16, 32, 64], [.001, .01, .05]].to_numpy()

        finite=vals[np.isfinite(vals)];im=ax.imshow(np.ma.masked_invalid(np.where(np.isfinite(vals),vals,np.nan)),vmin=1.5,vmax=3,cmap='viridis_r',aspect='auto')
        for i,h in enumerate([16,32,64]):
            for j,lr in enumerate([.001,.01,.05]):ax.text(j,i,f'{vals[i,j]:.3f}' if np.isfinite(vals[i,j]) else 'Diverged',ha='center',va='center',fontsize=9,color='white' if np.isfinite(vals[i,j]) and vals[i,j]>2 else 'black')
        ax.set_xticks(range(3),['0.001','0.01','0.05']);ax.set_yticks(range(3),[16,32,64]);ax.set_xlabel('Learning rate');ax.set_ylabel('Hidden units');ax.set_title(f'Momentum = {mom:g}')
    save(fig,'hyperparameters')
    best=curves[(curves.hidden==selected.hidden)&np.isclose(curves.lr,selected.lr)&np.isclose(curves.momentum,selected.momentum)]
    fig,ax=plt.subplots(figsize=(6.5,3.2))
    for col,label,color in [('train_rmse','Training RMS','#245b8a'),('val_rmse','Validation RMS','#bd6637')]:
        values=np.array([best[best.seed==s].sort_values('epoch')[col].to_numpy() for s in [0,1,2]])
        x=np.arange(values.shape[1]);ax.plot(x,values.mean(0),label=label,color=color);ax.fill_between(x,values.mean(0)-values.std(0,ddof=1),values.mean(0)+values.std(0,ddof=1),alpha=.13,color=color)
    ax.set_xlabel('Supervised epoch');ax.set_ylabel('RMS error (original Q units)');ax.grid(alpha=.2);ax.legend();save(fig,'offline_learning')
    representative=best[best.seed==selected.seed];epoch=int(grid[(grid.hidden==selected.hidden)&np.isclose(grid.lr,selected.lr)&np.isclose(grid.momentum,selected.momentum)&(grid.seed==selected.seed)].best_epoch.iloc[0])
    meta=json.loads((results/'experiment.json').read_text());seeds=meta['seeds'];data={};summary={}
    for name,gamma,replay,warm in meta['conditions']:
        phases={}
        for phase in ['train','eval']:
            fs=[pd.read_csv(results/f'{name}_seed{s}_{phase}.csv') for s in seeds]
            expected=meta['rounds'] if phase=='train' else meta['evaluation']
            assert all(len(f)==expected and f['round'].tolist()==list(range(1,expected+1)) and f.outcome.isin([0,1]).all() for f in fs)
            for f in fs:f['damage_advantage']=(f.dealt-f.received)/(f.dealt+f.received).replace(0,np.nan);f['damage_advantage']=f['damage_advantage'].fillna(0)
            if phase=='eval':assert all((f.updates==0).all() for f in fs)
            phases[phase]=fs;data[name,phase]=fs
        tr,ev=phases['train'],phases['eval'];wr=np.array([f.outcome.mean()*100 for f in ev]);adv=np.array([f.damage_advantage.mean() for f in ev])
        summary[name]=dict(gamma=gamma,replay=replay,warm=warm,train_win=float(np.mean([f.outcome.mean()*100 for f in tr])),first100=float(np.mean([f.outcome.iloc[:100].mean()*100 for f in tr])),last100=float(np.mean([f.outcome.iloc[-100:].mean()*100 for f in tr])),eval_win=float(wr.mean()),eval_sd=float(wr.std(ddof=1)),eval_by_seed=wr.tolist(),damage_advantage=float(adv.mean()),damage_sd=float(adv.std(ddof=1)),mean_updates=float(np.mean([f.updates.mean() for f in tr])),mean_backprop_ms=float(np.mean([f.backprop_ms.mean() for f in tr])))
    initial=[pd.read_csv(results/f'initial_seed{s}_initial.csv').outcome.mean()*100 for s in seeds]
    (ROOT/'summary.json').write_text(json.dumps(dict(offline=selected.to_dict(),selected_epoch=epoch,initial_eval=initial,online=summary,experiment=meta,validation=json.loads((results/'VALIDATION.json').read_text()) if (results/'VALIDATION.json').exists() else None),indent=2))
    pd.DataFrame(summary).T.to_csv(ROOT/'summary.csv');grouped.to_csv(ROOT/'offline/grid_aggregated.csv',index=False)
    def curve(ax,name,col,label,color,scale=1):
        a=np.array([f[col].rolling(50,min_periods=50).mean().to_numpy()*scale for f in data[name,'train']]);x=np.arange(1,a.shape[1]+1)
        ax.plot(x,a.mean(0),label=label,color=color,lw=1.4);ax.fill_between(x,a.mean(0)-a.std(0,ddof=1),a.mean(0)+a.std(0,ddof=1),alpha=.12,color=color);ax.set_xlabel('Training round');ax.grid(alpha=.2)
    fig,axes=plt.subplots(1,2,figsize=(7,2.5))
    for n,l,c in [('warm_g095_n1','LUT pretrained','#245b8a'),('cold_g095_n1','Random weights','#bd6637')]:
        curve(axes[0],n,'outcome',l,c,100);curve(axes[1],n,'damage_advantage',l,c)
    axes[0].set_ylabel('Training win rate (%)');axes[0].set_ylim(0,100);axes[1].set_ylabel('Damage advantage');axes[1].set_ylim(-1,1);axes[0].legend(fontsize=8);save(fig,'online_metrics')
    gamma_names=['warm_g0_n1','warm_g05_n1','warm_g09_n1','warm_g095_n1','warm_g099_n1'];gs=[0,.5,.9,.95,.99]
    fig,axes=plt.subplots(1,2,figsize=(7,2.5))
    for n,g,c in zip(gamma_names,gs,['#777777','#408d54','#cd8c21','#245b8a','#b34b55']):curve(axes[0],n,'outcome',f'gamma={g:g}',c,100)
    axes[0].set_ylabel('Training win rate (%)');axes[0].set_ylim(0,100);axes[0].legend(fontsize=7,ncol=2)
    axes[1].errorbar(gs,[summary[n]['eval_win'] for n in gamma_names],yerr=[summary[n]['eval_sd'] for n in gamma_names],marker='o',capsize=3);axes[1].set_xlabel('Discount factor gamma');axes[1].set_ylabel('Evaluation wins (%)');axes[1].set_ylim(0,100);axes[1].grid(alpha=.2);save(fig,'discount')
    replay_names=['warm_g095_n1','warm_g095_n4','warm_g095_n16','warm_g095_n32'];ns=[1,4,16,32]
    fig,axes=plt.subplots(1,2,figsize=(7,2.5))
    for n,k,c in zip(replay_names,ns,['#245b8a','#408d54','#cd8c21','#b34b55']):curve(axes[0],n,'outcome',f'n={k}',c,100)
    axes[0].set_ylabel('Training win rate (%)');axes[0].set_ylim(0,100);axes[0].legend(fontsize=8)
    axes[1].errorbar(ns,[summary[n]['eval_win'] for n in replay_names],yerr=[summary[n]['eval_sd'] for n in replay_names],marker='o',capsize=3);axes[1].set_xlabel('Replay capacity / updates n');axes[1].set_xticks(ns);axes[1].set_ylabel('Evaluation wins (%)');axes[1].set_ylim(0,100);axes[1].grid(alpha=.2);save(fig,'replay')
    print(pd.DataFrame(summary).T[['train_win','last100','eval_win','eval_sd','damage_advantage']].to_string())
    print('Selected offline RMS:',selected.test_rmse,'initial frozen reference:',initial)
if __name__=='__main__':main()
