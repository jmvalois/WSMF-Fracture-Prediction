from pathlib import Path
from functools import wraps
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, confusion_matrix
from sklearn.calibration import calibration_curve
PLOT_DPI=160
OUTPUT_DIR=Path('.')
plt.style.use('seaborn-v0_8-whitegrid')
def plot_display_model(name):return {'unweighted':'Unweighted Shared-weight MLP','weighted':'Weighted Shared-weight MLP','weighted_adjusted':'Weighted Shared-weight MLP (adjusted)'}.get(name,name)
def reference_bubble_fonts(func):
    @wraps(func)
    def wrapped(*args, **kwargs):
        with plt.rc_context({
            'font.size': 14,
            'axes.titlesize': 18,
            'axes.labelsize': 16,
            'xtick.labelsize': 14,
            'ytick.labelsize': 14,
            'legend.fontsize': 18,
            'figure.titlesize': 20,
        }):
            return func(*args, **kwargs)
    return wrapped


# ------------------------------------------------------------
# Bubble sizes based on within-stripe cumulative occupancy
# ------------------------------------------------------------
def bubble_sizes(actual, predicted, x_bins=50, y_bins=50,
                 s_min=10, s_max=140):
    actual = np.asarray(actual).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)

    # Bin actual and predicted into a two-dimensional grid.
    x_edges = np.linspace(min(0.0, actual.min()), max(1.0, actual.max()), x_bins + 1)
    y_edges = np.linspace(min(0.0, predicted.min()), max(1.0, predicted.max()), y_bins + 1)

    x_bin = np.clip(np.searchsorted(x_edges, actual, side='right') - 1, 0, x_bins - 1)
    y_bin = np.clip(np.searchsorted(y_edges, predicted, side='right') - 1, 0, y_bins - 1)

    counts = np.zeros((x_bins, y_bins), dtype=np.int64)
    np.add.at(counts, (x_bin, y_bin), 1)

    size_grid = np.full((x_bins, y_bins), float(s_min))
    s_medium = (s_min + s_max) / 2.0

    for stripe in range(x_bins):
        occupied = np.flatnonzero(counts[stripe] > 0)

        if occupied.size == 0:
            continue

        fractions = counts[stripe, occupied] / counts[stripe, occupied].sum()
        ordering = np.argsort(fractions)
        sorted_bins = occupied[ordering]
        cumulative = np.cumsum(fractions[ordering])

        for bin_id, mass in zip(sorted_bins, cumulative):
            if mass < 0.30:
                size_grid[stripe, bin_id] = s_min
            elif mass < 0.60:
                size_grid[stripe, bin_id] = s_medium
            else:
                size_grid[stripe, bin_id] = s_max

    return size_grid[x_bin, y_bin]


def original_stripe_bubble_sizes(y_true, y_pred, bin_width=0.02, s_min=10, s_max=140):
    """Original baseline: exact observed-Y stripes, binned predictions."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    bin_edges = np.arange(0.0, 1.0 + bin_width, bin_width)
    bin_index = np.digitize(y_pred, bin_edges, right=False) - 1
    bin_index = np.clip(bin_index, 0, len(bin_edges) - 2)

    s_medium = 0.5 * (s_min + s_max)
    sizes = np.full(len(y_pred), float(s_min))

    for y0 in np.unique(y_true):
        idx = np.where(y_true == y0)[0]
        counts = np.bincount(bin_index[idx], minlength=len(bin_edges) - 1)
        occupied = np.flatnonzero(counts)
        fractions = counts[occupied] / float(len(idx))
        order = np.argsort(fractions)
        sorted_bins = occupied[order]
        cumulative = np.cumsum(fractions[order])
        stripe_sizes = np.full(len(counts), float(s_min))

        for bin_id, cumulative_fraction in zip(sorted_bins, cumulative):
            stripe_sizes[bin_id] = (
                s_min if cumulative_fraction < 0.30
                else s_medium if cumulative_fraction < 0.60
                else s_max
            )

        sizes[idx] = stripe_sizes[bin_index[idx]]

    return sizes



def add_reference_bubble_legend(fig, axes, color='tab:blue', bin_width=0.02):
    """Match the original Model_training_4 shared legend box and typography."""
    marker_sizes = (10, 75, 140)
    handles = [axes[1].scatter([], [], s=size, alpha=0.55,
                               facecolors=color, edgecolors='k',
                               linewidths=0.4, marker='o')
               for size in marker_sizes]
    labels = [
        '0–30% of stripe (low-density bins)',
        '30–60% of stripe (mid-density bins)',
        '60–100% of stripe (high-density bins)',
    ]
    fig.legend(handles, labels,
               title=f'Cumulative occupancy within-actual stripe   |   pred-bin width = {bin_width:.2f}',
               loc='lower center', bbox_to_anchor=(0.5, -0.01),
               ncol=3, fontsize=18,
               title_fontsize=18, frameon=True)


@reference_bubble_fonts
def plot_bubble_triptych(model_name, arrays, kind='combined'):
    # Same figure geometry, axes, typography, marker styles and shared legend
    # as the uploaded Model_training_4 reference notebook.
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.5), sharex=True, sharey=True)
    pad = 0.04
    for ax, (split_name, actual, predicted) in zip(axes, arrays):
        sizes = original_stripe_bubble_sizes(actual, predicted,
                                            bin_width=0.02, s_min=10, s_max=140)
        ax.scatter(actual, predicted, s=sizes, alpha=0.55,
                   facecolors='tab:blue', edgecolors='k',
                   linewidths=0.4, marker='o')
        ax.plot([-pad, 1 + pad], [-pad, 1 + pad], 'k--', lw=1.5)
        ax.set_xlim(-pad, 1 + pad)
        ax.set_ylim(-pad, 1 + pad)
        ax.set_title(split_name)
        ax.set_xlabel('Actual fracture state [-]' if kind=='connection' else 'Actual fraction fract. conn. [-]')
        ax.set_ylabel('Pred. fracture probability [-]' if kind=='connection' else 'Pred. fraction fract. conn. [-]')
        ax.tick_params(axis='both', which='major', direction='in', length=6)
        ax.grid(True, linestyle='--', alpha=0.5)

    add_reference_bubble_legend(fig, axes, color='tab:blue', bin_width=0.02)
    fig.suptitle(
        f'{plot_display_model(model_name)} — Predicted vs Actual\n'
        '(dot size = cumulative occupancy group within each actual-Y stripe)',
        fontsize=20, y=0.90)
    fig.tight_layout(rect=[0, 0.20, 1, 0.90])
    fig.savefig(OUTPUT_DIR / f'{model_name}_{kind}_bubbles.png',
                dpi=PLOT_DPI, bbox_inches='tight')
    plt.show()
    plt.close(fig)



@reference_bubble_fonts
def plot_residuals(model_name, arrays, kind="floor"):
    # Match the bubble triptych: figure size, subplot geometry and typography.
    # Residual data, marker styling, zero line and grid remain unchanged.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, (split_name, actual, predicted) in zip(axes, arrays):
        ax.scatter(actual, predicted - actual, s=8, alpha=0.25, c='tab:blue')
        ax.axhline(0, linestyle='--', color='k')
        ax.set_xlabel('Actual fracture state [-]' if kind=='connection' else 'Actual fraction fract. conn. [-]')
        ax.set_ylabel('Residuals [-]')
        ax.set_title(split_name)
        ax.tick_params(axis='both', which='major', direction='in', length=6)
        ax.grid(True, linestyle='--', alpha=0.4)

    fig.suptitle(plot_display_model(model_name) + ' — residuals', fontsize=20, y=0.88)
    fig.tight_layout(rect=[0, 0.20, 1, 0.90])
    fig.savefig(OUTPUT_DIR / f'{model_name}_{kind}_residuals.png',
                dpi=PLOT_DPI, bbox_inches='tight')
    plt.show()
    plt.close(fig)
def save(fig,name):
    fig.savefig(OUTPUT_DIR/f'{name}.png',dpi=PLOT_DPI,bbox_inches='tight'); plt.show(); plt.close(fig)
@reference_bubble_fonts
def history_plot(name,h,include_objective=True):
    for metric,label in [('bce','Unweighted BCE'),('connection_mse','Connection MSE'),('floor_mse','Floor MSE')]:
        fig,ax=plt.subplots(figsize=(7,5)); ax.plot(h.epoch+1,h['train_'+metric],color='tab:blue',lw=2.8,label='Training'); ax.plot(h.epoch+1,h['val_'+metric],color='tab:red',lw=2.8,label='Validation'); ax.set(xlabel='Epoch',ylabel=label+' [-]',title=plot_display_model(name)); ax.grid(True,ls='--',alpha=.4); ax.legend(); save(fig,name+'_'+metric+'_learning')
    if not include_objective:
        return
    fig,ax=plt.subplots(figsize=(7,5)); ax.plot(h.epoch+1,h.loss,color='tab:blue',lw=2.8,label='Training objective'); ax.plot(h.epoch+1,h.val_loss,color='tab:red',lw=2.8,label='Validation objective'); ax.set(xlabel='Epoch',ylabel='Loss (including L2 penalty, if used) [-]',title=plot_display_model(name)); ax.legend(); save(fig,name+'_objective_learning')
@reference_bubble_fonts
def spatial(run,row,variants=None):
    global OUTPUT_DIR
    run=Path(run); OUTPUT_DIR=run/'plots'; OUTPUT_DIR.mkdir(exist_ok=True)
    c=run/'cache'; n=int(np.load(c/'counts.npy',mmap_mode='r')[row]); y=np.load(c/'targets.npy',mmap_mode='r')[row,:n]; ids=np.load(c/'bay_ids.npy',mmap_mode='r')[row,:n]; meta=pd.read_parquet(c/'metadata.parquet').iloc[row]
    variants=variants or ['unweighted','weighted','weighted_adjusted']; avail=[v for v in variants if (run/v.replace('_adjusted','')/'done.json').exists()]
    if not avail:return
    fig,axes=plt.subplots(len(avail)+1,1,figsize=(15,3*(len(avail)+1)),sharex=True); x=np.arange(n)
    for ax,v in zip(axes,['Actual']+avail):
        if v=='Actual':p=y
        else:
            p=np.load(run/v.replace('_adjusted','')/'predictions.npy',mmap_mode='r')[row,:n]
            if v.endswith('_adjusted'):
                import json
                w=json.loads((run/'weighted'/'config.json').read_text())['weight']; p=p/(w-(w-1)*p)
        ax.bar(x-.18,p[:,0],.36,color='tab:blue',label='Left'); ax.bar(x+.18,p[:,1],.36,color='tab:orange',label='Right'); ax.set_ylim(0,1.05); ax.set_ylabel('Fracture state' if v=='Actual' else 'Probability'); ax.set_title(plot_display_model(v)); ax.legend(); ax.grid(True,ls='--',alpha=.4)
    axes[-1].set_xticks(x,ids); axes[-1].set_xlabel('Physical bay ID'); fig.suptitle(f'{meta.id_frame} | Story {meta.story_id} | Dataset row {row}'); fig.tight_layout(); save(fig,f'spatial_row_{row}')
@reference_bubble_fonts
def classification(name,arrays):
    for split,y,p in arrays:
        fig,ax=plt.subplots(figsize=(7,5)); precision,recall,_=precision_recall_curve(y,p); ax.plot(recall,precision,color='tab:blue',lw=2.8); ax.axhline(y.mean(),ls='--',color='k'); ax.set(xlabel='Recall',ylabel='Precision',title=f'{plot_display_model(name)} — {split}'); save(fig,f'{name}_{split}_pr')
        fig,ax=plt.subplots(figsize=(7,5)); obs,pred=calibration_curve(y,p,n_bins=20); ax.plot(pred,obs,'o-',color='tab:blue'); ax.plot([0,1],[0,1],'k--'); ax.set(xlabel='Predicted probability',ylabel='Observed fracture frequency',title=f'{plot_display_model(name)} — {split}'); save(fig,f'{name}_{split}_calibration')
        fig,ax=plt.subplots(figsize=(7,5)); cm=confusion_matrix(y,p>=.5,labels=[0,1]); ax.imshow(cm,cmap='Blues');
        for i in range(2):
            for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted state',ylabel='Actual state',title=f'{plot_display_model(name)} — {split}'); save(fig,f'{name}_{split}_confusion')
        # Additional percentage-based confusion matrices.
        # Use the same full subset and classification threshold as above.
        for normalization, denominator in [
            ('total', cm.sum()),
            ('by_actual_class', cm.sum(axis=1, keepdims=True)),
        ]:
            percentages = 100 * np.divide(
                cm, denominator, out=np.zeros_like(cm, dtype=float),
                where=denominator != 0
            )
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.imshow(percentages, cmap='Blues', vmin=0, vmax=100)

            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f'{percentages[i, j]:.2f}%',
                            ha='center', va='center',
                            color='white' if percentages[i, j] > 50 else 'black')

            description = ('% of all connections' if normalization == 'total'
                           else '% within actual class')
            ax.set(xticks=[0, 1], yticks=[0, 1],
                   xlabel='Predicted state', ylabel='Actual state',
                   title=f'{plot_display_model(name)} — {split}\\n{description}')
            save(fig, f'{name}_{split}_confusion_pct_{normalization}')

def comparisons(metrics):
    for metric in ['floor_mse','connection_mse']:
        a=metrics.pivot(index='variant',columns='split',values=metric); x=np.arange(len(a)); labels=[plot_display_model(v) for v in a.index]
        with plt.rc_context({'font.size':10,'axes.titlesize':12,'axes.labelsize':11,'legend.fontsize':10}):
            for mode in ['mse','gap','gap_vs_train']:
                fig=plt.figure(figsize=(8,4)); ax=fig.add_axes([.15,.15,.75,.70]); gap=a.Validation-a.Training
                if mode=='mse':
                    for j,(col,color) in enumerate(zip(['Training','Validation','Test'],['#6baed6','#f4a3a3','#8fd19e'])):ax.bar(x+(j-1)*.25,a[col],.25,color=color,alpha=.6,edgecolor='black',linewidth=.7,label=col+' MSE')
                    ax.legend(frameon=False); ax.set_ylabel('Mean Squared Error [-]'); ax.set_title('Model Comparison: Train / Validation / Test MSE')
                elif mode=='gap':ax.plot(x,np.abs(gap),'-s',lw=1.8,color='tab:blue'); ax.set_ylabel('|Validation − Training MSE|'); ax.set_title('Generalization gap')
                else:ax.scatter(a.Training,np.abs(gap),color='tab:blue'); ax.set(xlabel='Training MSE',ylabel='|Validation − Training MSE|',title='Generalization gap vs training MSE');
                if mode!='gap_vs_train':ax.set_xticks(x,labels,rotation=35,ha='right'); ax.set_xlabel('Model')
                else:
                    for i,label in enumerate(labels):ax.annotate(label,(a.Training.iloc[i],abs(gap.iloc[i])),fontsize=9)
                ax.tick_params(direction='in',length=6); ax.grid(True,axis='y',ls='--',alpha=.35); save(fig,metric+'_'+mode)
def plot_all(run, sample_rows=30000, spatial_rows=None):
    global OUTPUT_DIR
    run=Path(run); OUTPUT_DIR=run/'plots'; OUTPUT_DIR.mkdir(exist_ok=True)
    c=run/'cache'; y=np.load(c/'targets.npy',mmap_mode='r'); counts=np.load(c/'counts.npy'); splits=np.load(c/'split.npy'); rng=np.random.default_rng(42); metrics=[]
    subsets=[np.flatnonzero(splits==k) for k in range(3)]; samples=[rng.choice(r,min(len(r),sample_rows),replace=False) for r in subsets]
    for name in ['unweighted','weighted']:
        folder=run/name
        if not (folder/'done.json').exists():continue
        h = pd.read_csv(folder/'history.csv')
        history_plot(name,h)
        if name == 'weighted':
            columns = [f'{split}_adjusted_{metric}' for split in ('train','val')
                       for metric in ('bce','connection_mse','floor_mse')]
            if all(c in h.columns for c in columns):
                adjusted = h[['epoch'] + columns].copy()
                adjusted.columns = [c.replace('_adjusted_', '_') for c in adjusted.columns]
                history_plot('weighted_adjusted', adjusted, include_objective=False)
            else:
                raise ValueError(f'Adjusted learning metrics missing from {folder / "history.csv"}: {[c for c in columns if c not in h.columns]}')
        metrics.append(pd.read_csv(folder/'metrics.csv')); raw=np.load(folder/'predictions.npy',mmap_mode='r')
        for variant in ([name] if name=='unweighted' else [name,name+'_adjusted']):
            floors=[]; conns=[]; full=[]
            for label,r,rs in zip(['Training','Validation','Test'],subsets,samples):
                def extract(idx):
                    yy=y[idx]; pp=raw[idx]; mask=np.arange(y.shape[1])[None,:]<counts[idx,None];
                    if variant.endswith('_adjusted'):
                        import json
                        w=json.loads((folder/'config.json').read_text())['weight']; pp=pp/(w-(w-1)*pp)
                    return yy[mask].ravel(),pp[mask].ravel(),(yy*mask[:,:,None]).sum((1,2))/(2*counts[idx]),(pp*mask[:,:,None]).sum((1,2))/(2*counts[idx])
                a,b,f,g=extract(rs); floors.append((label,f,g)); conns.append((label,a,b))
                aa=[];bb=[]
                for start in range(0,len(r),50000):
                    v,w,_,_=extract(r[start:start+50000]); aa.append(v);bb.append(w)
                full.append((label,np.concatenate(aa),np.concatenate(bb)))
            for kind,arrays in [('floor',floors),('connection',conns)]:plot_bubble_triptych(variant,arrays,kind); plot_residuals(variant,arrays,kind)
            classification(variant,full)
    if metrics:comparisons(pd.concat(metrics,ignore_index=True))
    if spatial_rows is None:
        test=subsets[2]; fractions=np.array([y[i,:counts[i]].mean() for i in test[:10000]]); spatial_rows=[int(test[np.argmin(abs(fractions-f))]) for f in [0,.25,.5,.75,1]]
    for row in dict.fromkeys(spatial_rows):spatial(run,row)
