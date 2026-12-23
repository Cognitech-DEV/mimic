"""Pair 3 evolution plot: dev vs validation, accuracy/speed/cost."""
import json, pathlib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = pathlib.Path('/home/hatch/workspace/mimic-harness')
dev = json.load(open(ROOT/'domain_robust_dev_results.json'))
v2 = json.load(open(ROOT/'cremad_v2_results.json'))
e45 = json.load(open(ROOT/'e4_e5_results.json'))
fig, axes = plt.subplots(1,3,figsize=(15,4.6),gridspec_kw={'width_ratios':[1.6,1.2,1]})
# dev vs validation
labels = ['face','audio','fused']
base_dev = [dev['F0_baseline']['face']*100, dev['A0']['audio']*100, dev['F0_baseline+A0']['fused_w0.5']*100]
rob_dev = [dev['F3_actor_scale']['face']*100, dev['A2']['audio']*100, dev['F3_actor_scale+A2']['fused_w0.5']*100]
base_v2 = [v2['baseline_F0_A0'][k]['acc']*100 for k in ['face','audio','fused_w0.5']]
rob_key = [k for k in v2 if k.startswith('robust')][0]
rob_v2 = [v2[rob_key][k]['acc']*100 for k in ['face','audio','fused_w0.5']]
x = range(3); w=0.2
ax=axes[0]
for i,(vals,lab) in enumerate([(base_dev,'baseline dev'),(rob_dev,'robust dev'),
                               (base_v2,'baseline v2'),(rob_v2,'robust v2')]):
    ax.bar([j+(i-1.5)*w for j in x], vals, width=w, label=lab)
ax.axhline(80,color='#e8590c',ls='--',label='dev target 80')
ax.set_xticks(list(x)); ax.set_xticklabels(labels); ax.set_ylabel('%')
ax.set_title('Dev LOAO vs validation v2 (fresh actors)'); ax.legend(fontsize=8); ax.grid(alpha=.3,axis='y')
# evolution fused dev + validation gap
ax=axes[1]
steps=['rules','blendshape\nfusion','GNM 3f\nfusion','GNM full\nfusion','robust\nF3+A2']
dev_acc=[33.5,70.0,75.4,77.5,rob_dev[2]]
ax.plot(steps,dev_acc,'o-',label='dev fused')
ax.plot([3,4],[40.6,rob_v2[2]],'s--',color='#e8590c',label='validation fused')
ax.axhline(80,color='gray',ls=':')
ax.set_ylabel('%'); ax.set_title('Accuracy evolution + gap'); ax.legend(fontsize=8); ax.grid(alpha=.3)
# E4/E5 latency
ax=axes[2]
cfgs=[f"{r['precision']}\n{'XNN' if r['xnnpack'] else 'noXNN'} t{r['threads']}" for r in e45]
ax.bar(cfgs,[r['latency_ms_median'] for r in e45],color='#748ffc')
ax.set_ylabel('ms/frame median (host)'); ax.set_title('E4 XNNPACK / E5 fp16 GLR latency')
ax.tick_params(axis='x',labelsize=7,rotation=30); ax.grid(alpha=.3,axis='y')
fig.suptitle('Pair 3: domain-robust (academic) + E4/E5 (engineering)',fontsize=13,weight='bold')
plt.tight_layout()
out = ROOT/'experiment_evolution_pair3.png'
plt.savefig(out,dpi=160,bbox_inches='tight'); print(out)
