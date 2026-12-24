"""Phase-2 pair 1 plots: three-number bars, per-class recall, evolution.

Reads results/phase2-pair1/results.json (repo-relative). Writes
results/phase2-pair1/experiment_evolution_phase2_pair1.png and
refreshes results/experiment-matrix/experiment_evolution.png as the
cumulative dev/val series (per-pair plots keep the old views).
"""
import json, pathlib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = pathlib.Path(__file__).resolve().parent.parent
R = json.load(open(REPO / 'results/phase2-pair1/results.json'))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6),
                         gridspec_kw={'width_ratios': [1.5, 1.1, 1.2]})
# three numbers per path (main HGB config)
ax = axes[0]
labels = ['face', 'audio', 'fused']
series = [
    ('GNM dev', [R['gnm_hgb']['face_dev'], R['_audio']['dev'],
                 R['gnm_hgb']['fused_dev']]),
    ('GNM val', [R['gnm_hgb']['face_val'], R['_audio']['val'],
                 R['gnm_hgb']['fused_val']]),
    ('blendshape dev', [R['blendshape_hgb']['face_dev'], R['_audio']['dev'],
                        R['blendshape_hgb']['fused_dev']]),
    ('blendshape val', [R['blendshape_hgb']['face_val'], R['_audio']['val'],
                        R['blendshape_hgb']['fused_val']]),
]
w = 0.2
for i, (lab, vals) in enumerate(series):
    ax.bar([j + (i - 1.5) * w for j in range(3)], [v * 100 for v in vals],
           width=w, label=lab)
ax.axhline(75, color='#e8590c', ls='--', label='clean val target 75')
ax.axhline(80, color='gray', ls=':', label='dev target 80')
ax.set_xticks(range(3)); ax.set_xticklabels(labels)
ax.set_ylabel('%'); ax.set_ylim(0, 100)
ax.set_title('Phase-2 pair1: face/audio/fused (HGB+calibration)')
ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y')

# per-class val fused recall
ax = axes[1]
classes = list(R['gnm_hgb']['per_class_val_fused'])
x = range(len(classes)); w = 0.38
for i, (key, lab) in enumerate([('gnm_hgb', 'GNM fused'),
                                ('blendshape_hgb', 'blendshape fused')]):
    pc = R[key]['per_class_val_fused']
    ax.bar([j + (i - 0.5) * w for j in x],
           [100 * pc[c][0] / pc[c][1] for c in classes], width=w, label=lab)
pc = R['_audio']['per_class_val']
ax.plot(list(x), [100 * pc[c][0] / pc[c][1] for c in classes],
        'o--', color='#e8590c', label='audio')
ax.set_xticks(list(x)); ax.set_xticklabels(classes, rotation=30, fontsize=8)
ax.set_ylabel('recall %'); ax.set_ylim(0, 100)
ax.set_title('Per-class recall, validation (FEAR binding)')
ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y')

# cumulative evolution: fused dev / val
ax = axes[2]
steps = ['pair3\nrobust', 'pair4\nmulti-corpus', 'shipped\n(face only)',
         'phase2 p1\nGNM', 'phase2 p1\nblendshape']
dev = [80.6, 74.2, None, R['gnm_hgb']['fused_dev'] * 100,
       R['blendshape_hgb']['fused_dev'] * 100]
val = [39.0, 69.1, 60.0, R['gnm_hgb']['fused_val'] * 100,
       R['blendshape_hgb']['fused_val'] * 100]
ax.plot([i for i, v in enumerate(dev) if v], [v for v in dev if v],
        'o-', label='dev fused')
ax.plot(range(len(val)), val, 's--', color='#e8590c', label='val fused')
ax.axhline(75, color='#e8590c', ls=':', label='clean val >=75')
ax.axhline(80, color='gray', ls=':', label='dev >=80')
ax.set_xticks(range(len(steps))); ax.set_xticklabels(steps, fontsize=8)
ax.set_ylabel('%'); ax.set_title('Evolution (dev def. changes noted in README)')
ax.legend(fontsize=8); ax.grid(alpha=.3)

fig.suptitle('Phase-2 pair 1 academic: full CREMA-D training '
             '(train 1001-1080, val 1081-1091 frozen)',
             fontsize=13, weight='bold')
plt.tight_layout()
out = REPO / 'results/phase2-pair1/experiment_evolution_phase2_pair1.png'
plt.savefig(out, dpi=160, bbox_inches='tight'); print(out)
out2 = REPO / 'results/experiment-matrix/experiment_evolution_phase2_pair1.png'
plt.savefig(out2, dpi=160, bbox_inches='tight'); print(out2)
out3 = REPO / 'results/experiment-matrix/experiment_evolution.png'
plt.savefig(out3, dpi=160, bbox_inches='tight'); print(out3)
