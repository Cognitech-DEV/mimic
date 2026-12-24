"""Phase-2 pair 2 plots: cell bars, FEAR recall, evolution.

Reads results/phase2-pair2/results.json (repo-relative). Dev = 5-fold
actor CV in train pool 1001-1080 (selection metric); val* = actors
1081-1091, consumed in pair 1, secondary check only.
Writes results/phase2-pair2/experiment_evolution_phase2_pair2.png and
copies to results/experiment-matrix/ (cumulative evolution view).
"""
import json, pathlib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = pathlib.Path(__file__).resolve().parent.parent
R = json.load(open(REPO / 'results/phase2-pair2/results.json'))
C, FU = R['cells'], R['fusion']

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6),
                         gridspec_kw={'width_ratios': [1.5, 1.1, 1.2]})
# three numbers: baseline vs both_new (dev primary, val* consumed)
ax = axes[0]
labels = ['face', 'audio', 'fused']
series = [
    ('baseline dev', [C['G0_base_hgb']['dev'], C['A0_base33_logreg']['dev'],
                      FU['baseline_G0_A0']['fused_dev']]),
    ('both_new dev', [C['G4_alldyn_hgb400']['dev'], C['A7_rich_lgbm']['dev'],
                      FU['both_new']['fused_dev']]),
    ('baseline val*', [C['G0_base_hgb']['val_consumed'],
                       C['A0_base33_logreg']['val_consumed'],
                       FU['baseline_G0_A0']['fused_val_consumed']]),
    ('both_new val*', [C['G4_alldyn_hgb400']['val_consumed'],
                       C['A7_rich_lgbm']['val_consumed'],
                       FU['both_new']['fused_val_consumed']]),
]
w = 0.2
for i, (lab, vals) in enumerate(series):
    ax.bar([j + (i - 1.5) * w for j in range(3)], [v * 100 for v in vals],
           width=w, label=lab)
ax.axhline(80, color='gray', ls=':', label='dev target 80')
ax.set_xticks(range(3)); ax.set_xticklabels(labels)
ax.set_ylabel('%'); ax.set_ylim(0, 100)
ax.set_title('Phase-2 pair2: face/audio/fused (w=0.5)')
ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y')

# FEAR recall by cell group
ax = axes[1]
cells = [('A0', 'A0_base33_logreg'), ('A7 rich', 'A7_rich_lgbm'),
         ('G0', 'G0_base_hgb'), ('G3 phase', 'G3_phase_hgb'),
         ('G4 dyn', 'G4_alldyn_hgb400')]
x = range(len(cells)); w = 0.38
for i, key in enumerate(['per_class_dev', 'per_class_val']):
    vals = [100 * C[c][key]['FEAR'][0] / C[c][key]['FEAR'][1] for _, c in cells]
    ax.bar([j + (i - 0.5) * w for j in x], vals, width=w,
           label='dev' if i == 0 else 'val* consumed')
for i, c in enumerate(['baseline_G0_A0', 'both_new']):
    for j, key in enumerate(['per_class_dev', 'per_class_val']):
        pc = FU[c][key]
        ax.bar([len(cells) + i + (j - 0.5) * w],
               [100 * pc['FEAR'][0] / pc['FEAR'][1]], width=w,
               color='#1f77b4' if j == 0 else '#ff7f0e', hatch='//')
ax.set_xticks(list(x) + [len(cells), len(cells) + 1])
ax.set_xticklabels([c[0] for c in cells] + ['fused\nbase', 'fused\nnew'],
                   fontsize=8)
ax.set_ylabel('FEAR recall %'); ax.set_ylim(0, 100)
ax.set_title('FEAR recall (binding class)')
ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y')

# cumulative evolution: fused dev / val (val* from pair2 on)
ax = axes[2]
steps = ['pair4\nmulti', 'phase2 p1\nGNM', 'p2 baseline\n(F-sel)', 'p2 both_new']
dev = [74.2, 78.3, FU['baseline_G0_A0']['fused_dev'] * 100,
       FU['both_new']['fused_dev'] * 100]
val = [69.1, 76.1, FU['baseline_G0_A0']['fused_val_consumed'] * 100,
       FU['both_new']['fused_val_consumed'] * 100]
ax.plot(range(len(dev)), dev, 'o-', label='dev fused')
ax.plot(range(len(val)), val, 's--', color='#e8590c',
        label='val fused (p2: consumed*)')
ax.axhline(80, color='gray', ls=':', label='dev >=80')
ax.set_xticks(range(len(steps))); ax.set_xticklabels(steps, fontsize=8)
ax.set_ylabel('%'); ax.set_title('Evolution (protocol notes in README)')
ax.legend(fontsize=8); ax.grid(alpha=.3)

fig.suptitle('Phase-2 pair 2 academic: rich audio + FEAR dynamics '
             '(dev actor-CV primary; val* consumed)',
             fontsize=13, weight='bold')
plt.tight_layout()
for out in [REPO / 'results/phase2-pair2/experiment_evolution_phase2_pair2.png',
            REPO / 'results/experiment-matrix/experiment_evolution_phase2_pair2.png',
            REPO / 'results/experiment-matrix/experiment_evolution.png']:
    plt.savefig(out, dpi=160, bbox_inches='tight'); print(out)
