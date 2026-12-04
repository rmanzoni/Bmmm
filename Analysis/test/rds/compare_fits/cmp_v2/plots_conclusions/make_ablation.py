'''BDT ablation figure for cmp_v2_conclusions.tex, from results.json.'''
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, '..', 'results.json')))['bdt']
ADD = [('q3', '$q^2, m^2_{miss}, E^*_\\mu$ (q3)'),
       ('xyz_obs', 'all 9 xyz_bs observables'),
       ('xyz_obs+math_obs', '  + math (both solutions)'),
       ('xyz_obs+bs_prob', '  + $P(V_{B_s})$'),
       ('xyz_obs+topo', '  + vertex / topology'),
       ('xyz_obs+common', '  + common'),
       ('xyz_obs+gamma_obs+gamma_topo', '  + photon')]
REM = [('all', 'everything (all)'),
       ('all-math_obs', '  $-$ math'),
       ('all-coll_obs', '  $-$ coll'),
       ('all-bs_prob', '  $-$ $P(V_{B_s})$'),
       ('all-common', '  $-$ common'),
       ('all-topo', '  $-$ vertex / topology'),
       ('all-gamma_obs-gamma_coll_obs-gamma_topo', '  $-$ photon')]
C_ADD, C_REM, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#222222', '#6b6b6b', '#e4e4e4'
rows = [(k, l, C_ADD) for k, l in ADD] + [None] + [(k, l, C_REM) for k, l in REM]
ys = list(range(len(rows)))[::-1]
fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, (key, title) in zip(axes, (('r_taumu', r'$\sigma$ N($\tau$)/N($\mu$)'),
                                    ('r_ds', r'$\sigma R(D_s)$'), ('r_dsst', r'$\sigma R(D_s^*)$'))):
    ref_q3, ref_all = R['free:q3']['fisher'][key], R['free:all']['fisher'][key]
    ax.axvline(ref_q3, color=MUTED, lw=1, ls='--', zorder=1)
    ax.axvline(ref_all, color=MUTED, lw=1, ls=':', zorder=1)
    vals = []
    for y, r in zip(ys, rows):
        if r is None:
            continue
        v = R['free:' + r[0]]['fisher'][key]
        vals.append(v)
        ax.plot([v], [y], 'o', ms=8, color=r[2], mec='white', mew=2, zorder=3)
        ax.text(v, y + 0.32, '%.3f' % v, ha='center', va='bottom', fontsize=7, color=INK)
    lo, hi = min(vals), max(vals)
    ax.set_xlim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
    ax.set_title(title, fontsize=11, color=INK)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
axes[0].set_yticks([y for y, r in zip(ys, rows) if r])
axes[0].set_yticklabels([r[1] for r in rows if r], fontsize=9, color=INK)
axes[0].set_ylim(-0.7, len(rows) - 0.3)
h = [plt.Line2D([], [], marker='o', ls='', color=C_ADD, ms=8, label='added to xyz_bs'),
     plt.Line2D([], [], marker='o', ls='', color=C_REM, ms=8, label='removed from all'),
     plt.Line2D([], [], color=MUTED, ls='--', label='q3 (BDT on the 3D-fit inputs)'),
     plt.Line2D([], [], color=MUTED, ls=':', label='all')]
fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.55, -0.02))
fig.subplots_adjust(left=0.2, right=0.99, top=0.92, bottom=0.14)
fig.savefig(os.path.join(HERE, 'bdt_ablation.png'), dpi=180)
fig.savefig(os.path.join(HERE, 'bdt_ablation.pdf'))
