"""Fig 1 Supp: the compartments that are 100% canonical, by size and by super-class.

Same cells as Fig 1E (figures/fig1/canonicality_axon_dend.py): rows with dend_correct, axon_correct, super_class and
primary_type all present, then the four intrinsic super-classes. A compartment's canonical share is axon_correct (the
presynaptic share of the axon's synapses) or dend_correct (the postsynaptic share of the dendrite's synapses); "100%
canonical" means exactly 1. Its size is the synapse count that share is taken over: pre_A + post_A for the axon,
pre_D + post_D for the dendrite (the synapse table's synapses of the cell, so synapses whose partner is not in the
table, or that have no compartment label, are not counted). A cell's size is pre + post over A, D and L.

A, B: compartment size of the 100% canonical compartments and of the other compartments of the same kind, as the
share of compartments per decade of size (bins about equal on a log scale above about 8 synapses, one bin per whole
count below that, edges halfway between whole counts;
each bin's share divided by its width in decades, so a wider bin is not drawn taller), medians as dashed lines.
C: cell size of the cells with a 100% canonical axon, the cells with a 100% canonical dendrite (a cell with both is in
both groups), and the other cells, medians as dashed lines.
D: the super-class mix of all the cells, of the cells whose axon is 100% canonical, and of the cells whose dendrite is.

Writes OUTPUT_DIR/fig1/canonical_100_size_sclass/canonical_100_size_sclass.svg and numbers.csv (every count, share and
median the panels show, and the counts behind the legend: how often small and large compartments are at 100%, and
the compartment sizes of optic and other cells).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import METHODS_DIR, NEURON_TABLE_FTR, OUTPUT_DIR
sys.path.insert(0, str(METHODS_DIR))
from methods_all import *

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['svg.fonttype'] = 'none'
mpl.rcParams['font.family'] = 'Arial'
from methods.figure_text import use_arial_8
use_arial_8()

#%% cells, as in Fig 1E
df = pd.read_feather(NEURON_TABLE_FTR, columns=['neuron', 'super_class', 'primary_type', 'axon_correct',
                                                 'dend_correct', 'pre_A', 'post_A', 'pre_D', 'post_D',
                                                 'pre_L', 'post_L'])
df = df.dropna(subset=['dend_correct', 'axon_correct', 'super_class', 'primary_type'])
SCLASS = ['optic', 'central', 'visual_projection', 'visual_centrifugal']
df = df[df['super_class'].isin(SCLASS)]
assert df['neuron'].is_unique

custom_palette = {
    'visual_projection': '#D5A848',
    'central': '#F9574E',
    'optic': '#F4D826',
    'visual_centrifugal': '#44733B'
}
COMP_COLOR = {'axon': '#92278f', 'dendrite': '#fbb042'}   # Fig 1E's axon and dendrite colours

comps = {'axon': (df['axon_correct'], df['pre_A'] + df['post_A']),
         'dendrite': (df['dend_correct'], df['pre_D'] + df['post_D'])}
cell_size = df[['pre_A', 'post_A', 'pre_D', 'post_D', 'pre_L', 'post_L']].sum(axis=1)
# a share of exactly 1 is an axon with no postsynaptic or a dendrite with no presynaptic synapse
assert ((df['axon_correct'] == 1) == (df['post_A'] == 0)).all() and ((df['dend_correct'] == 1) == (df['pre_D'] == 0)).all()
optic = df['super_class'] == 'optic'
rows = [('cells', 'all', 'count', len(df))]


def quartiles(name, sub, s):
    return [(name, sub, 'median (synapses)', float(s.median())),
            (name, sub, '25th percentile', float(s.quantile(0.25))),
            (name, sub, '75th percentile', float(s.quantile(0.75)))]


def per_decade(s, bins):
    """Share of s (%) in each bin, divided by the bin's width in decades."""
    h, _ = np.histogram(s, bins=bins)
    return h / len(s) * 100 / np.diff(np.log10(bins))


def size_axis(ax, label):
    ax.set_xscale('log')
    ax.set_xticks([1, 100, 10000], ['1', '100', '10,000'])
    ax.set_xticks([10, 1000], minor=True)
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlabel(label)
    ax.spines[['top', 'right']].set_visible(False)


#%% figure
fig, axes = plt.subplots(2, 2, figsize=(5.2, 4.4))
axA, axB, axC, axD = axes.ravel()
max_size = int(cell_size.max())
bins = np.concatenate([[0.5], np.unique(np.round(np.logspace(0, np.log10(max_size), 49))) + 0.5])

# A, B: compartment size
for ax, (comp, (share, size)) in zip((axA, axB), comps.items()):
    full = share == 1
    assert (size > 0).all(), f'a {comp} with no synapses has a canonical share'
    rows += [(comp, 'compartments', 'count', len(size)),
             (comp, '100% canonical', 'count', int(full.sum())),
             (comp, '100% canonical', 'share of compartments (%)', round(full.mean() * 100, 2)),
             (comp, 'the rest', 'count', int((~full).sum()))]
    for grp, mask, colr in (('100% canonical', full, COMP_COLOR[comp]), ('the rest', ~full, '0.35')):
        s = size[mask]
        h = per_decade(s, bins)
        if grp == '100% canonical':
            ax.stairs(h, bins, fill=True, color=colr, alpha=0.35, linewidth=0)
        ax.stairs(h, bins, color=colr, linewidth=0.7,
                  label=f"{'100%' if grp == '100% canonical' else 'rest'} (n = {len(s):,})")
        med = float(s.median())
        ax.axvline(med, ymax=1 / 1.75, color=colr, linestyle='--', linewidth=0.6)   # stops below the legend
        ax.text(med, 1 / 1.75, f'{med:g}', transform=ax.get_xaxis_transform(), ha='center', va='bottom', color=colr)
        rows += quartiles(comp, grp, s)
    # how often a compartment of a given size is at 100%
    for lo, hi in ((1, 3), (4, 10), (11, 19), (20, None)):
        band = (size >= lo) & ((size <= hi) if hi else True)
        tag = f'{lo}-{hi} synapses' if hi else f'{lo} synapses or more'
        rows += [(comp, tag, 'compartments', int(band.sum())),
                 (comp, tag, 'at 100% canonical', int((band & full).sum()))]
    # compartment sizes of optic and other cells
    rows += quartiles(comp, 'optic cells, all compartments', size[optic])
    rows += quartiles(comp, 'other cells, all compartments', size[~optic])
    size_axis(ax, f'{comp.capitalize()} size (synapses)')
    ax.set_ylabel(f'{comp.capitalize()}s (% per decade)')
    ax.legend(frameon=False, loc='upper right', handlelength=1)
ym = max(a.get_ylim()[1] for a in (axA, axB))
for a in (axA, axB):
    a.set_ylim(0, ym * 1.75)   # room for the legend above the curves

# C: cell size
cell_groups = [('cells with a 100% axon', df['axon_correct'] == 1, COMP_COLOR['axon']),
               ('cells with a 100% dendrite', df['dend_correct'] == 1, COMP_COLOR['dendrite']),
               ('other cells', (df['axon_correct'] != 1) & (df['dend_correct'] != 1), '0.35')]
for name, mask, colr in cell_groups:
    s = cell_size[mask]
    short = {'cells with a 100% axon': '100% axon', 'cells with a 100% dendrite': '100% dendrite',
             'other cells': 'other'}[name]
    axC.stairs(per_decade(s, bins), bins, color=colr, linewidth=0.7, label=f'{short} (n = {len(s):,})')
    axC.axvline(float(s.median()), ymax=1 / 1.6, color=colr, linestyle='--', linewidth=0.6)   # stops below the legend
    rows += [('cell size', name, 'count', int(mask.sum()))] + quartiles('cell size', name, s)
size_axis(axC, 'Cell size (synapses)')
axC.set_ylabel('Cells (% per decade)')
axC.set_ylim(0, axC.get_ylim()[1] * 1.6)   # room for the legend above the curves
axC.legend(frameon=False, loc='upper left', handlelength=1)

# D: super-class mix
groups = [('All cells', pd.Series(True, index=df.index)),
          ('Axon 100%', df['axon_correct'] == 1),
          ('Dendrite 100%', df['dend_correct'] == 1)]
for y, (name, mask) in enumerate(groups):
    counts = df.loc[mask, 'super_class'].value_counts().reindex(SCLASS, fill_value=0)
    pct = counts / counts.sum() * 100
    left = 0.0
    for cls in SCLASS:
        axD.barh(y, pct[cls], left=left, color=custom_palette[cls], height=0.6,
                 label=cls.replace('_', ' ') if y == 0 else None, edgecolor='white', linewidth=0.5)
        left += pct[cls]
        rows += [(name, cls, 'cells', int(counts[cls])), (name, cls, 'share (%)', round(float(pct[cls]), 2))]
    axD.text(pct['optic'] / 2, y, f"{pct['optic']:.0f}%", ha='center', va='center')
    axD.text(102, y, f'n = {int(counts.sum()):,}', va='center', clip_on=False)
axD.set_yticks(range(len(groups)), [g[0] for g in groups])
axD.invert_yaxis()
axD.set_xlim(0, 100)
axD.set_xlabel('Cells (%)')
axD.spines[['top', 'right']].set_visible(False)
axD.legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.02), handlelength=1)

for a, letter in zip(axes.ravel(), 'ABCD'):
    a.text(-0.32, 1.1, letter, transform=a.transAxes, fontweight='bold')
fig.tight_layout()

#%% save
_out_dir = OUTPUT_DIR / "fig1" / "canonical_100_size_sclass"
_out_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(_out_dir / "canonical_100_size_sclass.svg", bbox_inches='tight')
pd.DataFrame([(g, s, q, f'{v:.12g}' if isinstance(v, float) else str(v)) for g, s, q, v in rows],
             columns=['group', 'subgroup', 'quantity', 'value']).to_csv(_out_dir / "numbers.csv", index=False)
