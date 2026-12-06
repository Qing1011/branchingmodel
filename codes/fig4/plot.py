"""Shared-colorbar calibration figures for the new independent Fig. 4 test set."""
import sys as _package_sys
from pathlib import Path as _PackagePath
_package_root = next(p for p in _PackagePath(__file__).resolve().parents if (p / "environment.yml").is_file() and (p / "codes").is_dir())
if str(_package_root / "codes") not in _package_sys.path:
    _package_sys.path.insert(0, str(_package_root / "codes"))
from package_paths import ROOT as PACKAGE_ROOT, external_path, mobility_csv, relocated_json_loads, relocated_dict_reader

from pathlib import Path
import csv
import io
import json
import hashlib
import os
import tempfile
import numpy as np

OUT = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200')
os.environ.setdefault('MPLCONFIGDIR', str((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/.matplotlib')))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

R_VALUES = (.025, .033, .05, .067, .1, .133, .2, .286, .37, .5,
            .667, 1., 1.333, 2., 2.5, 3.333, 5., 7.4, 10., 13.333, 20.)
NAMES = dict(temperature120='Temperature calibration', wis120='WIS calibration',
             original_temperature60='Original frozen temperature calibration')


def colors():
    result = []
    for cmap in ('Blues', 'YlOrBr', 'Purples'):
        result.extend([plt.get_cmap(cmap)(.43 + .52 * i / 6) for i in range(7)])
    return result


def plot(rows, methods, stem, r_values=R_VALUES):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.linewidth': .7, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    nrows = len(methods)
    wis_only = methods == ['wis120']
    height = 5.9 if wis_only else (7.0 if nrows == 1 else 10.6)
    fig, axes = plt.subplots(nrows, 3, figsize=(13.2, height),
                             sharex=True, sharey=True, squeeze=False)
    # Preserve the original color assigned to each r when displaying a subset.
    palette_by_r = dict(zip(R_VALUES, colors()))
    palette = [palette_by_r[r] for r in r_values]
    for row_index, method in enumerate(methods):
        for column, r0 in enumerate((1.5, 2.5, 5.5)):
            ax = axes[row_index, column]
            ax.plot([0, 1], [0, 1], color='#666666', linestyle=(0, (5, 4)), lw=1.4, zorder=4)
            for r, color in zip(r_values, palette):
                group = [x for x in rows if x['method'] == method and x['R0'] == r0 and x['true_r'] == r]
                assert len(group) == 11 and all(x['n'] == 200 for x in group)
                ax.plot([x['nominal_coverage'] for x in group], [x['empirical_coverage'] for x in group],
                        color=color, lw=.8, marker='o', markersize=4, markeredgewidth=0)
            ax.set_title(rf'({chr(97 + row_index * 3 + column)})  True $R_0={r0}$',
                         loc='left', fontsize=12, pad=10)
            ax.set(xlim=(0, 1.015), ylim=(0, 1.025), xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
            ax.set_aspect('equal', adjustable='box')
            ax.tick_params(labelsize=9, length=3, width=.7, labelleft=True, labelbottom=True)
            ax.grid(color='#e7e9ed', lw=.6, zorder=0)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xlabel('Nominal interval coverage', fontsize=11, labelpad=8)
        axes[row_index, 0].set_ylabel('Empirical interval coverage', fontsize=11, labelpad=8)
    if wis_only:
        top, bottom, bar_y = .945, .35, .155
    elif nrows == 1:
        fig.suptitle(f'Fig. 4: {NAMES[methods[0]]}', fontsize=16, y=.965)
        fig.text(.5, .918, 'Fixed encoder; 120 calibration outbreaks and 200 new test outbreaks per $(r, R_0)$ pair',
                 ha='center', fontsize=10.5)
        top, bottom, bar_y = .85, .35, .175
    else:
        fig.suptitle('Fig. 4: calibration on 200 new test outbreaks per condition', fontsize=16, y=.978)
        fig.text(.5, .945, 'Fixed encoder and prediction means; each calibrator fitted using 120 existing outbreaks per condition',
                 ha='center', fontsize=10.5)
        top, bottom, bar_y = .875, .25, .115
        fig.text(.5, .909, NAMES[methods[0]], ha='center', fontsize=13)
        fig.text(.5, .55, NAMES[methods[1]], ha='center', fontsize=13)
    cax = fig.add_axes([.13, bar_y, .76, .032 if nrows == 1 else .022])
    cmap = ListedColormap(palette)
    bounds = list(range(len(r_values) + 1))
    colorbar = fig.colorbar(ScalarMappable(norm=BoundaryNorm(bounds, len(r_values)), cmap=cmap), cax=cax,
                           orientation='horizontal', boundaries=bounds, ticks=np.arange(len(r_values))+.5,
                           spacing='uniform', drawedges=True)
    colorbar.set_ticklabels([f'{r:g}' for r in r_values])
    colorbar.ax.tick_params(labelsize=8.5, length=0, pad=5)
    plt.setp(colorbar.ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    colorbar.dividers.set_color('white'); colorbar.dividers.set_linewidth(.7)
    colorbar.outline.set_linewidth(.6)
    cax.set_title('True $r$ — shared color scale for all panels', fontsize=11, pad=10)
    if not wis_only:
        fig.text(.5, .083 if nrows == 1 else .055,
                 'Discrete r values; darker shades indicate larger r within each color family.',
                 ha='center', fontsize=9, color='#444444')
    fig.legend(handles=[Line2D([], [], color='#666666', lw=1.4, linestyle=(0, (5, 4)), label='Ideal calibration')],
               loc='lower center', bbox_to_anchor=(.5, .01 if wis_only else (.025 if nrows == 1 else .017)), frameon=False, fontsize=10, handlelength=3)
    fig.subplots_adjust(left=.065, right=.985, bottom=bottom, top=top, wspace=.19, hspace=.45)
    files = []
    for extension in ('png', 'pdf'):
        target = (PACKAGE_ROOT / 'data/analyses/fig4_calibration_200') / f'results/{stem}.{extension}'
        buffer = io.BytesIO(); fig.savefig(buffer, format=extension, dpi=240, facecolor='white')
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            temporary = Path(handle.name); handle.write(buffer.getvalue())
        os.replace(temporary, target)
        files.append(target)
    plt.close(fig)
    return files


def main():
    rows = list(relocated_dict_reader(((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/test_coverage.csv')).open()))
    for row in rows:
        for key in row:
            if key != 'method': row[key] = float(row[key])
    files = []
    for method in ('temperature120', 'wis120'):
        files.extend(plot(rows, [method], f'fig4_calibration_{method}_test200'))
    files.extend(plot(rows, ['temperature120', 'wis120'], 'fig4_calibration_comparison_test200'))
    ((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/figure_provenance.json')).write_text(json.dumps(dict(
        source_table_sha256=hashlib.sha256(((PACKAGE_ROOT / 'data/analyses/fig4_calibration_200/results/test_coverage.csv')).read_bytes()).hexdigest(),
        style='21 solid r curves in 3 families; shared segmented colorbar; dashed ideal diagonal',
        curve_line_width_pt=.8, marker_size_pt=4,
        wis_only_annotations='No overall title, subtitle, or gray explanatory text beneath colorbar',
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}), indent=2)+'\n')
    print('\n'.join(str(p) for p in files))


if __name__ == '__main__':
    main()
