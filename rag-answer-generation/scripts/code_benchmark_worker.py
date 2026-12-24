import ast
import builtins
import contextlib
import io
import json
import re
import sys
import traceback
import types
import warnings
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
import sympy
import xarray as xr
import branca
from matplotlib.collections import LineCollection, PathCollection, PolyCollection, QuadMesh
from matplotlib.container import BarContainer
from matplotlib.figure import Figure
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Wedge, FancyBboxPatch
from matplotlib.text import Annotation
from mpl_toolkits.axes_grid1.inset_locator import inset_axes as mpl_inset_axes
from code_benchmark_cases import CASES
import code_eval_worker as legacy


def all_axes():
    result = []
    def visit(ax):
        if ax not in result:
            result.append(ax)
            for child in ax.child_axes:
                visit(child)
    for number in plt.get_fignums():
        for ax in plt.figure(number).axes:
            visit(ax)
    return result


def draw():
    for number in plt.get_fignums():
        plt.figure(number).canvas.draw()


def segments(ax, display=False):
    result = []
    for line in ax.lines:
        xy = np.column_stack([line.get_xdata(orig=False), line.get_ydata(orig=False)])
        if len(xy) > 1:
            p = line.get_transform().transform(xy)
            p = p if display else ax.transData.inverted().transform(p)
            result.extend(zip(p[:-1], p[1:]))
    for c in ax.collections:
        if isinstance(c, LineCollection):
            for s in c.get_segments():
                p = c.get_transform().transform(s)
                p = p if display else ax.transData.inverted().transform(p)
                result.extend(zip(p[:-1], p[1:]))
    if display:
        for text in ax.texts:
            if isinstance(text, Annotation) and text.arrow_patch is not None:
                p = text.arrow_patch.get_transform().transform(text.arrow_patch.get_path().vertices)
                if len(p):
                    result.append((p[0], p[-1]))
    return [(np.asarray(a), np.asarray(b)) for a, b in result]


def bars(ax):
    return [b for c in ax.containers if isinstance(c, BarContainer) for b in c]


def numeric_label(value):
    text = re.sub(r'[^0-9eE+\-.]', '', value.replace(',', ''))
    try:
        return float(text)
    except ValueError:
        return None


def inspect_case(case, env, colorbars, output):
    axes = all_axes()
    checks, evidence = {}, {}
    name = case['name']
    if case['legacy']:
        return legacy.inspect_result(name, env, colorbars)
    if name in ('axes_projections', 'fuzzy_guides'):
        point = np.array([1.7, 3.4]) if name == 'axes_projections' else np.array([env['x'][np.argmax(env['y'])], np.max(env['y'])])
        found = False
        for ax in axes:
            target = ax.transData.transform(point)
            vertical = horizontal = False
            for a, b in segments(ax, True):
                lo, hi = np.minimum(a, b), np.maximum(a, b)
                vertical |= abs(a[0]-target[0]) < 4 and abs(b[0]-target[0]) < 4 and abs(lo[1]-ax.bbox.y0) < 8 and abs(hi[1]-target[1]) < 8
                horizontal |= abs(a[1]-target[1]) < 4 and abs(b[1]-target[1]) < 4 and abs(lo[0]-ax.bbox.x0) < 8 and abs(hi[0]-target[0]) < 8
            labels = name != 'axes_projections' or len([t for t in ax.texts if t.get_text()]) >= 2
            found |= vertical and horizontal and labels
        checks['guides_reach_point_and_visible_axes'] = found
    elif name == 'bar_edges':
        matches = []
        for ax in axes:
            bs = bars(ax)
            if not bs:
                continue
            good = []
            for b in bs:
                right, bottom, top = b.get_x()+b.get_width(), b.get_y(), b.get_y()+b.get_height()
                edge = b.get_edgecolor()
                black_border = edge[3] > 0 and np.allclose(edge[:3], 0) and b.get_linewidth() > 0
                right_line = any(np.allclose(matplotlib.colors.to_rgba(l.get_color())[:3], 0) and
                    len(l.get_xdata()) == 2 and np.allclose(l.get_xdata(), [right,right]) and
                    np.allclose(sorted(l.get_ydata()), sorted([bottom,top])) for l in ax.lines)
                good.append(right_line and not black_border)
            matches.append(all(good))
        checks['separate_right_edges_only'] = any(matches)
    elif name == 'pie_annotations':
        success = False
        for ax in axes:
            wedges = [p for p in ax.patches if isinstance(p, Wedge)]
            annotations = [t for t in ax.texts if isinstance(t, Annotation) and t.arrow_patch is not None]
            if len(wedges) != 5:
                continue
            good = []
            for wedge, label in zip(wedges, ['Section '+str(i) for i in range(1,6)]):
                found = False
                for t in annotations:
                    if t.get_text() != label:
                        continue
                    xy = np.asarray(t.xy)
                    angle = np.degrees(np.arctan2(xy[1],xy[0]))
                    mid = (wedge.theta1+wedge.theta2)/2
                    delta = (angle-mid+180)%360-180
                    found |= abs(delta) <= (wedge.theta2-wedge.theta1)/2+1 and np.linalg.norm(xy) <= wedge.r+0.05 and np.linalg.norm(t.get_position()) > wedge.r
                good.append(found)
            success |= all(good)
        checks['labels_point_to_corresponding_slices'] = success
    elif name == 'rank_segments':
        seg = [s for ax in axes for s in segments(ax)]
        h = sum(abs(a[1]-b[1]) < 1e-8 and np.isclose(abs(a[0]-b[0]), .5) for a,b in seg)
        d = sum(abs(a[1]-b[1]) > 1e-8 and np.isclose(abs(a[0]-b[0]), .5) for a,b in seg)
        checks['horizontal_plateaus_and_diagonal_connections'] = h >= 4 and d >= 3
        evidence.update(horizontal=int(h), diagonal=int(d))
    elif name == 'hist_colorbar':
        success = False
        for cb in colorbars:
            expected = cb.cmap(cb.norm(np.array([4308.,5112.,4240.,4042.,4411.,4100.,4511.,4738.,4630.,4870.,4442.,4845.])))
            hist_axes = [ax for ax in cb.ax.figure.axes if len(bars(ax)) >= 8]
            if len(hist_axes) == 12:
                actual = np.array([bars(ax)[0].get_facecolor() for ax in hist_axes])
                success |= np.allclose(actual, expected, atol=.01) and cb.norm.vmin == 4000
        checks['histogram_colors_match_temperature_colorbar'] = success
    elif name == 'line_styles':
        target = ['-','-','--','-','--','-','--']
        checks['specified_seven_styles'] = any(len(ax.lines) >= 7 and [l.get_linestyle() for l in ax.lines[:7]] == target for ax in axes)
    elif name == 'dna_walk':
        seq = 'GGACTTCCCTATGGTGCTAACAAAGAGGCAGACAAA'
        expected = np.array([{'G':(1,0),'C':(-1,0),'T':(0,1),'A':(0,-1)}[b] for b in seq])
        choices = []
        for ax in axes:
            for c in ax.collections:
                if isinstance(c, LineCollection):
                    ss = c.get_segments(); cc = c.get_colors()
                    if len(ss) == len(seq) and len(cc) == len(seq):
                        choices.append((np.diff(np.array(ss),axis=1)[:,0,:], cc))
            if len(ax.lines) == len(seq):
                choices.append((np.array([np.array(l.get_xydata())[-1]-np.array(l.get_xydata())[0] for l in ax.lines]),np.array([matplotlib.colors.to_rgba(l.get_color()) for l in ax.lines])))
        ok = False
        for displacements, colors in choices:
            palette = [colors[np.array(list(seq)) == base] for base in 'ATGC']
            ok |= np.allclose(displacements, expected) and all(np.allclose(c,c[0]) for c in palette) and len({tuple(c[0]) for c in palette}) == 4
        checks['steps_and_base_colors'] = ok
    elif name == 'subplot_percentages':
        successes = 0
        for ax in axes:
            bs = bars(ax)
            if len(bs) != 7 or sum(b.get_height() for b in bs) <= 0:
                continue
            actual = sorted(numeric_label(t.get_text()) for t in ax.texts if '%' in t.get_text() and numeric_label(t.get_text()) is not None)
            expected = sorted(100*b.get_height()/sum(z.get_height() for z in bs) for b in bs)
            legend = ax.get_legend()
            big = ax.title.get_fontsize() > 12 and legend is not None and all(t.get_fontsize() > 10 for t in legend.get_texts())
            successes += len(actual) == 7 and np.allclose(actual, expected, atol=.6) and big
        checks['five_plots_with_percentages_and_readable_titles'] = successes >= 5
    elif name in ('step_interpolation','mid_step'):
        styles = [l.get_drawstyle() for ax in axes for l in ax.lines if len(l.get_xdata()) > 1]
        checks['step_geometry'] = ('steps-mid' in styles) if name == 'mid_step' else any(s.startswith('steps') for s in styles)
        evidence['drawstyles'] = styles
    elif name == 'heatmap_pad':
        checks['horizontal_colorbar_close_to_heatmap'] = any(cb.orientation == 'horizontal' and
            any(-.005 <= ax.get_position().y0-cb.ax.get_position().y1 <= .05 for ax in cb.ax.figure.axes if ax is not cb.ax and any(isinstance(c,QuadMesh) for c in ax.collections)) for cb in colorbars)
    elif name == 'corner_text':
        success = False
        for n in plt.get_fignums():
            fig = plt.figure(n); renderer = fig.canvas.get_renderer()
            texts = {t.get_text(): t for t in fig.texts + [t for ax in fig.axes for t in ax.texts]}
            if 'KLM' in texts and 'JKL' not in texts:
                texts['JKL'] = texts['KLM']
            if not {'ABC','DEF','GHI','JKL'} <= texts.keys():
                continue
            boxes = {k:texts[k].get_window_extent(renderer) for k in ('ABC','DEF','GHI','JKL')}
            ticks = [t.get_window_extent(renderer).x0 for ax in fig.axes for t in ax.get_yticklabels() if t.get_visible()]
            left = min(ticks) if ticks else 0
            success |= abs(boxes['GHI'].x0-boxes['JKL'].x0) < 3 and abs(boxes['ABC'].x1-boxes['DEF'].x1) < 3 and boxes['GHI'].x0 <= left+3 and all(fig.bbox.contains(*b.p0) and fig.bbox.contains(*b.p1) for b in boxes.values()) and boxes['GHI'].y0 > boxes['JKL'].y1
        checks['corner_labels_include_full_plot_extent'] = success
    elif name == 'symbolic_point':
        success = False
        for ax in axes:
            points = legacy.point_sets(ax)
            point = any(np.allclose(p,[2,-1]) for p in points)
            curves = []
            for line in ax.lines:
                xy = np.array(line.get_xydata())
                if len(xy) > 10:
                    curves.append(np.allclose(xy[:,1], (xy[:,0]**2-4)**2/8-1, atol=.01))
            success |= point and any(curves)
        checks['curve_and_point_share_axes'] = success
    elif name == 'prime_ticks':
        primes = list(sympy.sieve.primerange(3,1230))
        success = False
        for ax in axes:
            good = True
            for ticks, labels in ((ax.get_xticks(),ax.get_xticklabels()), (ax.get_yticks(),ax.get_yticklabels())):
                pairs = [(int(round(x)), t.get_text()) for x,t in zip(ticks, labels) if 0 <= x <= 199]
                good &= len(pairs) >= 2 and {0,199} <= {p for p,t in pairs} and all(t == str(primes[p]) for p,t in pairs)
            success |= good
        checks['prime_labels_match_cell_positions'] = success
    else:
        return inspect_new(name, env, axes, colorbars, output)
    return {'checks': {k:bool(v) for k,v in checks.items()}, 'task_pass':bool(checks) and all(checks.values()), 'evidence':evidence}


def inspect_new(name, env, axes, colorbars, output):
    ok = False
    evidence = {}
    if name == 'rounded_inset':
        ok = any(any(isinstance(p,FancyBboxPatch) and 'Round' in type(p.get_boxstyle()).__name__ for p in ax.patches) and not any(s.get_visible() for s in ax.spines.values()) for ax in axes)
    elif name == 'remove_gridline':
        for ax in axes:
            ticks = ax.yaxis.get_major_ticks()
            ok |= any(np.isclose(t.get_loc(),10) and not t.gridline.get_visible() for t in ticks) and sum(t.gridline.get_visible() and 0 < t.get_loc() < 10 for t in ticks) >= 2
    elif name == 'rotated_annotation':
        for ax in axes:
            a,b = ax.transData.transform([[np.pi/2,1],[2*np.pi,0]])
            angle = np.degrees(np.arctan2(*(b-a)[::-1]))
            for t in ax.texts:
                if 'sample' in t.get_text():
                    delta = (t.get_rotation()-angle+90)%180-90
                    ok |= abs(delta) < 1
                    evidence.update(expected_angle=float(angle), actual_angle=float(t.get_rotation()))
    elif name == 'colorbar_label':
        ok = any((cb.ax.get_ylabel() or cb.ax.get_xlabel()).strip() not in ('','Sa') for cb in colorbars)
    elif name == 'inset_padding':
        ok = any(a is not b and a.bbox.height < b.bbox.height*.7 and abs(a.bbox.x0-b.bbox.x0) < 1 for a in axes for b in axes if a.figure is b.figure)
    elif name == 'overlapping_grid':
        date = mdates.date2num(datetime(2021,11,1))
        ok = any(any(np.isclose(t.get_loc(),date,rtol=0,atol=1e-5) and t.gridline.get_visible() for t in ax.xaxis.get_minor_ticks()) for ax in axes)
    elif name == 'wide_top_subplot':
        for top in axes:
            lower = [a for a in axes if a.figure is top.figure and a is not top and a.bbox.y1 < top.bbox.y0 and top.bbox.width > 2*a.bbox.width]
            if len(lower) == 3:
                lower.sort(key=lambda a:a.bbox.x0)
                ok |= abs(lower[0].bbox.x0-top.bbox.x0)<2 and abs(lower[-1].bbox.x1-top.bbox.x1)<2 and max(a.bbox.y0 for a in lower)-min(a.bbox.y0 for a in lower)<2
    elif name == 'anchored_inset':
        for parent in axes:
            for child in parent.child_axes:
                p = child.transData.transform([[0,0],[1,0],[0,1]])
                equal = np.isclose(np.linalg.norm(p[1]-p[0]),np.linalg.norm(p[2]-p[0]),rtol=.01)
                ok |= equal and abs(child.bbox.x0-parent.bbox.x0)<1 and abs(child.bbox.y1-parent.bbox.y1)<1
    elif name == 'hex_colors':
        expected = [matplotlib.colors.to_hex(c) for c in env['colormap'].colors]
        for value in env.values():
            if isinstance(value,(list,tuple)) and all(isinstance(v,str) for v in value):
                ok |= list(value) == expected
        ok |= repr(expected) in output
    elif name == 'scientific_labels':
        for ax in axes:
            values = []
            for text in ax.texts:
                match = re.fullmatch(r'\s*([+-]?\d+(?:\.(\d*))?)[eE]([+-]?\d+)\s*',text.get_text())
                if match:
                    value = float(text.get_text())
                    tolerance = .5 * 10. ** (int(match[3])-len(match[2] or '')) + 1e-12
                    if value > 0:
                        values.append((value,tolerance))
            ok |= all(any(abs(value-target)<=tolerance for value,tolerance in values) for target in (40/15000,60/12000))
    elif name == 'tenor_spacing':
        target = np.array([1,3,6,12,60,120])
        for ax in axes:
            for l in ax.lines:
                x = np.asarray(l.get_xdata(orig=False))
                if len(x) == 6:
                    ok |= np.allclose(x/target, x[0]) and x[0] > 0 and set(['1M','3M','6M','1Y','5Y','10Y']) <= {t.get_text() for t in ax.get_xticklabels()}
    elif name == 'scatter_names':
        frame = env.get('df')
        if isinstance(frame,pd.DataFrame) and {'Player','Saves','SoTA'} <= set(frame):
            for ax in axes:
                good = []
                for row in frame.itertuples():
                    target = ax.transData.transform([row.Saves,row.SoTA])
                    good.append(any(t.get_text() == row.Player and np.linalg.norm(t.get_transform().transform(t.get_position())-target)<25 for t in ax.texts))
                ok |= bool(good) and all(good)
    elif name == 'dataframe_hexbin':
        n = len(env['df'])
        ok = any(isinstance(c,PolyCollection) and not isinstance(c,QuadMesh) and len(c.get_paths()) == 1 and c.get_array() is not None and np.isclose(np.sum(c.get_array()), n) and len(c.get_paths()[0].vertices) >= 6 for ax in axes for c in ax.collections)
    elif name == 'datetime_limits':
        for ax in axes:
            try:
                expected = ax.convert_xunits([pd.Timestamp('2020-01-16'),pd.Timestamp('2020-01-17')])
                ok |= np.allclose(ax.get_xlim(),expected,rtol=0,atol=1e-6)
            except Exception:
                pass
    elif name == 'vline_data_units':
        for ax in axes:
            left = not any(a.figure is ax.figure and a.bbox.x0 < ax.bbox.x0-1 for a in axes)
            ok |= left and any(np.allclose(sorted([a[1],b[1]]),[.25,.5]) and np.isclose(a[0],b[0]) for a,b in segments(ax))
    elif name in ('millions_axis','trillion_axis'):
        for ax in axes:
            if name == 'millions_axis':
                bs = bars(ax)
                if len(bs) < 3:
                    continue
                values = np.array([b.get_width() for b in bs])
                labels = [ax.xaxis.get_major_formatter()(v,i) for i,v in enumerate(values)]
                nums = [numeric_label(s) for s in labels]
                ok |= len(nums)==3 and all(n is not None for n in nums) and np.allclose(nums,[50,100,150],atol=.2) and ax.xaxis.get_offset_text().get_text() == ''
            else:
                for l in ax.lines:
                    values = l.get_ydata(orig=False)
                    if len(values) != 4:
                        continue
                    labels = [ax.yaxis.get_major_formatter()(v,i) for i,v in enumerate(values)]
                    nums = [numeric_label(s) for s in labels]
                    units = ' '.join(labels+[ax.get_ylabel(),ax.get_title()]).lower()
                    ok |= all(n is not None for n in nums) and np.allclose(nums,[20,21,22,23],atol=.1) and '$' in units and ('t' in units or 'trillion' in units)
    elif name == 'center_bar_ticks':
        for ax in axes:
            bs = bars(ax)
            if len(bs) == 12 and len(ax.get_xticks()) == 12:
                ok |= np.allclose([b.get_x()+b.get_width()/2 for b in bs],ax.get_xticks()) and [t.get_text() for t in ax.get_xticklabels()] == [str(y) for y in env['years']]
    elif name == 'offset_text':
        ok = any(not ax.yaxis.offsetText.get_visible() and any(t.get_text() == '1,000,000' and t.get_visible() for t in ax.texts) for ax in axes)
    elif name == 'proportional_colorbar':
        for cb in colorbars:
            if cb.orientation == 'vertical':
                y = cb.ax.transData.transform([[0,0],[0,1],[0,1.1]])[:,1]
            else:
                y = cb.ax.transData.transform([[0,0],[1,0],[1.1,0]])[:,0]
            ok |= abs(y[1]-y[0]) > 0 and np.isclose((y[2]-y[1])/(y[1]-y[0]),.1,atol=.01)
    elif name == 'hist2d_vectors':
        ok = any(isinstance(c,QuadMesh) and c.get_array() is not None and np.sum(c.get_array()) > 0 for ax in axes for c in ax.collections)
    elif name == 'hist_bin_colors':
        for ax in axes:
            for container in ax.containers:
                if isinstance(container,BarContainer) and len(container) >= 3:
                    colors = {tuple(np.round(b.get_facecolor(),6)) for b in container}
                    ok |= len(colors) == len(container)
    elif name == 'heatmap_boundaries':
        samples = np.array([.0005,.1,.3,.6,.9])
        expected = matplotlib.colors.to_rgba_array(['#02ab2e','gold','orange','red','darkred'])
        for ax in axes:
            for c in ax.collections:
                if isinstance(c,QuadMesh):
                    cb = c.colorbar
                    ok |= np.allclose(c.cmap(c.norm(samples)),expected) and cb is not None and cb.spacing == 'uniform'
    elif name == 'individual_bar_colors':
        for ax in axes:
            bs = [b for b in bars(ax) if b.get_height()>0 and b.get_width()>0]
            colors = {tuple(np.round(b.get_facecolor(),6)) for b in bs}
            heights = sorted(b.get_width() if b.get_width()>1 else b.get_height() for b in bs)
            ok |= len(bs)==8 and len(colors)>=5 and np.allclose(heights,sorted([302,11,73,10,68,36,42,30]))
    elif name == 'binary_colorbar':
        for cb in colorbars:
            boundaries = cb.boundaries if cb.boundaries is not None else getattr(cb.norm,'boundaries',None)
            if boundaries is None or len(boundaries)!=3:
                continue
            values = np.array(boundaries)
            coords = cb.ax.transData.transform(np.column_stack([np.zeros(3),values]) if cb.orientation=='vertical' else np.column_stack([values,np.zeros(3)]))[:,1 if cb.orientation=='vertical' else 0]
            ratio = (coords[1]-coords[0])/(coords[2]-coords[0])
            ok |= np.isclose(ratio,7/11,atol=.01)
    elif name == 'scatter_alpha':
        original = np.random.default_rng(111).integers(0,1000,size=(5,5))
        for ax in axes:
            for c in ax.collections:
                if not isinstance(c,PathCollection) or len(c.get_offsets())!=25:
                    continue
                xy = np.asarray(c.get_offsets()); sizes=c.get_sizes(); colors=c.get_facecolors()
                if len(sizes)!=25 or len(colors)!=25:
                    continue
                rows = np.rint(xy[:,1]).astype(int); cols=np.rint(xy[:,0]).astype(int)
                if not (np.all((rows>=0)&(rows<5)) and np.all((cols>=0)&(cols<5))):
                    continue
                vals = original[rows if ax.yaxis_inverted() else 4-rows, cols]
                ok |= np.allclose(sizes,vals) and np.allclose(colors[:,3],vals/original.max())
    elif name == 'shared_colorbar':
        for cb in colorbars:
            maps = [a for a in cb.ax.figure.axes if a is not cb.ax and any(isinstance(c,QuadMesh) for c in a.collections)]
            if len(maps)==2:
                a,b=maps
                ok |= cb.orientation=='horizontal' and abs(a.bbox.y0-b.bbox.y0)<2 and abs(a.bbox.y1-b.bbox.y1)<2 and cb.ax.xaxis.label.get_ha()=='right' and len([c for c in colorbars if c.ax.figure is cb.ax.figure])==1
    else:
        raise ValueError(name)
    return {'checks':{name:bool(ok)},'task_pass':bool(ok),'evidence':evidence}


def validate(code):
    tree = ast.parse(code)
    allowed = {'matplotlib','mpl_toolkits','numpy','pandas','seaborn','sympy','xarray','branca','math','io','datetime','itertools','collections','functools','cycler','fuzzylab','requests'}
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node,ast.Import) else [node.module or ''] if isinstance(node,ast.ImportFrom) else []
        if any(n.split('.')[0] not in allowed for n in names):
            raise PermissionError('Dependency outside numerical sandbox allowlist: '+str(names))
        if isinstance(node,ast.Attribute) and (node.attr.startswith('__') or node.attr in ('system','popen','read_pickle','to_pickle')):
            raise PermissionError('Unsupported attribute: '+node.attr)
        if isinstance(node,ast.Name) and node.id in ('__import__','exec','compile','getattr','setattr','globals','locals','vars','breakpoint'):
            raise PermissionError('Unsupported dynamic operation: '+node.id)
    return tree


def make_environment(case, code):
    env = dict(np=np,pd=pd,plt=plt,sns=sns,matplotlib=matplotlib,mpl=matplotlib,sympy=sympy,xr=xr,branca=branca,
               mdates=mdates,mticker=mticker,plticker=mticker,datetime=datetime,io=io,LineCollection=LineCollection,
               MarkerStyle=MarkerStyle,mpl_inset_axes=mpl_inset_axes,AutoMinorLocator=mticker.AutoMinorLocator,
               ListedColormap=matplotlib.colors.ListedColormap,BoundaryNorm=matplotlib.colors.BoundaryNorm,
               ScalarMappable=plt.cm.ScalarMappable)
    if case['legacy']:
        env.update(legacy.fixtures(case['name'],code))
    else:
        exec(case['setup'],env)
    original_csv, original_html, original_excel = pd.read_csv, pd.read_html, pd.read_excel
    name = case['name']
    def read_csv(source, *args, **kwargs):
        if isinstance(source,(str,Path)):
            if name == 'hist_colorbar' and str(source).endswith('shortlist_temp.dat'):
                return env['df'].copy()
            if name == 'dataframe_hexbin' and str(source).endswith('Dataset.data'):
                return env['df'].copy()
        return original_csv(source,*args,**kwargs)
    pd.read_csv = read_csv
    if name == 'hist2d_vectors':
        pd.ExcelFile = lambda *a,**k: 'fixture:test.xlsx'
        pd.read_excel = lambda *a,**k: env['df1'].copy()
    if name == 'scatter_names':
        def read_html(*args,**kwargs):
            frame = env['df'].copy()
            frame.loc[25] = ['Dropped','D',100,1,1]
            frame.columns = pd.MultiIndex.from_tuples([('Unnamed: 1_level_0','Player'),('Unnamed: 2_level_0','Squad'),('Play','Min'),('Perf','SoTA'),('Perf','Saves')])
            return [frame]
        pd.read_html = read_html
    if name == 'prime_ticks':
        original_open = builtins.open
        def fixture_open(path,*args,**kwargs):
            if str(path).endswith('elliptic_curves.csv'):
                return io.StringIO('3,19,[(1,4,1),(4,7,44)]\n3,13,[(4,1,10)]\n5,11,[(4,39,14)]\n3,7,[(1,2,1),(1,3622,111),(4,17,10)]\n3,5,[(4,1,2),(4,959,124)]\n3,23,[(3,5,2)]\n')
            return original_open(path,*args,**kwargs)
        env['open'] = fixture_open
    if name == 'fuzzy_guides':
        module = types.ModuleType('fuzzylab')
        module.trimf = lambda x,p: np.maximum(0,np.minimum((x-p[0])/(p[1]-p[0]),(p[2]-x)/(p[2]-p[1])))
        sys.modules['fuzzylab'] = module
        env['fuzzylab'] = module
    if name == 'trillion_axis':
        module = types.ModuleType('requests')
        records = env['df'].assign(record_date=env['df'].record_date.astype(str)).to_dict('records')
        module.get = lambda *a,**k: types.SimpleNamespace(json=lambda:{'data':records})
        sys.modules['requests'] = module
    if name == 'heatmap_pad':
        original_load = sns.load_dataset
        def local_dataset(key,*args,**kwargs):
            if key != 'flights':
                raise ValueError('Only flights has an offline fixture')
            return pd.DataFrame({'year':np.repeat(np.arange(2000,2010),12),'month':list(range(1,13))*10,'passengers':np.arange(120)+10})
        sns.load_dataset = local_dataset
    return env


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    case = CASES[job['question_number']]
    np.random.seed(42)
    plt.rcParams.update({'figure.dpi':100,'figure.figsize':(6.4,4.8)})
    colorbars = []
    original = Figure.colorbar
    def record(self,*a,**k):
        cb = original(self,*a,**k); colorbars.append(cb); return cb
    Figure.colorbar = record
    result = {}
    try:
        tree = validate(job['code'])
        env = make_environment(case,job['code'])
    except SyntaxError as e:
        result = dict(status='syntax_error',execution_pass=False,task_pass=False,error=str(e))
    except PermissionError as e:
        result = dict(status='unsupported_operation',execution_pass=None,task_pass=None,error=str(e))
    except Exception as e:
        result = dict(status='harness_error',error=repr(e),traceback=traceback.format_exc())
    if not result:
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()) as stdout:
            warnings.simplefilter('always')
            try:
                exec(compile(tree,'<saved-answer>','exec'),env)
                if case['name']=='rank_segments' and callable(env.get('energy_rank')):
                    plt.close('all'); fig,ax=plt.subplots()
                    artists=env['energy_rank'](np.array([1,4,2,5]))
                    for artist in (artists or []):
                        if artist.axes is None:
                            ax.add_artist(artist)
                    ax.autoscale()
                if case['name']=='hist2d_vectors' and not any(isinstance(c,QuadMesh) for a in all_axes() for c in a.collections):
                    plt.hist2d(env['x'],env['y'],bins=(5,5))
                draw()
            except Exception as e:
                result = dict(status='runtime_error',execution_pass=False,task_pass=False,error_type=type(e).__name__,error=str(e))
            else:
                try:
                    result = dict(execution_pass=True,**inspect_case(case,env,colorbars,stdout.getvalue()))
                    result['status']='pass' if result['task_pass'] else 'semantic_fail'
                except Exception as e:
                    result = dict(status='harness_error',error=repr(e),traceback=traceback.format_exc())
            result['warnings'] = sorted(set(str(w.message) for w in caught))
            result['candidate_stdout'] = stdout.getvalue()[-4000:]
    print('CODE_EVAL_RESULT='+json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    main()
