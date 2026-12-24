import numpy as np
import pandas as pd
import matplotlib
from matplotlib.collections import LineCollection, QuadMesh
from matplotlib.container import BarContainer
from matplotlib.text import Annotation

import code_benchmark_worker as old


BASE_INSPECT = old.inspect_case
REFERENCES = {}
CHANGED = ['line_styles', 'rank_segments', 'step_interpolation', 'mid_step', 'vline_data_units',
           'scatter_names', 'scientific_labels', 'tenor_spacing', 'center_bar_ticks',
           'hist2d_vectors', 'individual_bar_colors', 'shared_colorbar', 'symbolic_point']


def capture(env):
    REFERENCES.clear()
    for key in ['new_df_brindabella', 'df', 'df1', 'years', 'population', 'data', 'c']:
        value = env.get(key)
        if isinstance(value, (pd.DataFrame, pd.Series, np.ndarray)):
            REFERENCES[key] = value.copy()
        elif isinstance(value, list):
            REFERENCES[key] = list(value)


def paths(ax):
    result = []
    for line in ax.lines:
        vertices = line.get_path().vertices
        data = ax.transData.inverted().transform(line.get_transform().transform(vertices))
        if len(data) > 1:
            result.append([(a, b) for a, b in zip(data[:-1], data[1:]) if np.isfinite([a, b]).all()])
    for collection in ax.collections:
        if isinstance(collection, LineCollection):
            pieces = []
            for vertices in collection.get_segments():
                data = ax.transData.inverted().transform(collection.get_transform().transform(vertices))
                pieces.extend((a, b) for a, b in zip(data[:-1], data[1:]) if np.isfinite([a, b]).all())
            result.append(pieces)
    return result


def same(a, b, atol=1e-7):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=1e-7, atol=atol))


def segment_present(segments, expected):
    return any(same([a, b], expected) or same([b, a], expected) for a, b in segments)


def label_point(text, ax):
    if isinstance(text, Annotation) and text.xycoords == 'data':
        return ax.transData.transform(text.xy)
    return text.get_transform().transform(text.get_position())


def inspect_case(case, env, colorbars, output):
    name = case['name']
    if name not in CHANGED:
        return BASE_INSPECT(case, env, colorbars, output)
    axes = old.all_axes()
    checks, evidence = {}, {'checker_version': '2.0'}
    if name == 'line_styles':
        frame = REFERENCES['new_df_brindabella']
        styles = ['-', '-', '--', '-', '--', '-', '--']
        matches = []
        for ax in axes:
            by_label = {line.get_label(): line for line in ax.lines}
            matches.append(all(col in by_label and same(by_label[col].get_ydata(orig=False), frame[col].to_numpy())
                               and by_label[col].get_linestyle() == style for col, style in zip(frame.columns[:7], styles)))
        checks['seven_original_series_and_requested_styles'] = any(matches)
    elif name == 'rank_segments':
        segments = [s for ax in axes for group in paths(ax) for s in group]
        values = [1, 4, 2, 5]
        expected = [([i-.25, y], [i+.25, y]) for i, y in enumerate(values, 1)]
        expected += [([i+.25, values[i-1]], [i+.75, values[i]]) for i in range(1, 4)]
        checks['correct_plateaus_and_connections'] = all(segment_present(segments, pair) for pair in expected)
        checks['no_vertical_jumps'] = not any(np.isclose(a[0], b[0]) and not np.isclose(a[1], b[1]) for a, b in segments)
    elif name == 'step_interpolation':
        checks['rendered_step_geometry'] = any(
            len(group) >= 3 and any(abs(a[0]-b[0]) > 1e-7 and np.isclose(a[1], b[1]) for a, b in group)
            and any(abs(a[1]-b[1]) > 1e-7 and np.isclose(a[0], b[0]) for a, b in group)
            and all(np.isclose(a[0], b[0]) or np.isclose(a[1], b[1]) for a, b in group)
            for ax in axes for group in paths(ax))
    elif name == 'mid_step':
        x, y = np.asarray(env.get('x', []), dtype=float).ravel(), np.asarray(env.get('y', []), dtype=float).ravel()
        valid = len(x) == len(y) and len(x) >= 2 and np.isfinite(x).all() and np.isfinite(y).all() and np.all(np.diff(x) > 0)
        found = False
        if valid:
            edges = np.r_[x[0], (x[:-1]+x[1:])/2, x[-1]]
            for ax in axes:
                for group in paths(ax):
                    horizontal = all(any(np.isclose(a[1], value) and np.isclose(b[1], value)
                        and min(a[0], b[0]) <= left+1e-7 and max(a[0], b[0]) >= right-1e-7
                        for a, b in group) for left, right, value in zip(edges[:-1], edges[1:], y))
                    jumps = all(np.isclose(a[1], b[1]) or (np.isclose(a[0], b[0]) and np.isclose(a[0], edges[1:-1]).any()) for a, b in group)
                    found |= horizontal and jumps
        checks.update(ordered_finite_samples=bool(valid), nearest_sample_plateaus=bool(found))
    elif name == 'vline_data_units':
        def good(ax):
            return any(np.isclose(a[0], b[0]) and same(sorted([a[1], b[1]]), [.25, .5]) for group in paths(ax) for a, b in group)
        candidates = [ax for ax in axes if not any(other.figure is ax.figure and other.bbox.x0 < ax.bbox.x0-1 for other in axes)]
        stable = False
        for ax in candidates:
            if not good(ax):
                continue
            limits = ax.get_ylim()
            ax.set_ylim(-2, 3)
            ax.figure.canvas.draw()
            stable |= good(ax)
            ax.set_ylim(limits)
            ax.figure.canvas.draw()
        checks['left_line_uses_data_y_coordinates'] = stable
    elif name == 'scatter_names':
        frame = REFERENCES['df']
        matches = []
        for ax in axes:
            points = old.legacy.point_sets(ax)
            matches.append(all(any(same(p, [row.Saves, row.SoTA]) for p in points)
                               and any(t.get_text() == row.Player and t.get_visible()
                                       and np.linalg.norm(label_point(t, ax)-ax.transData.transform([row.Saves, row.SoTA])) < 25
                                       for t in ax.texts) for row in frame.itertuples()))
        checks['original_players_and_points_match'] = any(matches)
    elif name == 'scientific_labels':
        found = False
        for ax in axes:
            containers = [c for c in ax.containers if isinstance(c, BarContainer) and len(c) == 2
                          and same([b.get_height() for b in c], [40, 60])]
            if not containers:
                continue
            bars = containers[-1]
            matches = []
            for bar, target in zip(bars, [40/15000, 60/12000]):
                candidates = []
                for text in ax.texts:
                    match = old.re.fullmatch(r'\s*([+-]?\d+(?:\.(\d*))?)[eE]([+-]?\d+)\s*', text.get_text())
                    if not match or not text.get_visible():
                        continue
                    tolerance = .5 * 10. ** (int(match[3])-len(match[2] or '')) + 1e-12
                    position = label_point(text, ax)
                    center = ax.transData.transform([bar.get_x()+bar.get_width()/2, bar.get_height()])
                    candidates.append(abs(float(text.get_text())-target) <= tolerance and abs(position[0]-center[0]) < 4)
                matches.append(any(candidates))
            found |= all(matches)
        checks['original_bars_and_corresponding_scientific_labels'] = found
    elif name == 'tenor_spacing':
        months, yields = np.array([1, 3, 6, 12, 60, 120]), np.array([5.381, 5.451, 5.505, 5.393, 4.255, 4.109])
        labels = ['1M', '3M', '6M', '1Y', '5Y', '10Y']
        found = False
        for ax in axes:
            tick_pairs = list(zip(ax.get_xticks(), [t.get_text() for t in ax.get_xticklabels()]))
            for line in ax.lines:
                x, y = np.asarray(line.get_xdata(orig=False)), np.asarray(line.get_ydata(orig=False))
                if len(x) != 6 or not same(y, yields) or x[0] <= 0 or not same(x/months, np.full(6, x[0])):
                    continue
                found |= all(any(np.isclose(tick, value) and text == label for tick, text in tick_pairs) for value, label in zip(x, labels))
        checks['yields_month_spacing_and_matching_ticks'] = found
    elif name == 'center_bar_ticks':
        checks['original_population_and_centered_year_ticks'] = any(
            len(old.bars(ax)) == 12 and same([b.get_height() for b in old.bars(ax)], REFERENCES['population'])
            and same([b.get_x()+b.get_width()/2 for b in old.bars(ax)], ax.get_xticks())
            and [t.get_text() for t in ax.get_xticklabels()] == [str(y) for y in REFERENCES['years']] for ax in axes)
    elif name == 'hist2d_vectors':
        frame = REFERENCES['df1']
        choices = [(frame.iloc[2].to_numpy(), frame.iloc[3].to_numpy()), (frame.iloc[:, 2].to_numpy(), frame.iloc[:, 3].to_numpy())]
        found = False
        for ax in axes:
            for collection in ax.collections:
                if not isinstance(collection, QuadMesh) or collection.get_array() is None:
                    continue
                coords = collection.get_coordinates()
                for x, y in choices:
                    expected = np.histogram2d(x, y, bins=[coords[0, :, 0], coords[:, 0, 1]])[0].T
                    found |= same(np.asarray(collection.get_array()), expected) and np.isclose(expected.sum(), len(x))
        checks['histogram_contains_original_row_or_column_pairs'] = found
    elif name == 'individual_bar_colors':
        labels = ['one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight']
        values = [302, 11, 73, 10, 68, 36, 42, 30]
        colors = matplotlib.colors.to_rgba_array(REFERENCES['c'])
        found = False
        for ax in axes:
            actual = []
            for container in ax.containers:
                if not isinstance(container, BarContainer):
                    continue
                horizontal = container.orientation == 'horizontal'
                ticks = ax.get_yticks() if horizontal else ax.get_xticks()
                texts = ax.get_yticklabels() if horizontal else ax.get_xticklabels()
                for bar in container:
                    value = bar.get_width() if horizontal else bar.get_height()
                    if value <= 0 or not len(ticks):
                        continue
                    center = bar.get_y()+bar.get_height()/2 if horizontal else bar.get_x()+bar.get_width()/2
                    i = int(np.argmin(abs(ticks-center)))
                    text = texts[i].get_text()
                    if text in [str(j) for j in range(8)]:
                        text = labels[int(text)]
                    actual.append((text, value, bar.get_facecolor()))
            palette = sorted(tuple(np.round(c, 6)) for _, _, c in actual)
            expected_palette = sorted(tuple(np.round(c, 6)) for c in colors)
            found |= len(actual) == 8 and palette == expected_palette and all(
                any(t == label and np.isclose(v, value) for t, v, c in actual) for label, value in zip(labels, values))
        checks['original_category_values_and_requested_palette'] = found
    elif name == 'shared_colorbar':
        found = False
        for cb in colorbars:
            maps = [(ax, c) for ax in cb.ax.figure.axes if ax is not cb.ax for c in ax.collections if isinstance(c, QuadMesh)]
            if len(maps) != 2:
                continue
            (a, first), (b, second) = maps
            union = max(a.bbox.x1, b.bbox.x1)-min(a.bbox.x0, b.bbox.x0)
            samples = np.linspace(0, 50, 11)
            colors = cb.cmap(cb.norm(samples))
            shared = same(first.cmap(first.norm(samples)), colors) and same(second.cmap(second.norm(samples)), colors)
            square = abs(a.bbox.width-a.bbox.height) < 2 and abs(b.bbox.width-b.bbox.height) < 2
            label = cb.ax.xaxis.label
            found |= (cb.orientation == 'horizontal' and abs(a.bbox.y0-b.bbox.y0) < 2 and abs(a.bbox.y1-b.bbox.y1) < 2
                      and len([c for c in colorbars if c.ax.figure is cb.ax.figure]) == 1 and shared and square
                      and union > 0 and abs(cb.ax.bbox.width/union-.5) < .05
                      and label.get_ha() == 'right' and label.get_position()[0] >= .95 and bool(label.get_text().strip()))
        checks['aligned_square_maps_share_norm_and_half_width_colorbar'] = found
    elif name == 'symbolic_point':
        base = BASE_INSPECT(case, env, colorbars, output)
        checks.update(base['checks'])
        checks['curve_covers_requested_domain'] = any(
            len(line.get_xdata()) > 10 and abs(min(line.get_xdata(orig=False))) < .02
            and abs(max(line.get_xdata(orig=False))-3) < .02 for ax in axes for line in ax.lines)
        evidence['coverage_limit'] = 'Agg only; interactive-window behavior is not assessed'
    return dict(checks={key: bool(value) for key, value in checks.items()}, task_pass=bool(checks) and all(checks.values()), evidence=evidence)
