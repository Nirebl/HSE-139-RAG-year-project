import ast
import json
import os
import sys
import traceback
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import PathCollection
from matplotlib.container import BarContainer
from matplotlib.figure import Figure
from matplotlib.markers import MarkerStyle
from matplotlib.quiver import Quiver


def validate_code(code):
    tree = ast.parse(code)
    allowed = {"matplotlib", "numpy", "pandas", "seaborn", "math", "sympy"}
    forbidden = {"open", "exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars", "input", "breakpoint"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(x.name.split(".")[0] not in allowed for x in node.names):
            raise ValueError("Import outside allowed numerical libraries")
        if isinstance(node, ast.ImportFrom) and (not node.module or node.module.split(".")[0] not in allowed or node.level):
            raise ValueError("Import outside allowed numerical libraries")
        if isinstance(node, ast.Name) and node.id in forbidden:
            raise ValueError(f"Forbidden name: {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in {"read_csv", "read_pickle", "read_excel", "load", "loadtxt", "load_dataset", "save", "savefig", "to_csv", "to_pickle", "system", "popen"}):
            raise ValueError(f"Forbidden attribute: {node.attr}")
    return tree


def fixtures(case, code):
    env = {"np": np, "pd": pd, "plt": plt, "sns": sns, "matplotlib": matplotlib, "MarkerStyle": MarkerStyle}
    if case == "categorical":
        env["df"] = pd.DataFrame({"col1": list("aabbb"), "col2": [1, 3, 1, 5, 3]})
    elif case == "projection":
        env.update(x1=1, y1=5, x2=6, y2=7, x0=0, y0=0, x3=0, y3=0, C=-23)
    elif case == "quiver":
        env.update(O=[0, 0], V=[2, 1])
    elif case == "ticks":
        n = 191
        env.update(feature_names=np.array([f"feature_{i:03d}" for i in range(n)]),
                   gini_impu=np.linspace(.001, .2, n), std_gini=np.full(n, .001), idx_gini=np.arange(n))
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.barh(range(n), env["gini_impu"])
        env.update(fig=fig, ax=ax)
    elif case == "vertical_labels":
        env.update(a=[2000, 4000, 3000, 8000, 6000, 3000, 3000, 4000] * 3,
                   b=[.8, .9, .83, .81, .86, .89, .89, .8] * 3, c=list(range(1, 25)))
    elif case == "centered_colors":
        y = np.random.normal(30, 30, 100)
        x = np.random.uniform(0, 50, 100)
        env.update(x=x, y=y)
        if "scatterplot(" not in code and "scatter(" not in code:
            env["s"] = sns.scatterplot(x=x, y=y, hue=y, size=y, palette="RdBu", sizes=(50, 50))
    return env


def point_sets(ax):
    points = []
    for collection in ax.collections:
        if isinstance(collection, PathCollection):
            xy = np.asarray(collection.get_offsets(), dtype=float)
            display = collection.get_offset_transform().transform(xy)
            points.extend(ax.transData.inverted().transform(display).tolist())
    for line in ax.lines:
        if line.get_marker() not in ("", "None", "none", None):
            points.extend(np.column_stack([line.get_xdata(orig=False), line.get_ydata(orig=False)]).tolist())
    return points


def numeric(text):
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def inspect_result(case, env, colorbars):
    figures = [plt.figure(number) for number in plt.get_fignums()]
    for fig in figures:
        fig.canvas.draw()
    axes = [ax for fig in figures for ax in fig.axes]
    checks, evidence = {}, {}
    if case == "categorical":
        valid = False
        for ax in axes:
            ticks = dict(zip([x.get_text() for x in ax.get_xticklabels()], ax.get_xticks()))
            points = np.asarray(point_sets(ax))
            if points.shape != (5, 2) or not {"a", "b"} <= ticks.keys():
                continue
            groups = {label: sorted(points[np.abs(points[:, 0] - ticks[label]) < .4, 1].tolist()) for label in ("a", "b")}
            valid |= all(len(groups[k]) == len(v) and np.allclose(groups[k], v) for k, v in {"a": [1., 3.], "b": [1., 3., 5.]}.items())
            evidence["groups"] = groups
            checks["one_tick_per_category"] = all([t.get_text() for t in ax.get_xticklabels()].count(label) == 1 for label in ("a", "b"))
        checks["correct_category_points"] = valid
    elif case == "projection":
        p1, p2, p3 = np.array([1., 5.]), np.array([6., 7.]), np.zeros(2)
        direction = p2 - p1
        expected = p1 + np.dot(p3 - p1, direction) / np.dot(direction, direction) * direction
        points = [p for ax in axes for p in point_sets(ax)]
        checks["projection_is_plotted"] = any(np.allclose(p, expected, atol=1e-8) for p in points)
        evidence.update(expected=expected.tolist(), plotted_points=points)
    elif case == "quiver":
        arrows = [c for ax in axes for c in ax.collections if isinstance(c, Quiver)]
        checks["arrow_present"] = bool(arrows)
        tips = []
        for arrow in arrows:
            ax = arrow.axes
            for path, offset in zip(arrow.get_paths(), arrow.get_offsets()):
                display = arrow.get_transform().transform(path.vertices) + arrow.get_offset_transform().transform(offset)
                points = ax.transData.inverted().transform(display)
                tip = points[np.argmax(points @ np.array([2., 1.]))]
                tips.append(tip.tolist())
        checks["arrow_tip_at_2_1"] = any(np.linalg.norm(np.asarray(tip) - [2., 1.]) < .03 for tip in tips)
        evidence["arrow_tips"] = tips
    elif case == "ticks":
        expected_labels = env["feature_names"][env["idx_gini"]].tolist()
        expected_ticks = np.arange(len(expected_labels))
        checks["positions_and_labels_match_bars"] = any(
            len(ax.get_yticks()) == len(expected_ticks) and np.allclose(ax.get_yticks(), expected_ticks)
            and [t.get_text() for t in ax.get_yticklabels()] == expected_labels for ax in axes)
        evidence["tick_counts"] = [len(ax.get_yticks()) for ax in axes]
    elif case in ("horizontal_labels", "vertical_labels"):
        checked = []
        for ax in axes:
            renderer = ax.figure.canvas.get_renderer()
            for container in ax.containers:
                if not isinstance(container, BarContainer):
                    continue
                if container.orientation != ("horizontal" if case == "horizontal_labels" else "vertical"):
                    continue
                for bar in container:
                    value = bar.get_width() if case == "horizontal_labels" else bar.get_height()
                    matches = [t for t in ax.texts if numeric(t.get_text()) is not None and np.isclose(numeric(t.get_text()), value)]
                    cx, cy = bar.get_x() + bar.get_width() / 2, bar.get_y() + bar.get_height() / 2
                    desired = ax.transData.transform([cx, cy])
                    placed, rotated = False, False
                    for t in matches:
                        box = t.get_window_extent(renderer)
                        center = (box.p0 + box.p1) / 2
                        if case == "horizontal_labels":
                            ymin = ax.transData.transform([0, bar.get_y()])[1]
                            ymax = ax.transData.transform([0, bar.get_y() + bar.get_height()])[1]
                            endpoint = ax.transData.transform([bar.get_x() + bar.get_width(), cy])[0]
                            visible = ax.figure.bbox.contains(*center)
                            placed |= bool(visible and min(ymin, ymax) <= center[1] <= max(ymin, ymax) and center[0] >= endpoint - box.width / 2 - 3)
                        else:
                            placed |= bool(np.max(np.abs(center - desired)) <= 3)
                            rotated |= np.isclose(t.get_rotation() % 180, 90)
                    checked.append({"value": float(value), "label_at_requested_position": bool(placed), "vertical_rotation": bool(rotated)})
        checks["all_bars_labeled_at_requested_position"] = bool(checked) and all(x["label_at_requested_position"] for x in checked)
        if case == "vertical_labels":
            checks["all_labels_rotated_90"] = bool(checked) and all(x["vertical_rotation"] for x in checked)
        evidence["bars"] = checked
    elif case == "half_marker":
        groups = {}
        for ax in axes:
            for collection in ax.collections:
                if not isinstance(collection, PathCollection):
                    continue
                colors = collection.get_facecolors()
                if not len(colors):
                    continue
                for i, offset in enumerate(collection.get_offsets()):
                    box = collection.get_paths()[i % len(collection.get_paths())].get_extents()
                    key = (id(ax), *np.round(offset, 7).tolist())
                    groups.setdefault(key, []).append((box.bounds, colors[i % len(colors)]))
        complete = 0
        for items in groups.values():
            for i, (a, ca) in enumerate(items):
                for b, cb in items[i + 1:]:
                    distinct = not np.allclose(ca, cb)
                    left_right = (np.isclose(a[0], -.5) and np.isclose(a[2], .5) and np.isclose(b[0], 0) and np.isclose(b[2], .5)) or (np.isclose(b[0], -.5) and np.isclose(b[2], .5) and np.isclose(a[0], 0) and np.isclose(a[2], .5))
                    top_bottom = (np.isclose(a[1], -.5) and np.isclose(a[3], .5) and np.isclose(b[1], 0) and np.isclose(b[3], .5)) or (np.isclose(b[1], -.5) and np.isclose(b[3], .5) and np.isclose(a[1], 0) and np.isclose(a[3], .5))
                    background_half = any(np.isclose(full[2], 1) and np.isclose(full[3], 1) and (np.isclose(half[2], .5) or np.isclose(half[3], .5)) for full, half in ((a, b), (b, a)))
                    complete += int(distinct and (left_right or top_bottom or background_half))
        checks["complete_marker_with_separate_half_colors"] = complete > 0
        evidence.update(points_with_paths=len(groups), complementary_pairs=complete)
    elif case == "centered_colors":
        checks["colorbar_present"] = bool(colorbars)
        centered, matching = False, False
        for colorbar in colorbars:
            mappable = colorbar.mappable
            centered |= bool(np.isclose(mappable.norm(0), .5))
            for ax in axes:
                for c in ax.collections:
                    if not isinstance(c, PathCollection) or len(c.get_offsets()) != 100:
                        continue
                    y = np.asarray(c.get_offsets())[:, 1]
                    expected = mappable.cmap(mappable.norm(y))
                    colors = c.get_facecolors()
                    matching |= colors.shape == expected.shape and np.allclose(colors, expected, atol=.015)
        checks.update(zero_at_color_midpoint=centered, scatter_matches_colorbar=matching)
    else:
        raise ValueError(f"Unknown case {case}")
    return {"checks": {k: bool(v) for k, v in checks.items()}, "evidence": evidence,
            "task_pass": bool(checks) and all(checks.values())}


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    np.random.seed(42)
    plt.rcParams.update({"figure.dpi": 100, "figure.figsize": (6.4, 4.8)})
    colorbars = []
    original = Figure.colorbar
    def record_colorbar(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        colorbars.append(result)
        return result
    Figure.colorbar = record_colorbar
    try:
        tree = validate_code(job["code"])
        env = fixtures(job["case"], job["code"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                exec(compile(tree, "<saved-answer>", "exec"), env)
                for number in plt.get_fignums():
                    plt.figure(number).canvas.draw()
            except Exception as error:
                result = {"execution_pass": False, "task_pass": False, "status": "runtime_error",
                          "error_type": type(error).__name__, "error": str(error)}
            else:
                try:
                    result = {"execution_pass": True, **inspect_result(job["case"], env, colorbars)}
                    result["status"] = "pass" if result["task_pass"] else "semantic_fail"
                except Exception as error:
                    result = {"status": "harness_error", "error": repr(error), "traceback": traceback.format_exc()}
            result["warnings"] = sorted(set(str(w.message) for w in caught))
    except Exception as error:
        result = {"status": "blocked_code", "error": repr(error)}
    print("CODE_EVAL_RESULT=" + json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
