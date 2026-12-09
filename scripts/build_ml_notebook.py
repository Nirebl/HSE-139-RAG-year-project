"""Build and execute the checkpoint-3 report from saved experiment artifacts."""

import argparse
import sys
from pathlib import Path
from textwrap import dedent

import nbformat as nbf
from jupyter_client import KernelManager
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]


def build_notebook():
    """Create the report narrative and the cells that render its archived evidence."""
    cells = []

    def prose(text):
        cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))

    def code(text):
        cells.append(nbf.v4.new_code_cell(dedent(text).strip()))

    prose("""
        # Incident Copilot · Дообучение поиска по документации

        **Вопрос исследования.** Помогает ли контрастивное дообучение BGE находить размеченную страницу документации по вопросу инженера?

        Сравниваем лексические методы, исходный BGE и дообученный BGE. Отдельно проверяем разброс по seed, объём train и аугментации. Задача ограничена поиском страниц в известном домене. Качество ответов RAG здесь не измеряется.
    """)
    code(r"""
        import hashlib
        import json
        from collections import Counter
        from pathlib import Path
        from statistics import mean

        from IPython.display import Image, Markdown, display

        reports = Path("reports/checkpoint-3-dl-retrieval")

        def read(name):
            return json.loads((reports / name).read_bytes())

        def decimal(value):
            return f"{value:.4f}".replace(".", ",")

        def signed(value):
            return f"{value:+.4f}".replace(".", ",")

        def table(columns, rows):
            def line(values):
                return "| " + " | ".join(str(value) for value in values) + " |"
            body = [line(columns), line(["---"] * len(columns)), *(line(row) for row in rows)]
            display(Markdown("\n".join(body)))

        split = read("split.json")
        baseline = read("validation-baselines.json")
        seeds = read("bge-main-summary.json")
        curve = read("learning-curve-summary.json")
        augmentation = read("augmentation-summary.json")
        plan = read("final-evaluation-plan.json")
        test = read("test-final.json")
        notes = read("error-analysis.json")
        expected = hashlib.sha256((reports / "final-evaluation-plan.json").read_text(encoding="utf-8").encode()).hexdigest()
        assert test["plan_sha256_lf"] == expected
        assert test["question_ids"] == split["splits"]["test"]
        assert test["split_sha256"] == plan["split_sha256"] == seeds["split_sha256"]
        assert test["data"] == plan["data"] == split["snapshot"]
        assert baseline["question_ids"] == split["splits"]["validation"]
        assert len({curve["split_sha256"], augmentation["split_sha256"], test["split_sha256"]}) == 1
        primary = test["metric_selection"]["primary"]
        metric_names = [primary, *test["metric_selection"]["secondary"]]
    """)
    prose("""
        ## Корпус и разбиение

        Вопросы 2021–2025 годов взяты из Stack Overflow, Blender Stack Exchange и GIS Stack Exchange. Целевые страницы получены из ссылок принятого ответа за вычетом ссылок, уже указанных автором вопроса. Это неполная разметка релевантности на уровне страницы.

        Использованы Matplotlib 3.10.7, Blender 4.5 и QGIS 3.44. Корпус и split закреплены хешами. Точные и близкие вопросы объединены в группы и разнесены с seed 42. Все методы получают заголовок, текст и код вопроса после удаления URL. Документ представлен заголовком страницы, разделом и текстом чанка.

        Исторический пул страниц сформирован с учётом целей и заголовков всех вопросов. Test является внутренним holdout уже исследованного корпуса. Целевые страницы могут повторяться между split, а supervised-пары при обучении ограничены train. [Источники и отбор](multimodal-documentation-qa/README.md) · [Manifest разбиения](reports/checkpoint-3-dl-retrieval/split.json)

        Условия источников различаются. Для публикаций Stack Exchange этого периода действует CC BY-SA 4.0, для Matplotlib — лицензия на основе PSF, для руководства Blender — CC BY-SA 4.0 или новее с исключениями, для QGIS — GNU FDL 1.3 или новее. [Stack Exchange](https://stackoverflow.com/help/licensing) · [Matplotlib](https://matplotlib.org/3.10.7/project/license.html) · [Blender](https://docs.blender.org/manual/en/4.5/copyright.html) · [QGIS](https://docs.qgis.org/3.44/en/docs/about/license/index.html)
    """)
    code(r"""
        domains = {"matplotlib": "Matplotlib", "blender": "Blender", "qgis": "QGIS"}
        table(
            ["Домен", "Train", "Validation", "Test", "Страницы", "Чанки"],
            [
                [label, *[split["summary"][name]["domain_questions"][domain] for name in ("train", "validation", "test")],
                 test["candidate_counts"][domain]["pages"], test["candidate_counts"][domain]["chunks"]]
                for domain, label in domains.items()
            ],
        )
        table(
            ["Пересечение", "Вопросы", "Группы", "Целевые страницы"],
            [[pair, counts["questions"], counts["groups"], counts["target_pages"]]
             for pair, counts in split["overlaps"].items()],
        )
        print("Снимок данных:", split["snapshot"]["revision"])
        print("Связей вопрос–страница:", sum(row["target_links"] for row in split["summary"].values()))
        print("Отсутствующих целей:", sum(row["missing_target_links"] for row in split["summary"].values()))
    """)
    prose("""
        ## Метрика и обучение

        Для инженера важно, насколько рано находится первая размеченная страница. Если её ранг в top‑10 равен r, RR@10 равен 1/r. При промахе RR@10 равен нулю. MRR@10 — среднее RR по вопросам. Дополнительно считаем Hit@5 и макросредние Recall@5/10. Recall использует все известные цели в знаменателе, включая отсутствующие в корпусе. Пустая выдача даёт ноль.

        Страница получает максимальный балл своего чанка. При равном балле порядок определяет стабильный ID. Кандидаты — все страницы известного домена. **MRR@10 предварительная**. Окончательного согласования с куратором пока нет. Выбор метрики задаётся отдельно от ранжирования и обучения.

        TF‑IDF использует косинус, BM25 — Okapi. Для frozen BGE и всех обученных моделей совпадают исходная ревизия BAAI/bge-small-en-v1.5, префикс запроса, CLS, L2 и усечение до 512 токенов. Train даёт 335 связей вопрос–страница. Для каждой выбираем один чанк по TF‑IDF. Дообучаем энкодер три эпохи с AdamW, симметричной контрастивной функцией потерь и маской известных релевантных страниц. Веса FP32, обучение с BF16 autocast. После обучения заново кодируем корпус.
    """)
    prose("""
        ## Validation · базовые методы и устойчивость

        53 вопроса. Для основной серии показаны три независимых запуска от одних pretrained-весов. Выборочное стандартное отклонение вычислено при ddof=1. Seed 42 назначен заранее для кривой, аугментаций и разбора ошибок.
    """)
    code(r"""
        metric_rows = [[name, *[decimal(report["metrics"][m]) for m in metric_names], baseline["run_id"]]
                       for name, report in baseline["methods"].items()]
        metric_rows.extend(
            [f"BGE seed {run['seed']}", *[decimal(run["validation_metrics"][m]) for m in metric_names], run["run_id"]]
            for run in seeds["runs"]
        )
        table(["Метод", *metric_names, "Прогон"], metric_rows)
        stat = seeds["seed_statistics"][primary]
        display(Markdown(
            f"Среднее по трём seed **{decimal(stat['mean'])} ± {decimal(stat['std'])}**. "
            f"Разница со frozen BGE **{signed(stat['mean'] - baseline['methods']['BGE frozen']['metrics'][primary])}**."
        ))
    """)
    prose("""
        ## Validation · объём обучения

        Вложенные подвыборки сформированы по доменам с сохранением групп. На каждой точке по три эпохи. Число шагов растёт вместе с объёмом train. Точка 100% взята из основного запуска seed 42.
    """)
    code(r"""
        table(
            ["Доля", "Вопросы", "Пары", "Шаги", primary, "Прогон"],
            [[f"{point['train_percent']}%", point["question_count"], point["positive_pairs"], point["training_steps"],
              decimal(point["metrics"][primary]), point["run_id"]] for point in curve["points"]],
        )
        display(Image(filename=str(reports / "learning-curve.png"), width=720))
    """)
    prose("""
        ## Validation · аугментации

        Перефразирование заменяет одну фразу из фиксированного словаря. Опечатка переставляет две соседние буквы в одном обычном слове. Обе правки используют один план и сохраняют технические сущности и разметку. Условия имеют одинаковые 335 пар, 66 шагов, порядок батчей и seed 42. При отсутствии допустимой правки используется исходный запрос.

        Например, в blender:245691 фраза «I would like to» заменена на «I want to», а «perhaps» на «perhpas». [Аудит и примеры](reports/checkpoint-3-dl-retrieval/augmentation-audit.json)
    """)
    code(r"""
        labels = {"original": "Исходные", "paraphrase": "Перефразирование",
                  "typo": "Опечатки", "combined": "Совместно"}
        rows = []
        for condition in augmentation["conditions"]:
            mode = condition["mode"]
            coverage = condition["coverage"]
            changed = 0 if coverage is None else coverage["changed_questions"]
            fallback = augmentation["train_question_count"] - changed
            rows.append([labels[mode], changed, fallback, *[decimal(condition["metrics"][m]) for m in metric_names],
                         signed(condition["delta_from_original"][primary]), condition["run_id"]])
        table(["Режим", "Изменено", "Исходные", *metric_names, "Δ основной", "Прогон"], rows)
    """)
    prose("""
        ## Test · финальное сравнение

        53 отложенных вопроса. До оценки зафиксированы TF‑IDF, BM25, frozen BGE и три основных обученных seed. Варианты объёма и аугментации сравниваются на validation. [Зафиксированный протокол](reports/checkpoint-3-dl-retrieval/final-evaluation-plan.json) · [Test-результаты и ранги](reports/checkpoint-3-dl-retrieval/test-final.json)
    """)
    code(r"""
        from io import BytesIO
        import matplotlib.pyplot as plt

        table(["Метод", *metric_names],
              [[name, *[decimal(result["metrics"][m]) for m in metric_names]]
               for name, result in test["methods"].items()])
        holdout_stat = test["seed_statistics"][primary]
        ref = test["methods"]["BGE frozen"]["metrics"][primary]
        display(Markdown(
            f"Три обученных seed на test **{decimal(holdout_stat['mean'])} ± {decimal(holdout_stat['std'])}** "
            f"(ddof=1). Разница среднего со frozen BGE **{signed(holdout_stat['mean'] - ref)}**."
        ))
        names = list(test["methods"])
        fig, axis = plt.subplots(figsize=(7.1, 3.45), layout="constrained")
        for metric, color, offset in ((primary, "#164d72", -0.17), ("Recall@10", "#a8572b", 0.17)):
            axis.barh([i + offset for i in range(len(names))],
                      [test["methods"][name]["metrics"][metric] for name in names],
                      color=color, height=0.3, label=metric)
        axis.set_yticks(range(len(names)), names)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.22)
        axis.set_axisbelow(True)
        axis.set_title("Финальная выдача на 53 test-вопросах", loc="left")
        axis.set_xlabel("Среднее по вопросам")
        axis.legend(frameon=False, loc="upper right")
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=150)
        plt.close(fig)
        display(Image(data=buffer.getvalue(), width=720))
    """)
    prose("""
        ## Test · разбор 12 случаев

        До оценки задано правило отбора. В каждом домене по возможности берём по одному вопросу из четырёх случаев попадания в top‑10 у seed 42 и frozen BGE. Если в категории несколько кандидатов или остались свободные места, используем порядок SHA‑256 от seed 42 и ID. Доли причин в такой подборке служат описанием примеров.

        Ниже приведены реальные top‑3 и ранг первой цели в top‑10. Причины сформулированы как гипотезы после просмотра вопроса и выданных страниц.
    """)
    code(r"""
        bases = {"matplotlib": "https://matplotlib.org/3.10.7/",
                 "blender": "https://docs.blender.org/manual/en/4.5/",
                 "qgis": "https://docs.qgis.org/3.44/en/"}
        categories = {"both_hit": "нашли оба", "trained_only": "нашёл seed 42",
                      "frozen_only": "нашёл frozen", "both_miss": "промахнулись оба"}

        def doc_link(page):
            domain, slug = page.split(":", 1)
            return f"[{slug}]({bases[domain]}{slug}.html)"

        def rank_text(rank):
            return str(rank) if rank is not None else "промах в top‑10"

        sample = test["error_sample"]
        assert notes["test_run_id"] == test["run_id"]
        assert 10 <= len(sample) <= 15
        assert set(notes["cases"]) == {row["question_id"] for row in sample}
        blocks = []
        for row in sample:
            qid = row["question_id"]
            note = notes["cases"][qid]
            targets = ", ".join(map(doc_link, row["targets"]))
            trained = ", ".join(map(doc_link, row["trained_top3"]))
            frozen = ", ".join(map(doc_link, row["frozen_top3"]))
            blocks.append("\n".join((
                f"### {domains[row['domain']]} · {qid} · {categories[row['category']]}",
                f"{note['question']}",
                f"- **Цели.** {targets}",
                f"- **Seed 42.** {trained}. Ранг первой цели — **{rank_text(row['trained_rank_at_10'])}**.",
                f"- **Frozen.** {frozen}. Ранг первой цели — **{rank_text(row['frozen_rank_at_10'])}**.",
                f"- **{note['category']}.** {note['hypothesis']}",
            )))
        display(Markdown("\n\n".join(blocks)))
        counts = Counter(note["category"] for note in notes["cases"].values())
        table(["Наблюдение в подборке", "Случаи"], counts.most_common())
        trained_queries = test["methods"]["BGE seed 42"]["queries"]
        frozen_queries = test["methods"]["BGE frozen"]["queries"]
        transitions = Counter(
            (trained_queries[qid]["first_relevant_rank_at_10"] is not None,
             frozen_queries[qid]["first_relevant_rank_at_10"] is not None)
            for qid in test["question_ids"]
        )
        table(["Сравнение на всех test-вопросах", "Количество"],
              [[label, transitions[pair]] for label, pair in (
                  ("Нашли оба", (True, True)), ("Только seed 42", (True, False)),
                  ("Только frozen BGE", (False, True)), ("Промахнулись оба", (False, False)),
              )])
    """)
    prose("""
        ## Выводы и границы интерпретации
    """)
    code(r"""
        first, middle, last = curve["points"][0], curve["points"][2], curve["points"][-1]
        range_delta = last["metrics"][primary] - first["metrics"][primary]
        last_delta = last["metrics"][primary] - middle["metrics"][primary]
        frozen_val = baseline["methods"]["BGE frozen"]["metrics"][primary]
        val_delta = seeds["seed_statistics"][primary]["mean"] - frozen_val
        test_delta = holdout_stat["mean"] - ref
        ref_metrics = test["methods"]["BGE frozen"]["metrics"]
        hit_delta = test["seed_statistics"]["Hit@5"]["mean"] - ref_metrics["Hit@5"]
        recall_delta = test["seed_statistics"]["Recall@10"]["mean"] - ref_metrics["Recall@10"]
        paragraphs = [
            f"**Дообучение.** Средняя разница со frozen BGE составила {signed(val_delta)} на validation "
            f"и {signed(test_delta)} на test. На test Hit@5 изменился на {signed(hit_delta)}, "
            f"Recall@10 на {signed(recall_delta)}. Выборочное SD MRR@10 по seed равно {decimal(holdout_stat['std'])}. "
            "При трёх seed и 53 запросах вывод относится к этому holdout.",
            f"**Данные.** От 10% до 100% MRR@10 изменился на {signed(range_delta)}, "
            f"а от 50% до 100% на {signed(last_delta)}. Вместе с объёмом менялись число шагов и набор тем.",
            "**Аугментации.** На validation перефразирование почти сохранило MRR@10, "
            "опечатки и совместный режим дали более низкий результат. Это один seed и конкретные локальные правила.",
            *[f"**{item['topic']}.** {item['text']}" for item in notes["findings"]],
            "**Ограничения.** Не все полезные страницы размечены. В историческом пуле использованы заголовки "
            "и цели всех вопросов, а target pages пересекаются между выборками. В test QGIS всего семь вопросов. "
            "Длинные запросы и чанки усекаются, изображения остаются вне этого эксперимента. "
            "Финальная метрика остаётся предварительной.",
        ]
        display(Markdown("\n\n".join(paragraphs)))
    """)
    prose(r"""
        ## Воспроизведение

        Команды из корня репозитория с проектным Python. Для обучения и нового расчёта выдачи нужны локальные BGE-веса указанной ревизии и CUDA. Сохранённые JSON и рисунок достаточны для сборки ноутбука. Прогоны создают новые файлы и защищают существующие результаты от перезаписи.

            .\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
            .\.venv\Scripts\python.exe -B -m src.dl_retrieval.splits --check
            .\.venv\Scripts\python.exe -B -m src.dl_retrieval.baselines --device cuda --output reports/checkpoint-3-dl-retrieval/validation-baselines.json
            .\.venv\Scripts\python.exe -B -m src.dl_retrieval.training --seed 42 --device cuda --smoke
            foreach ($seed in 42,123,2026) { .\.venv\Scripts\python.exe -B -m src.dl_retrieval.training --seed $seed --device cuda --allow-provisional-metric }
            .\.venv\Scripts\python.exe -B -m src.dl_retrieval.learning_curve prepare
            foreach ($percent in 10,25,50) { .\.venv\Scripts\python.exe -B -m src.dl_retrieval.training --seed 42 --device cuda --allow-provisional-metric --train-percent $percent }
            .\.venv\Scripts\python.exe -B -m src.dl_retrieval.learning_curve summarize
            .\.venv\Scripts\python.exe -B -m src.dl_retrieval.augmentation_study prepare
            foreach ($mode in 'paraphrase','typo','combined') { .\.venv\Scripts\python.exe -B -m src.dl_retrieval.training --seed 42 --device cuda --allow-provisional-metric --augmentation $mode }
            .\.venv\Scripts\python.exe -B -m src.dl_retrieval.augmentation_study summarize
            .\.venv\Scripts\python.exe -B -m src.dl_retrieval.final_evaluation freeze
            .\.venv\Scripts\python.exe -B -m src.dl_retrieval.final_evaluation evaluate --device cuda
            .\.venv\Scripts\python.exe -B scripts/build_ml_notebook.py --output ML-reproduced.ipynb

        Для отдельных повторов обучения можно задать новый ID через --run-id. Таблицы выше относятся к зафиксированным ID и хешам. Гипотезы по ошибкам сохранены отдельно, поэтому их можно сверить с отобранными случаями. [Качественный разбор](reports/checkpoint-3-dl-retrieval/error-analysis.json)
    """)

    for index, cell in enumerate(cells, start=1):
        cell["id"] = f"cp3-{index:02}"
    return nbf.v4.new_notebook(
        cells=cells,
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "ML.ipynb")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Notebook already exists: {args.output}")
    notebook = build_notebook()
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv[0] = sys.executable
    NotebookClient(
        notebook, km=manager, kernel_name="python3", timeout=120,
        resources={"metadata": {"path": str(ROOT)}},
    ).execute()
    nbf.validate(notebook)
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        nbf.write(notebook, file)
    print(f"Executed in a fresh kernel: {args.output}")


if __name__ == "__main__":
    main()
