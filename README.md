# 🔎 Incident Copilot

### RAG-система для технической поддержки и расследования инцидентов

> Годовой проект по теме **«RAG-система / дообучение LLM под домен»**

---

## 📌 Итоговая тема

**Разработка RAG-системы для технической поддержки и диагностики программных инцидентов на основе технической документации, runbook-инструкций и истории предыдущих инцидентов.**

Проект объединяет два направления:

- Question Answering по технической документации ПО;
- поиск и анализ информации из корпоративной базы знаний, технической поддержки и истории инцидентов.

Цель проекта — создать **Incident Copilot**, который сможет не просто отвечать на вопросы по документации, а помогать инженеру диагностировать реальные технические проблемы на основе найденных источников.

---



## 👥 Состав команды

- **Никита Тарасевич**
- **Кужагалиев Нурсултан**
- **Крейденко Александр**
- **Раушан Миннегулов**



### 🎓 Куратор

**Фарид Мустафин**

---



## 💡 Идея проекта

При эксплуатации программных систем инженерам приходится искать информацию сразу в нескольких источниках:

- технической документации;
- внутренних инструкциях и runbook'ах;
- тикетах технической поддержки;
- отчётах о предыдущих инцидентах;
- postmortem-разборах.

Обычный поиск по ключевым словам часто не позволяет быстро найти решение, а LLM без доступа к актуальной базе знаний может генерировать недостоверные ответы.

Мы хотим построить RAG-систему, которая по описанию проблемы сможет:

1. найти релевантные части технической документации;
2. найти похожие прошлые инциденты;
3. подобрать подходящие инструкции и runbook'и;
4. сформировать возможные причины проблемы;
5. предложить последовательность диагностических действий;
6. предоставить ссылки на использованные источники;
7. отказаться от уверенного ответа, если в базе недостаточно информации.



### Пример запроса

> После нового deployment API начал периодически возвращать `503`, при этом выросла latency PostgreSQL. Какие могут быть причины и что проверить?

Система должна найти похожие инциденты и релевантную документацию, после чего сформировать **обоснованный ответ с диагностическими шагами и ссылками на источники**.

---



## 📚 Данные

Для проекта планируется использовать несколько типов открытых данных.

### Техническая документация

В качестве основной базы знаний можно использовать документацию популярных open-source систем:

- Kubernetes;
- PostgreSQL;
- документацию других программных продуктов и инфраструктурных инструментов.



### Technical Question Answering

Для построения baseline и оценки retrieval/QA планируется использовать **IBM TechQA** — датасет с техническими вопросами и корпусом технической документации.

### Инциденты и Root Cause Analysis

Для поиска похожих проблем и анализа причин планируется рассмотреть:

- **RCAEval** — benchmark с размеченными случаями отказов микросервисных систем;
- публичные engineering postmortem'ы;
- открытые incident reports;
- собственный набор runbook'ов и сценариев инцидентов.

В результате база знаний будет состоять из нескольких логических частей:

```text
Knowledge Base
├── Technical Documentation
├── Runbooks
├── Support Knowledge
└── Historical Incidents / Postmortems
```

---



## 🧠 Планируемая архитектура

```text
                    ┌─────────────────┐
                    │   User Query    │
                    └────────┬────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ Query Processing    │
                  └──────────┬──────────┘
                             │
                             ▼
              ┌─────────────────────────────┐
              │          Retrieval          │
              │                             │
              │  Dense Search + BM25        │
              │  Metadata Filtering         │
              │  Incident Similarity Search │
              └──────────────┬──────────────┘
                             │
                             ▼
                      ┌─────────────┐
                      │  Reranker   │
                      └──────┬──────┘
                             │
                             ▼
                 ┌──────────────────────┐
                 │ Relevant Evidence    │
                 │ docs / incidents /   │
                 │ runbooks             │
                 └──────────┬───────────┘
                            │
                            ▼
                     ┌─────────────┐
                     │     LLM     │
                     └──────┬──────┘
                            │
                            ▼
                  ┌───────────────────┐
                  │ Grounded Answer   │
                  │ + citations       │
                  │ + confidence      │
                  └───────────────────┘
```

---



## 🔬 Исследовательская часть

В рамках проекта планируется сравнить несколько вариантов построения системы:


| Подход                 | Описание                                                         |
| ---------------------- | ---------------------------------------------------------------- |
| **LLM baseline**       | Ответ без дополнительного контекста                              |
| **Naive RAG**          | Dense embeddings + vector search                                 |
| **Hybrid RAG**         | Dense search + BM25                                              |
| **RAG + Reranker**     | Дополнительное ранжирование найденных документов                 |
| **Advanced RAG**       | Metadata filtering, query rewriting, разные типы источников      |
| **Incident-aware RAG** | Отдельный поиск по документации, runbook'ам и прошлым инцидентам |


Дополнительно планируется исследовать методы снижения hallucinations и способность системы **не отвечать на вопрос**, если найденных источников недостаточно.

### Мультимодальный retrieval по документации

Цель исследования — оценить, как сочетание текста и изображений в пользовательских запросах и в корпусе документации влияет на качество RAG-системы. На первом этапе измерили качество retrieval на 352 вопросах о Matplotlib, Blender и QGIS. [Каталог исследования](multimodal-documentation-qa/) · [Ноутбук с экспериментами](multimodal-documentation-qa/documentation_qa.ipynb)

Для retrieval использовали VL-эмбеддер Qwen3-VL-Embedding-2B. В режиме поиска по тексту и коду он чаще пропускал целевую страницу в вопросах со скриншотом (59,5% промахов в топ-5 против 43,9% в вопросах без изображения). После добавления изображений в запрос и в индекс общий Hit@5 остался равен 46,3%. Следующая гипотеза — поиск улучшится, если сопоставлять деталь на скриншоте с конкретным шагом инструкции.

### Генерация ответов в RAG и проверка кода · Чекпоинт 3

На 50 вопросах по Matplotlib сравнили ответы Qwen3-8B без документации, с BM25, BGE, Hybrid и с заранее подобранными фрагментами (oracle). С oracle доля решений, прошедших проверки кода, выросла с 18,4% до 30,4%. Для автоматических методов поиска прирост на этой выборке статистически не подтверждён. [Методика и результаты](rag-answer-generation/) · [Ноутбук](rag-answer-generation/matplotlib_code_generation.ipynb)

---



## 📊 Метрики



### Retrieval

- Recall@K;
- Precision@K;
- MRR;
- nDCG.



### Generation

- Faithfulness;
- Answer Relevance;
- Answer Correctness;
- Citation Correctness.

Также планируется использовать **human evaluation** для оценки полезности и достоверности ответов.

---



## 🧪 Дополнительные эксперименты

При достаточном времени планируется реализовать:

- Hybrid Search;
- Cross-Encoder / LLM Reranking;
- Query Rewriting;
- metadata-aware retrieval;
- version-aware retrieval;
- поиск похожих инцидентов;
- hallucination detection;
- confidence score;
- механизм abstention;
- adversarial-тестирование RAG-системы.

В adversarial-набор могут входить вопросы, ответа на которые нет в базе, противоречивые документы, устаревшая документация, похожие, но нерелевантные инциденты, разные версии одного ПО и prompt injection внутри документов.

---



## 🛠 Предварительный стек

**Backend:** Python, FastAPI

**RAG / ML:** PyTorch, Hugging Face, Sentence Transformers, LlamaIndex / LangChain

**Retrieval:** Qdrant / FAISS, BM25, embedding models, reranker

**LLM:** open-source LLM и/или API-модели

**Evaluation:** RAGAS и собственный evaluation pipeline

**Infrastructure:** Docker, GitHub Actions

---



## 🗺 План работы



### Этап 1. Исследование и подготовка данных

- изучить существующие RAG-подходы;
- выбрать итоговые наборы данных;
- собрать техническую документацию;
- подготовить корпус документов;
- сформировать первоначальный QA-набор;
- определить baseline и метрики.



### Этап 2. Baseline RAG

- реализовать ingestion pipeline;
- реализовать chunking документов;
- построить embeddings;
- создать vector index;
- реализовать retrieval + generation;
- провести первые эксперименты.



### Этап 3. Улучшение Retrieval

- сравнить embedding-модели;
- реализовать BM25;
- реализовать Hybrid Search;
- добавить reranking;
- провести сравнение методов по retrieval-метрикам.



### Этап 4. Incident Copilot

- добавить корпус incident reports;
- добавить runbook'и;
- реализовать поиск похожих инцидентов;
- объединить retrieval из нескольких источников;
- реализовать генерацию диагностических рекомендаций.



### Этап 5. Борьба с hallucinations

- добавить citations;
- реализовать confidence estimation;
- исследовать механизм abstention;
- сформировать adversarial-набор вопросов;
- провести тестирование устойчивости системы.



### Этап 6. Финальная оценка и приложение

- провести итоговую оценку;
- сравнить разработанные подходы;
- выполнить error analysis;
- реализовать API;
- создать web-интерфейс;
- подготовить демонстрацию и документацию проекта.

---



## 🎯 Ожидаемый результат

Итогом проекта должна стать работающая **RAG-система для помощи в диагностике технических инцидентов**, способная работать сразу с несколькими источниками знаний:

**техническая документация + runbooks + база поддержки + история инцидентов.**

Помимо работающего приложения, проект предполагает полноценную экспериментальную часть: оценку retrieval и generation, сравнение различных RAG-подходов, анализ ошибочных ответов и исследование способов снижения галлюцинаций.

---



## 🚀 Почему это интересно

Большинство простых RAG-систем решают задачу:

> **вопрос → поиск по документам → ответ**

В данном проекте рассматривается более сложный сценарий:

> **описание технической проблемы → поиск документации + поиск похожих инцидентов + поиск runbook'ов → анализ найденных источников → диагностическая рекомендация**

Это делает проект близким к реальным задачам **DevOps, SRE и технической поддержки** и оставляет возможность в дальнейшем развить его в самостоятельный B2B-продукт.
---

## Backend CP4

Ответственный: Нурсултан Кужагалиев.

Backend Incident Copilot реализуется на FastAPI с разделением
на Domain, Application, Infrastructure и Presentation.

### Требования

- Python 3.12
- Docker
- Docker Compose

### Быстрый запуск

В корне репозитория один раз создайте `.env`. Если файл уже есть, пропустите первую команду.

```bash
python3.12 scripts/create_cp4_env.py
docker compose up --build -d --wait --wait-timeout 120
curl http://127.0.0.1:8000/health
```

При первой сборке Docker скачивает зависимости и веса BGE, проверяет
SHA-256 и строит индексы BGE на CPU. Это занимает несколько минут.
При запуске контейнер применяет миграции Alembic и загружает поиск.
Для работы с готовым образом доступ к Hugging Face и GPU не нужны.

[Swagger UI](http://127.0.0.1:8000/docs) · [ReDoc](http://127.0.0.1:8000/redoc)

### Переменные окружения

| Переменная | Назначение |
|---|---|
| APP_NAME | Название приложения |
| APP_VERSION | Версия приложения |
| DATABASE_URL | Строка подключения SQLAlchemy |
| POSTGRES_USER | Пользователь PostgreSQL |
| POSTGRES_PASSWORD | Пароль PostgreSQL |
| POSTGRES_DB | Название базы |
| JWT_SECRET_KEY | Секретный ключ JWT |
| JWT_ISSUER | Издатель JWT |
| JWT_AUDIENCE | Получатель JWT |
| ACCESS_TOKEN_EXPIRE_MINUTES | Время действия токена |
| ALLOW_DEVELOPMENT_STORAGE | Временное хранилище для тестирования авторизации. В Compose всегда `false` |
| SEARCH_ENABLED | Загружать индексы при старте. По умолчанию `true` |

Файл `.env` генерируется локально и не отправляется в Git.

### API

| Метод | Маршрут | Доступ |
|---|---|---|
| POST | /auth/register | Public |
| POST | /auth/token | Public |
| GET | /info | Public |
| GET | /live | Public |
| GET | /health | Public |
| GET | /models | Public |
| POST | /forward | JWT |

### Регистрация

```bash
curl -X POST http://localhost:8000/auth/register \
    -H "Content-Type: application/json" \
    -d '{
        "username": "nursultan",
        "password": "ExamplePassword123"
    }'
```

### Получение токена

```bash
curl -X POST http://localhost:8000/auth/token \
    -H "Content-Type: application/x-www-form-urlencoded" \
    --data-urlencode "username=nursultan" \
    --data-urlencode "password=ExamplePassword123"
```

JWT передается в защищенные маршруты через заголовок
Authorization со схемой Bearer.

### Поиск по документации

Пайплайны описаны в [search_pipelines.json](src/incident_copilot/search_pipelines.json).
При запуске сервис загружает конфигурацию из пакета. `GET /models`
показывает ID, версию, описание, домены и готовность каждого
пайплайна во всех заявленных доменах. `GET /info` возвращает общий список доменов
и тот же метод по умолчанию.

Доступны `matplotlib`, `blender` и `qgis`. По умолчанию используется
лексический поиск `bm25`. Для семантического поиска укажите `bge`.
Пайплайн `hybrid` запрашивает по 50 кандидатов у обоих компонентов
и объединяет их по RRF с параметром 60. Оба индекса должны относиться
к одному снимку корпуса. При равных оценках страницы упорядочиваются
по `page_id`.

Для `POST /forward` обязательны `query` и `domain`. После удаления
внешних пробелов длина вопроса должна составлять от 1 до 2000 символов.
Нулевой символ (`U+0000`) в вопросе недопустим.
По умолчанию возвращается до 5 страниц. Целое число `top_k` задаёт лимит
от 1 до 20. Ответ содержит фактические `pipeline_id`, `pipeline_version`,
`snapshot_id` и список `results` с рангами от единицы. При отсутствии
совпадений сервис возвращает HTTP 200 и пустой список.

| HTTP | Причина |
|---|---|
| 401 | Отсутствующий или недействительный токен |
| 422 | Ошибка в теле запроса, неизвестный домен или пайплайн, выход за лимит |
| 503 | Недоступность поиска для выбранного домена (`search_unavailable`) или хранилища (`storage_unavailable`) |
| 500 | Неожиданная ошибка выполнения |

### Индексы и frozen BGE

Ответственный за подготовку данных и индексы — Александр Крейденко.

[Фабрика поиска](src/incident_copilot/infrastructure/retrieval/factory.py)
использует три корпуса из [CP3](config/dl_retrieval.json) — 663 страницы,
9 610 фрагментов. Для каждого домена она создаёт BM25 и загружает
эмбеддинги фрагментов. Все домены используют один экземпляр frozen
`BAAI/bge-small-en-v1.5` на процесс. При запросе BGE кодирует только
вопрос. В BM25 и BGE оценку страницы и `snippet` определяет лучший фрагмент.
В Hybrid оценку задаёт RRF. Если страницу нашли оба метода, сервис
берёт фрагмент из выдачи BM25.

Версия модели, параметры поиска и контрольные суммы файлов зафиксированы
в конфигурации CP3. Docker включает в образ корпус, файлы модели
(около 134 МБ) и матрицы BGE из `data/cache/cp4/`. При локальном запуске
отсутствующая или повреждённая матрица пересоздаётся. Изменения корпуса,
параметров модели или версий библиотек меняют ключ кеша.

Если при старте веса недоступны, BM25 продолжает работать. Запросы к `bge` и `hybrid`
возвращают `503`. Для проверки конкретного метода используйте `GET /models`.

### Проверки состояния

GET /live проверяет доступность HTTP-приложения.

GET /health проверяет готовность базы данных, основного
поискового пайплайна и индексов.

Если база и все индексы метода по умолчанию доступны, `GET /health`
возвращает `200`, иначе `503`. При рабочем BM25 и недоступном BGE
статус `/health` останется `200`, пока BM25 выбран по умолчанию.
`POST /forward` проверяет выбранный метод в запрошенном домене.

### Smoke-тест и сверка с CP3

Запускайте проверки на отдельной тестовой БД. Скрипт создаёт пользователей
и выполняет реальные запросы. Для повторного запуска используйте новые имена.

```bash
export SMOKE_PASSWORD="$(python3.12 -c 'import secrets; print(secrets.token_hex(24))')"
python3.12 scripts/smoke_cp4.py --mode ready --username smoke-ready
PYTHONPATH=src python3.12 scripts/smoke_cp4.py --compare-cp3 --username smoke-cp3
```

`ready` проверяет авторизацию, выдачу трёх методов, историю и статистику.
`--compare-cp3` дополнительно сверяет порядок `page_id` в top-10 с
[результатами CP3](reports/checkpoint-3-dl-retrieval/validation-baselines.json).
У BM25 и frozen BGE порядок страниц совпал с CP3 на всех 47 вопросах,
которые принимает API. Ещё шесть длиннее 2 000 символов, для них проверяется
ответ `422`. Через `SearchService` без ограничения HTTP совпали все 53 выдачи
каждого метода. Это проверка воспроизводимости поиска. Релевантность страниц
оценивается отдельно. Для Hybrid в CP4 используется RRF, а в
[основном эксперименте CP3](reports/checkpoint-3-dl-retrieval/hybrid/test-plan.json)
использовалась взвешенная сумма оценок страниц. Поэтому для Hybrid
[отдельный тест](tests/incident_copilot/test_retrieval_regression.py)
сверяет top-10 и оценки с расчётом RRF на одном вопросе из каждого домена.

Чтобы проверить отказ поиска и сохранность истории, в той же оболочке
пересоздайте контейнеры с сохранением тома PostgreSQL.

```bash
docker compose down
SEARCH_ENABLED=false docker compose up -d --wait --wait-timeout 120
python3.12 scripts/smoke_cp4.py --mode unavailable --username smoke-off
SEARCH_ENABLED=true docker compose up -d --wait --wait-timeout 120
python3.12 scripts/smoke_cp4.py --mode ready --username smoke-ready --login-only
```

В режиме `unavailable` база доступна, `/live` возвращает `200`,
`/health` и `/forward` — `503`. Ошибки учитываются в статистике.
`--login-only` проверяет сохранённые результаты без новых поисковых запросов.

### Локальная разработка

Для запуска API на хосте создайте `.env` по инструкции выше.
В нём должны быть `ALLOW_DEVELOPMENT_STORAGE=false` и `SEARCH_ENABLED=true`.
Остановите контейнер `api`, если он занимает порт 8000.

```bash
python3.12 -m venv .venv-cp4
source .venv-cp4/bin/activate
if [ "$(uname -s)" = Linux ]; then
    python -m pip install --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' requirements-retrieval.txt)"
fi
python -m pip install -r requirements-dev.txt -r requirements-retrieval.txt
python scripts/download_cp4_bge.py
export PYTHONPATH=src
export OMP_NUM_THREADS=4
python -m incident_copilot.infrastructure.retrieval.bge
CP4_TEST_BGE=1 python -m pytest -q tests/incident_copilot/test_retrieval_regression.py
docker compose up -d --wait db
python -m alembic upgrade head
python -m uvicorn incident_copilot.main:create_app --factory --host 127.0.0.1 --port 8000
```

Для разработки только с BM25 достаточно `requirements-dev.txt`.
В этом случае пропустите загрузку весов, подготовку матриц и проверку с `CP4_TEST_BGE=1`.

### Форматирование

```bash
python -m black \
    src/incident_copilot \
    tests/incident_copilot \
    scripts/create_cp4_env.py \
    scripts/download_cp4_bge.py \
    scripts/smoke_cp4.py
```

### Проверки качества

```bash
python -m black --check \
    src/incident_copilot \
    tests/incident_copilot \
    scripts/create_cp4_env.py \
    scripts/download_cp4_bge.py \
    scripts/smoke_cp4.py
```

```bash
python -m ruff check \
    src/incident_copilot \
    tests/incident_copilot \
    scripts/create_cp4_env.py \
    scripts/download_cp4_bge.py \
    scripts/smoke_cp4.py
```

```bash
python -m mypy src/incident_copilot
```

### Тестирование и покрытие

Используйте выделенный тестовый экземпляр PostgreSQL. Тесты пересоздают
базу `incident_copilot_test`. Если `.env` создан через `scripts/create_cp4_env.py`,
команды ниже используют локальный PostgreSQL из Compose. Переменная `DATABASE_URL`
нужна и в окружении процесса, иначе Pytest пропустит часть проверок `/forward`.

```bash
docker compose up -d --wait db
export DATABASE_URL="$(python -c 'from dotenv import dotenv_values; print(dotenv_values(".env")["DATABASE_URL"])')"
python -m pytest tests/incident_copilot \
    --cov=incident_copilot \
    --cov-branch \
    --cov-report=term-missing \
    --cov-report=html \
    --cov-report=xml \
    --cov-fail-under=90
```

Минимальный порог покрытия нового backend-пакета: 90%.

Исследовательские тесты запускаются отдельно с ML-зависимостями.

### CI/CD

GitHub Actions запускает Black, Ruff, Mypy и Pytest с порогом покрытия 90%.
После сборки Docker-образа workflow проверяет поиск с индексами и без них,
сверяет выдачу с CP3 и проверяет сохранность данных PostgreSQL
после пересоздания контейнеров.

При успешном push в main проверенный Docker-образ
публикуется в GitHub Container Registry с тегом cp4-dev
и тегом, содержащим SHA коммита.

### Остановка

```bash
docker compose down
```

Данные PostgreSQL сохраняются в Docker volume.

### Ограничения автономной версии

Режим `ALLOW_DEVELOPMENT_STORAGE=true` использует временную таблицу
`cp4_dev_users` для разработки и тестирования авторизации.
Для поиска, истории и статистики используйте основную БД.

Для публичного развертывания также необходимы HTTPS,
ограничение частоты запросов аутентификации и отдельная
проверка безопасности.

## База данных, история и статистика

Ответственный: Раушан Миннегулов.

Данные хранятся в PostgreSQL. Таблицы описаны через SQLAlchemy,
схема создается миграциями Alembic.

### Таблицы

| Таблица | Что хранит |
|---|---|
| users | Имя, хеш пароля, роль, дата регистрации |
| search_history | Вопрос пользователя, параметры поиска и найденные страницы |
| search_metrics | Длительность и статус каждого поиска, без пользователя и текста вопроса |

Замеры не связаны с пользователем, поэтому общая статистика
сохраняется после удаления личной истории.

### Запуск с основной базой

В [Docker Compose](#быстрый-запуск) основная база используется по умолчанию.
При [запуске API на хосте](#локальная-разработка) примените миграции
перед стартом приложения.

### Маршруты

| Метод | Маршрут | Доступ | Действие |
|---|---|---|---|
| GET | /history | JWT | Своя история, новые записи сверху |
| DELETE | /history | JWT | Удаление своей истории, возвращает число удаленных записей |
| GET | /stats | Public | Число вызовов, ошибки, среднее время и квантили p50, p90, p95, p99 |

Параметры GET /history: domain (раздел документации),
limit (от 1 до 100, по умолчанию 20) и offset (сколько записей пропустить).

Среднее время и квантили считаются только по успешным поискам.
Если замеров нет, счетчики равны нулю, а длительности равны null.

### Примеры запросов

Для полного сценария нужен зарегистрированный пользователь, готовый
поиск и основная БД. Получите токен и выполните поиск. Последний запрос
к `DELETE /history` удаляет всю историю текущего пользователя.

```bash
TOKEN=$(curl -s -X POST http://localhost:8000/auth/token \
    --data-urlencode "username=nursultan" \
    --data-urlencode "password=ExamplePassword123" \
    | python -c "import json, sys; print(json.load(sys.stdin)['access_token'])")

curl http://localhost:8000/models

curl -X POST http://localhost:8000/forward \
    -H "Authorization: Bearer $TOKEN" \
    -H "Content-Type: application/json" \
    -d '{"query":"How to normalize a colormap?","domain":"matplotlib","top_k":5}'

curl "http://localhost:8000/history?domain=matplotlib&limit=10" \
    -H "Authorization: Bearer $TOKEN"

curl -X DELETE http://localhost:8000/history \
    -H "Authorization: Bearer $TOKEN"

curl http://localhost:8000/stats
```

### Сохранение поиска

После проверки JWT, входных данных, пайплайна и домена `POST /forward`
проверяет наличие обоих хранилищ. При `ALLOW_DEVELOPMENT_STORAGE=true`
они отсутствуют, поэтому валидный запрос возвращает HTTP 503
с кодом `storage_unavailable` до запуска поиска.

`duration_ms` измеряется монотонным таймером от начала проверки
готовности пайплайна до формирования выдачи или ошибки поиска.
Время авторизации, валидации, записи в БД и передачи ответа по сети
исключено. Запросы, отклонённые с HTTP 401 или 422 до начала поиска,
в статистику не попадают. Один вызов `hybrid` даёт один замер.

При успехе сохраняются точная выдача, включая пустой список, и метрика
`success`. При ошибке поиска сохраняется только метрика `error`.
Если её запись тоже завершится ошибкой, клиент получит исходную ошибку поиска.

Адаптер сначала записывает историю, затем метрику. Репозитории выполняют
два отдельных коммита. Если второй завершится ошибкой, клиент получит
HTTP 503, а запись в истории уже будет доступна. Автоматического повтора
записи нет.

```python
search_id = resources.history.save(
    user_id=user.id,
    query=query,
    domain=domain,
    top_k=top_k,
    pipeline_id=pipeline_id,
    pipeline_version=pipeline_version,
    snapshot_id=snapshot_id,
    results=results,
)

resources.metrics.save(
    pipeline_id=pipeline_id,
    domain=domain,
    duration_ms=duration_ms,
    status="success",
)
```

### Изменение таблиц

После изменения моделей в infrastructure/database/models.py
нужно создать и применить новую миграцию:

```bash
alembic revision --autogenerate -m "describe the change"

alembic upgrade head
```

### Тесты

Для полного набора укажите в `DATABASE_URL` одноразовый экземпляр
PostgreSQL с правом создавать базы. Фикстура `db_client` пересоздаёт
`incident_copilot_test`. Тесты `/forward` создают отдельные базы
с уникальными именами, запускают в каждой `alembic upgrade head`
и `alembic check` и удаляют их после проверки.

```bash
python -m pytest tests/incident_copilot -q
```
