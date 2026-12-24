# 🔎 Incident Copilot

### RAG-система для технической поддержки и расследования инцидентов

> Годовой проект по теме **«RAG-система / дообучение LLM под домен»**

[Запуск CP4](#быстрый-запуск) · [Проверка API](#проверка-api)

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

На 50 вопросах по Matplotlib сравнили ответы Qwen3-8B без документации, с BM25, BGE, Hybrid и с заранее подобранными фрагментами (oracle). С oracle доля решений, прошедших проверки кода, выросла с 18,4% до 30,4%. Для автоматических методов поиска прирост на этой выборке статистически не подтверждён. [Методика и результаты](rag-answer-generation/) · [Ноутбук](rag-answer-generation/RAG.ipynb)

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

Сервис CP4 на FastAPI ищет страницы в документации Matplotlib, Blender и QGIS.
`POST /forward` возвращает ранжированный список страниц с фрагментами текста.
Генерация ответов и проверка кода относятся к [экспериментам CP3](rag-answer-generation/README.md).

### Вклад команды в CP4

- Нурсултан Кужагалиев реализовал каркас FastAPI, регистрацию, JWT, служебные маршруты, первоначальный Docker Compose и CI/CD.
- Раушан Миннегулов разработал схему PostgreSQL, миграции Alembic, хранилище пользователей, историю, статистику и тесты БД.
- Александр Крейденко подключил корпуса, BM25 и frozen BGE, подготовку и кеширование индексов, обновил Docker-сборку и автоматический запуск миграций.
- Никита Тарасевич реализовал реестр пайплайнов, Hybrid RRF, API поиска и запись результатов. В финальных доработках внедрил сессии через Depends, атомарную запись, типизированные ответы, описание модели и документацию API.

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

Для первой сборки нужен доступ к сети. Docker загружает зависимости и
веса BGE, проверяет SHA-256 и строит индексы BGE на CPU.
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

| Метод | Маршрут | Доступ | Результат |
|---|---|---|---|
| POST | `/auth/register` | Публичный | Создает пользователя и возвращает ID, имя и роль |
| POST | `/auth/token` | Публичный | Выдает JWT по имени и паролю |
| GET | `/info` | Публичный | Описывает задачу, модель и методы поиска |
| GET | `/live` | Публичный | Проверяет доступность HTTP-приложения |
| GET | `/health` | Публичный | Проверяет базу, основной пайплайн и индексы |
| GET | `/models` | Публичный | Перечисляет пайплайны, домены и готовность |
| POST | `/forward` | JWT | Возвращает ранжированные страницы и сохраняет поиск |
| GET | `/history` | JWT | Возвращает историю текущего пользователя |
| DELETE | `/history` | JWT | Удаляет историю текущего пользователя и возвращает число записей |
| GET | `/stats` | Публичный | Возвращает общие счетчики и время успешных поисков |

### Проверка API

После [быстрого запуска](#быстрый-запуск) выполните команды в одной
оболочке Bash. Каждый запуск создает отдельного пользователя со случайным
паролем. Удаление истории в конце касается только этого пользователя.

```bash
set -euo pipefail
API=http://127.0.0.1:8000
USER_NAME="demo-$(python3.12 -c 'import secrets; print(secrets.token_hex(6))')"
PASSWORD="$(python3.12 -c 'import secrets; print(secrets.token_hex(16))')"

curl -fsS "$API/health" | python3.12 -m json.tool
curl -fsS "$API/auth/register" \
    -H "Content-Type: application/json" \
    -d "{\"username\":\"$USER_NAME\",\"password\":\"$PASSWORD\"}" | python3.12 -m json.tool

TOKEN=$(curl -fsS "$API/auth/token" \
    --data-urlencode "username=$USER_NAME" \
    --data-urlencode "password=$PASSWORD" \
    | python3.12 -c 'import json, sys; print(json.load(sys.stdin)["access_token"])')

curl -fsS "$API/models" | python3.12 -m json.tool
curl -fsS "$API/forward" \
    -H "Authorization: Bearer $TOKEN" \
    -H "Content-Type: application/json" \
    -d '{"query":"How to normalize a colormap?","domain":"matplotlib","pipeline_id":"hybrid","top_k":1}' \
    | python3.12 -m json.tool

curl -fsS "$API/history?domain=matplotlib&limit=10" \
    -H "Authorization: Bearer $TOKEN" | python3.12 -m json.tool
curl -fsS -X DELETE "$API/history" \
    -H "Authorization: Bearer $TOKEN" | python3.12 -m json.tool
curl -fsS "$API/stats" | python3.12 -m json.tool
unset TOKEN PASSWORD
```

В [Swagger UI](http://127.0.0.1:8000/docs) откройте `POST /auth/register`,
нажмите **Try it out**, задайте имя и пароль и выполните запрос.
После ответа 201 нажмите **Authorize**, введите те же данные в форму
OAuth2 password и подтвердите вход. Swagger отправит форму на
`POST /auth/token` и добавит заголовок `Authorization: Bearer` с JWT
к защищенным операциям. Для ручного вызова `/auth/token` используйте
`application/x-www-form-urlencoded`.

Пример ответа `POST /forward` из локального запуска с Hybrid и `top_k=1`.

```json
{
  "query": "How to normalize a colormap?",
  "domain": "matplotlib",
  "top_k": 1,
  "pipeline_id": "hybrid",
  "pipeline_version": "1",
  "snapshot_id": "565cb6c0c34686bbfea7d017ccd8a0863c695a53",
  "results": [
    {
      "page_id": "matplotlib:users/explain/colors/colormapnorms",
      "score": 0.03252247488101534,
      "rank": 1,
      "title": "Colormap normalization",
      "url": "https://matplotlib.org/3.10.7/users/explain/colors/colormapnorms.html",
      "snippet": "matplotlib.colors.Normalize() . Artists that map data to color pass the arguments vmin and vmax to construct a matplotlib.colors.Normalize() instance, then call it: >>> import matplotlib as mpl >>> norm = mpl . colors . Normalize ( vmin =- 1 , vmax = 1 ) >>> norm ( 0 ) 0.5 However, there are sometimes cases where it is useful to map data to colormaps in a non-linear fashion."
    }
  ]
}
```

### Поиск по документации

Пайплайны описаны в [search_pipelines.json](src/incident_copilot/search_pipelines.json).
При запуске сервис загружает конфигурацию из пакета. `GET /models`
показывает ID, версию, описание, домены и готовность каждого
пайплайна во всех заявленных доменах. `GET /info` возвращает общий список доменов,
метод по умолчанию, сведения о модели BGE и готовность каждого пайплайна.

Доступны `matplotlib`, `blender` и `qgis`. По умолчанию используется
`hybrid`. Для лексического поиска укажите `bm25`, для семантического `bge`.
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

Если при старте веса недоступны, явно выбранный `bm25` продолжает работать
при готовом индексе. Запросы к `bge` и `hybrid` возвращают `503`.
Для проверки конкретного метода используйте `GET /models`.

### Проверки состояния

GET /live проверяет доступность HTTP-приложения.

GET /health проверяет готовность базы данных, основного
поискового пайплайна и индексов.

Если база и все индексы метода по умолчанию доступны, `GET /health`
возвращает `200`, иначе `503`. При рабочем BM25 и недоступном BGE
статус `/health` будет `503`, поскольку Hybrid требует оба компонента.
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

Для разработки только с явно выбранным `bm25` достаточно `requirements-dev.txt`.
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

Укажите в `DATABASE_URL` адрес отдельного одноразового PostgreSQL с правом
создавать базы. Фикстура `db_client` пересоздает `incident_copilot_test`
на этом сервере. Тесты `/forward` создают базы с уникальными именами и
проверяют миграции через `alembic upgrade head` и `alembic check`.

```bash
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

### История и статистика

Параметры GET /history: domain (раздел документации),
limit (от 1 до 100, по умолчанию 20) и offset (сколько записей пропустить).

Для новых записей `GET /history` возвращает страницы в том же формате,
что и `POST /forward`. В старых записях могут отсутствовать `page_id`,
`score` и другие поля страницы. Сервис возвращает только сохраненные
поля и сохраняет явные значения `null`.

Счетчик `total` равен сумме `success` и `errors`. Среднее время и квантили
p50, p90, p95 и p99 рассчитываются по успешным поискам. PostgreSQL использует
`percentile_cont` с линейной интерполяцией. До первого успешного поиска
все значения в `duration_ms` равны `null`.

### Сохранение поиска

После проверки JWT, входных данных, пайплайна и домена `POST /forward`
проверяет наличие обоих хранилищ. При `ALLOW_DEVELOPMENT_STORAGE=true`
они отсутствуют, поэтому валидный запрос возвращает HTTP 503
с кодом `storage_unavailable` до запуска поиска.

`duration_ms` измеряется монотонным таймером от начала проверки
готовности пайплайна до формирования выдачи или ошибки поиска.
Время авторизации, валидации, записи в БД и передачи ответа по сети
исключено. Запросы, отклоненные с HTTP 401 или 422 до начала поиска,
в статистику не попадают. Один вызов `hybrid` дает один замер.

При успехе сохраняются точная выдача, включая пустой список, и метрика
`success`. При ошибке поиска сохраняется только метрика `error`.
Если ее запись тоже завершится ошибкой, клиент получит исходную ошибку поиска.

При успешном поиске `SearchRecords.save_success` записывает историю и
метрику в одной транзакции. Сервис подтверждает транзакцию до ответа
HTTP 200. При ошибке любой вставки PostgreSQL откатывает обе записи,
а клиент получает HTTP 503 с кодом `storage_unavailable`.

Если связь с БД прерывается во время подтверждения транзакции, результат
записи может остаться неизвестным. Сервис не повторяет запись автоматически.

### Изменение таблиц

После изменения моделей в infrastructure/database/models.py
нужно создать и применить новую миграцию:

```bash
alembic revision --autogenerate -m "describe the change"

alembic upgrade head
```
