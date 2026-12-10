# onesmcp-memory

MCP-служба памяти уроков агента. Хранит уроки в SQLite рядом с агентом и не
считает векторы сама: dense, sparse и ColBERT берёт у службы
`onesmcp-embeddings` (`POST /encode_colbert`), верхушку переранжирует её же
`POST /rerank`.

Зачем отдельная служба: вычислитель — общий и stateless, его можно держать на
машине с GPU, а память — это состояние. Ей нужны свои резервные копии, миграции
и права, и жить она должна рядом с агентом, а не внутри вычислителя.

## Что умеет

- урок из пяти полей: заголовок, ситуация, действие, результат, вывод, плюс
  метки и источник;
- поиск по смыслу: dense + sparse + ColBERT, объединение через RRF,
  переранжирование верхушки;
- честная деградация: если звено расчёта старое и не умеет ColBERT, в ответе
  поиска есть `mode` и `degraded` — подмены и молчания нет;
- точный дубль не создаётся: повторный `memory_add_lesson` возвращает
  `duplicate: true` и существующий id;
- обновление урока пересчитывает все представления.

## Установка и запуск

```bash
uv sync
uv run onesmcp-memory
```

Служба слушает `http://127.0.0.1:49510/mcp` (streamable HTTP) и отдаёт
`GET /health`.

## Запуск в Docker

Образ публикуется в GHCR: `ghcr.io/grevinden/onesmcp-memory`. Внутри — Python
3.12 и SQLite, без моделей и CUDA; векторы по-прежнему считает
`onesmcp-embeddings`.

```bash
docker run -d --name onesmcp-memory \
  -p 127.0.0.1:49510:49510 \
  -v memory-data:/data \
  -e ONESMCP_MEMORY_EMBEDDINGS_URL=http://onesmcp-embeddings:60174 \
  ghcr.io/grevinden/onesmcp-memory:0.2.0
```

Или через `docker-compose.yml` из репозитория:

```bash
docker compose up -d
```

Что важно:

- база лежит в томе `/data` (`/data/memory.db`), том должен быть локальным
  диском: SQLite на NFS/SMB не поддерживается;
- контейнер работает под uid `10001`, поэтому именованный том получает права
  из образа, а для bind-mount каталог нужно отдать этому пользователю:
  `mkdir -p /srv/memory && chown 10001:10001 /srv/memory`;
- адрес вычислителя задаётся `ONESMCP_MEMORY_EMBEDDINGS_URL`: имя контейнера в
  общей docker-сети, `http://host.docker.internal:60174` для службы на хосте
  или обычный IP;
- порт публикуется на `127.0.0.1`, пока агент на той же машине. Для удалённого
  агента откройте `49510:49510` и закройте его файрволом или обратным прокси;
- `/health` — единственная проверка живости; недоступность вычислителя на неё
  не влияет, об этом честно сообщает `degraded` в ответе поиска.

Живая проверка образа (нужен Docker; вычислитель не требуется):

```bash
uv run python scripts/verify_container.py --image ghcr.io/grevinden/onesmcp-memory:0.2.0
```

Скрипт поднимает контейнер, ждёт `/health`, подключается MCP-клиентом, проверяет
семь инструментов, непривилегированного пользователя и появление базы в томе.

## Подключение к агенту

В `opencode.json` (или другом MCP-клиенте) — как удалённый сервер:

```json
{
  "mcp": {
    "onesmcp-memory": {
      "type": "remote",
      "url": "http://127.0.0.1:49510/mcp"
    }
  }
}
```

## Постоянный запуск на Windows

Служба ставится из каталога проекта (нужны права администратора):

```bash
uv sync
.venv\Scripts\python.exe -m onesmcp_memory.winservice install ^
  --embeddings-url http://127.0.0.1:60174
```

По умолчанию база — `%PROGRAMDATA%\onesmcp-memory\memory.db`, журнал —
`%PROGRAMDATA%\onesmcp-memory\memory.log`, порт — `49510`. Настройки лежат в
`%PROGRAMDATA%\onesmcp-memory\service.json`; меняются флагами `install`
(например `--colbert-max-tokens 128`) и переустановкой службы.

Управление:

```powershell
Restart-Service onesmcp-memory
Get-Service onesmcp-memory
.venv\Scripts\python.exe -m onesmcp_memory.winservice remove
```

Повторный `install` с другими флагами перенастраивает уже установленную службу:
конфиг перезаписывается, служба перезапускается. Отдельный `remove` перед этим
не нужен.

Служба работает под LocalSystem, поэтому её база и журнал — в ProgramData, а не
в профиле пользователя. Дочерний процесс перезапускается через 5 секунд после
аварийного завершения.

## Инструменты

| Инструмент | Что делает |
| --- | --- |
| `memory_add_lesson` | Сохранить урок; обязательны `title` и `lesson` |
| `memory_search` | Найти уроки по смыслу; `limit`, `tags` |
| `memory_get_lesson` | Показать урок по id |
| `memory_update_lesson` | Исправить переданные поля и пересчитать векторы |
| `memory_delete_lesson` | Удалить урок |
| `memory_list_lessons` | Последние уроки; `limit`, `offset`, `tags` |
| `memory_stats` | Сколько уроков, какие представления, размер базы |

Ответ `memory_search`:

```json
{
  "query": "ошибка проведения документа",
  "mode": "dense+sparse+colbert+rerank",
  "degraded": [],
  "total_lessons": 12,
  "candidates": 12,
  "results": [
    {
      "id": 3,
      "title": "Ошибка проведения документа",
      "lesson": "Проверять заполнение склада до проведения",
      "scores": {"dense": 0.67, "sparse": 4.2, "colbert": 5.04, "rrf": 0.048, "rerank": 0.93},
      "ranks": {"dense": 1, "sparse": 1, "colbert": 1}
    }
  ]
}
```

`mode` перечисляет то, что реально работало; `degraded` — причины, по которым
чего-то не было. Пустой `degraded` означает полный набор.

## Настройки

Префикс окружения — `ONESMCP_MEMORY_`.

| Переменная | По умолчанию | Смысл |
| --- | --- | --- |
| `DB_PATH` | `%APPDATA%\onesmcp-memory\memory.db` (Linux: `~/.local/share/onesmcp-memory/memory.db`; в контейнере `/data/memory.db`) | файл SQLite |
| `EMBEDDINGS_URL` | `http://127.0.0.1:60174` | служба расчёта |
| `HOST` / `PORT` | `127.0.0.1` / `49510` | адрес MCP |
| `COLBERT_MAX_TOKENS` | `256` | длина входа мультивектора при записи |
| `CANDIDATE_LIMIT` | `200` | сколько кандидатов после dense+sparse |
| `COLBERT_LIMIT` | `100` | сколько из них проверять late interaction |
| `RERANK_LIMIT` | `30` | сколько отдать реранкеру |
| `RRF_K` | `60` | сглаживание RRF |
| `EMBEDDINGS_TIMEOUT` / `RERANK_TIMEOUT` | `180` | таймауты, секунды |
| `CAPABILITIES_TTL` | `300` | как часто перепроверять наличие ColBERT |

## Хранение

Dense — float32 (1024 значения), sparse — JSON с индексами и весами, ColBERT —
float16-матрица «токены × 1024». ColBERT на запись усечён до
`COLBERT_MAX_TOKENS`: для пассажа этого хватает, а хранение растёт линейно от
длины. Векторы лежат в той же строке, что и текст, поэтому урок и его
представления не расходятся.

## Проверка

```bash
uv run pytest
uv run python scripts/verify_memory.py --url http://127.0.0.1:60175
uv run python scripts/verify_mcp.py --url http://127.0.0.1:49510/mcp
```

Первый скрипт проверяет смысловую часть против живой службы расчёта: уроки,
перефразы, вклад dense/sparse/ColBERT и переранжирование. Второй подключается
к запущенной памяти как настоящий MCP-клиент.

## Ограничения

- Служба рассчитана на одну базу и одного писателя. Несколько процессов на
  одном файле SQLite технически возможны, но кэш поиска у каждого свой.
- Смена модели расчёта требует переиндексации: служба не проверяет, что
  сохранённые векторы посчитаны той же моделью, что отвечает сейчас.
- ColBERT занимает около `2 КБ × токенов` на урок: при пределе 256 токенов это
  примерно 0,5 МБ на урок. Для тысяч уроков это гигабайты — следите за размером
  базы и при необходимости уменьшайте `COLBERT_MAX_TOKENS`.
- ColBERT недоступен, если звено расчёта старше 0.1.14 или это родная
  `mcp_embeddings`. Поиск тогда работает без late interaction и сообщает об
  этом в `degraded`.
