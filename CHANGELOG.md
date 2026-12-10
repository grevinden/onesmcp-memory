# История изменений

## 0.1.1 — 2026-12-10

Постоянный запуск на Windows.

- `python -m onesmcp_memory.winservice install` ставит службу `onesmcp-memory`
  с автозапуском и перезапуском дочернего процесса после аварии;
- настройки — в `%PROGRAMDATA%\onesmcp-memory\service.json`, база — в
  ProgramData (служба работает под LocalSystem), журнал — `memory.log` с
  ротацией на 5 МБ;
- `ensure_python_service()` кладёт `pythonservice.exe` в корень окружения:
  без этой копии SCM не запускает службу (ошибка 1053);
- `pywin32` объявлен зависимостью для Windows.

## 0.1.0 — 2026-12-10

Первая версия службы памяти уроков агента.

- урок из полей «заголовок, ситуация, действие, результат, вывод» плюс метки и
  источник; повторный точный дубль не создаётся;
- хранение в SQLite: dense — float32, sparse — JSON, ColBERT — float16-матрица;
- расчёт представлений — у службы `onesmcp-embeddings` через
  `POST /encode_colbert`; память сама векторы не считает;
- поиск гибридный: dense + sparse через RRF, затем late interaction ColBERT по
  верхушке, затем переранжирование через `POST /rerank`;
- честная деградация: `mode` перечисляет реально работавшие этапы, `degraded`
  называет причины пропусков; клиент различает строение звена и откатывается на
  `/encode_hybrid` и `/encode` только явно;
- MCP-инструменты: `memory_add_lesson`, `memory_search`, `memory_get_lesson`,
  `memory_update_lesson`, `memory_delete_lesson`, `memory_list_lessons`,
  `memory_stats`; `GET /health`;
- обновление урока пересчитывает все представления, дата создания сохраняется.
