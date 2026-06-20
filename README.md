# Запуск векторизации вне Docker

Полное руководство по запуску генерации embeddings на локальной машине или отдельном сервере без использования Docker-контейнера.

## 🎯 Зачем это нужно?

Запуск векторизации вне Docker имеет несколько преимуществ:

1. **Производительность**: Прямой доступ к GPU (если есть)
2. **Удобство**: Не нужно пересобирать Docker образ
3. **Гибкость**: Легко менять параметры и модели
4. **Разделение ресурсов**: Тяжелая векторизация не нагружает основное приложение
5. **CI/CD**: Можно запускать как отдельную задачу

## 📋 Варианты запуска

### Вариант 1: Standalone скрипт (рекомендуется)

**Преимущества:**
- ✅ Не требует импорта моделей из приложения
- ✅ Работает с любой БД через SQL
- ✅ Можно запускать где угодно
- ✅ Полная изоляция от основного кода

**Файлы:**
- `standalone_embeddings.py` - основной скрипт
- `.env.example` - пример конфигурации
- `run_embeddings.sh` - bash скрипт для удобного запуска

### Вариант 2: Импорт моделей из приложения

**Преимущества:**
- ✅ Использует существующие модели
- ✅ Единая бизнес-логика

**Недостатки:**
- ❌ Требует доступа к коду приложения
- ❌ Зависимость от структуры проекта

**Файл:**
- `generate_embeddings.py` - оригинальный скрипт

## 🚀 Быстрый старт: Standalone вариант

### Шаг 1: Установка зависимостей

```bash
# Создайте виртуальное окружение
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# или
venv\Scripts\activate  # Windows

# Установите пакеты
pip install sentence-transformers sqlalchemy asyncpg tqdm python-dotenv pgvector
```

### Шаг 2: Настройка конфигурации

```bash
# Скопируйте пример конфигурации
cp .env.example .env

# Отредактируйте .env
nano .env  # или любой редактор
```

**Пример .env:**

```bash
# База данных в Docker на localhost
DATABASE_URL=postgresql+asyncpg://postgres:yourpassword@localhost:5432/games_db

# Или база на удаленном сервере
# DATABASE_URL=postgresql+asyncpg://user:pass@db.example.com:5432/dbname

# Настройки
EMBEDDING_MODEL=all-MiniLM-L6-v2
BATCH_SIZE=32
```

### Шаг 3: Запуск

**Способ A: Через bash скрипт (Linux/Mac)**

```bash
# Сделайте скрипт исполняемым
chmod +x run_embeddings.sh

# Запустите
./run_embeddings.sh

# С опциями
./run_embeddings.sh --limit 100          # Только 100 игр
./run_embeddings.sh --update-existing    # Обновить существующие
./run_embeddings.sh --all --limit 50     # Первые 50 игр (все)
```

**Способ B: Напрямую через Python**

```bash
python standalone_embeddings.py
```

## 🔧 Детальная настройка

### Конфигурация через .env

```bash
# === Подключение к БД ===

# Локальный Docker
DATABASE_URL=postgresql+asyncpg://postgres:password@localhost:5432/dbname

# Docker с custom портом
DATABASE_URL=postgresql+asyncpg://postgres:password@localhost:5433/dbname

# Удаленный сервер
DATABASE_URL=postgresql+asyncpg://user:pass@remote.server.com:5432/dbname

# PostgreSQL в облаке (AWS RDS, Digital Ocean и т.д.)
DATABASE_URL=postgresql+asyncpg://user:pass@db.region.provider.com:5432/dbname

# === Настройки модели ===

# Модель (можно использовать другие модели с HuggingFace)
EMBEDDING_MODEL=all-MiniLM-L6-v2
# EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2  # лучше для русского

# Размер батча (зависит от доступной RAM)
BATCH_SIZE=32  # стандарт
# BATCH_SIZE=8   # если мало RAM
# BATCH_SIZE=64  # если много RAM

# === Кэш моделей ===

# По умолчанию модели сохраняются в ~/.cache/huggingface
# Можно указать свою директорию:
# MODEL_CACHE_DIR=/path/to/models/cache
```

### Конфигурация напрямую в скрипте

Если не хотите использовать .env, измените в `standalone_embeddings.py`:

```python
# В функции main() замените:
config = {
    'database_url': 'postgresql+asyncpg://user:password@localhost:5432/dbname',
    'model_name': 'all-MiniLM-L6-v2',
    'batch_size': 32,
    'cache_dir': None  # или '/path/to/cache'
}
```

## 💡 Практические сценарии

### Сценарий 1: Первоначальная векторизация

```bash
# Векторизовать все игры без embeddings
./run_embeddings.sh

# Или только первые 100 для тестирования
./run_embeddings.sh --limit 100
```

### Сценарий 2: Обновление после изменений

```bash
# Только новые игры
./run_embeddings.sh

# Или принудительно обновить все
./run_embeddings.sh --update-existing --all
```

### Сценарий 3: Запуск на выделенном сервере

```bash
# На сервере с GPU
ssh your-server
cd /path/to/scripts
source venv/bin/activate
./run_embeddings.sh

# Или в фоне с логированием
nohup ./run_embeddings.sh > embeddings.log 2>&1 &

# Следить за прогрессом
tail -f embeddings.log
```

### Сценарий 4: Регулярное обновление через cron

```bash
# Редактируем crontab
crontab -e

# Добавляем задачу (каждый день в 3:00)
0 3 * * * cd /path/to/scripts && /path/to/venv/bin/python standalone_embeddings.py >> /var/log/embeddings.log 2>&1
```

### Сценарий 5: GitHub Actions / CI/CD

```yaml
name: Update Embeddings

on:
  schedule:
    - cron: '0 3 * * *'  # Каждый день в 3:00
  workflow_dispatch:  # Ручной запуск

jobs:
  update-embeddings:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.10'
    
    - name: Install dependencies
      run: |
        pip install sentence-transformers sqlalchemy asyncpg tqdm python-dotenv pgvector
    
    - name: Run embeddings generation
      env:
        DATABASE_URL: ${{ secrets.DATABASE_URL }}
      run: |
        python standalone_embeddings.py
```

## 🔍 Мониторинг и отладка

### Проверка логов

```bash
# Логи сохраняются в embeddings_generation.log
tail -f embeddings_generation.log

# Поиск ошибок
grep ERROR embeddings_generation.log

# Статистика обработки
grep "Обработано игр" embeddings_generation.log
```

### Проверка состояния БД

```bash
# Подключитесь к БД
psql -h localhost -U postgres -d games_db

# Проверьте статистику
SELECT 
    (SELECT COUNT(*) FROM games) as total_games,
    (SELECT COUNT(*) FROM game_embeddings) as with_embeddings,
    (SELECT COUNT(*) FROM games WHERE id NOT IN (SELECT game_id FROM game_embeddings)) as missing;

# Проверьте последние обновления
SELECT game_id, model_version, updated_at 
FROM game_embeddings 
ORDER BY updated_at DESC 
LIMIT 10;
```

### Тестирование подключения

```python
# test_connection.py
import asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy import text
import os
from dotenv import load_dotenv

async def test():
    load_dotenv()
    engine = create_async_engine(os.getenv('DATABASE_URL'))
    
    async with engine.connect() as conn:
        result = await conn.execute(text("SELECT COUNT(*) FROM games"))
        count = result.scalar()
        print(f"✓ Подключение успешно. Игр в БД: {count}")
    
    await engine.dispose()

asyncio.run(test())
```

```bash
python test_connection.py
```

## ⚡ Оптимизация производительности

### 1. Использование GPU

Если у вас есть NVIDIA GPU:

```bash
# Установите CUDA версию PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Проверьте доступность GPU
python -c "import torch; print(torch.cuda.is_available())"
```

Модель автоматически использует GPU если он доступен.

### 2. Настройка размера батча

```bash
# Для слабых машин (4-8 GB RAM)
BATCH_SIZE=8

# Для средних машин (8-16 GB RAM)
BATCH_SIZE=32

# Для мощных машин (16+ GB RAM)
BATCH_SIZE=64

# С GPU (любой размер RAM)
BATCH_SIZE=128
```

### 3. Параллельная обработка

Для очень больших датасетов можно запустить несколько процессов:

```bash
# Процесс 1: игры 1-1000
python -c "
import asyncio
from standalone_embeddings import StandaloneEmbeddingGenerator, load_config_from_env

async def main():
    gen = StandaloneEmbeddingGenerator(**load_config_from_env())
    # Модифицируйте SQL запрос для диапазона ID
    await gen.process_all_games(limit=1000)
    await gen.close()

asyncio.run(main())
" &

# Процесс 2: игры 1001-2000
# ... и так далее
```

### 4. Кэширование моделей

```bash
# Предзагрузите модель в кэш
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Укажите кэш директорию
export MODEL_CACHE_DIR=/fast/ssd/cache
```

## 🐛 Troubleshooting

### Проблема: "Could not connect to database"

**Решение:**
1. Проверьте доступность БД: `psql -h localhost -U postgres`
2. Если база в Docker, проверьте проброс портов: `docker ps`
3. Проверьте firewall: `sudo ufw status`
4. Проверьте DATABASE_URL в .env

### Проблема: "Out of memory"

**Решение:**
1. Уменьшите BATCH_SIZE в .env
2. Закройте другие приложения
3. Используйте swap: `sudo swapon -a`

### Проблема: Медленная генерация

**Решение:**
1. Проверьте использование GPU: `nvidia-smi` (если есть)
2. Увеличьте BATCH_SIZE если есть свободная RAM
3. Проверьте сетевую задержку до БД: `ping your-db-host`

### Проблема: "Model not found"

**Решение:**
1. Проверьте интернет-соединение
2. Очистите кэш: `rm -rf ~/.cache/huggingface`
3. Попробуйте другую модель в .env

### Проблема: SSL ошибки при подключении к БД

**Решение:**
```bash
# Добавьте в DATABASE_URL
DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/db?ssl=disable

# Или для облачных БД
DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/db?ssl=require
```

## 📊 Сравнение вариантов

| Характеристика | Standalone | С импортом моделей | В Docker |
|----------------|------------|-------------------|----------|
| Скорость настройки | ⭐⭐⭐ | ⭐⭐ | ⭐ |
| Гибкость | ⭐⭐⭐ | ⭐⭐ | ⭐ |
| Производительность | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ |
| Доступ к GPU | ⭐⭐⭐ | ⭐⭐⭐ | ⭐ |
| Изоляция | ⭐⭐⭐ | ⭐ | ⭐⭐⭐ |
| Простота CI/CD | ⭐⭐⭐ | ⭐⭐ | ⭐⭐ |

## 🎓 Рекомендации

**Для разработки:**
- Используйте standalone скрипт
- Запускайте локально с --limit 100 для тестов

**Для production:**
- Настройте автоматический запуск через cron или CI/CD
- Используйте выделенный сервер с GPU
- Логируйте все операции
- Мониторьте покрытие embeddings

**Для больших датасетов (10k+ игр):**
- Используйте GPU
- BATCH_SIZE=64 или больше
- Запускайте ночью когда база не нагружена
- Рассмотрите инкрементальное обновление

## 📚 Дополнительные материалы

- **README.md** - Полная документация по pgvector
- **validate_embeddings.py** - Скрипт для проверки качества
- **game_search_service.py** - Примеры использования в API

---

**Вопросы?** Проверьте логи и README.md для деталей.
