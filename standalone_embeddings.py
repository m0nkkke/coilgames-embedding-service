"""
Standalone скрипт для генерации embeddings - запускается вне Docker
Можно запустить на локальной машине или отдельном сервере
"""
import asyncio
import logging
import os
import sys
import re
from pathlib import Path
from typing import List, Optional
from datetime import datetime
import numpy as np
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from html import unescape

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('embeddings_generation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class StandaloneEmbeddingGenerator:
    """Автономный генератор векторных представлений"""
    
    def __init__(
        self,
        database_url: str,
        model_name: str = "paraphrase-multilingual-mpnet-base-v2",
        batch_size: int = 32,
        cache_dir: Optional[str] = None
    ):
        """
        Args:
            database_url: URL подключения к БД (например, postgresql+asyncpg://...)
            model_name: Название модели
            batch_size: Размер батча
            cache_dir: Директория для кэша модели (по умолчанию ~/.cache/huggingface)
        """
        self.model_name = model_name
        self.batch_size = batch_size
        
        # Устанавливаем кэш-директорию для моделей
        if cache_dir:
            os.environ['TRANSFORMERS_CACHE'] = cache_dir
            os.environ['HF_HOME'] = cache_dir
        
        # Инициализация модели
        logger.info(f"Загрузка модели {model_name}...")
        logger.info(f"Кэш директория: {os.environ.get('TRANSFORMERS_CACHE', 'default')}")
        
        self.model = SentenceTransformer(model_name)
        logger.info("Модель загружена успешно")
        
        # Настройка подключения к БД
        self.database_url = database_url
        self.engine = create_async_engine(
            database_url, 
            echo=False,
            pool_size=5,
            max_overflow=10
        )
        self.async_session = sessionmaker(
            self.engine, 
            class_=AsyncSession, 
            expire_on_commit=False
        )
    
    def clean_html(self, text: str) -> str:
        """
        Очищает текст от HTML тегов и лишних пробелов
        
        Args:
            text: Текст с HTML тегами
            
        Returns:
            Чистый текст
        """
        if not text:
            return ""
        
        # Убираем HTML теги
        text = re.sub(r'<[^>]+>', ' ', text)
        
        # Декодируем HTML entities (&nbsp;, &lt;, etc)
        text = unescape(text)
        
        # Убираем множественные пробелы и переносы строк
        text = re.sub(r'\s+', ' ', text)
        
        # Убираем пробелы в начале и конце
        text = text.strip()
        
        return text
    
    def prepare_text_for_embedding(self, game_data: dict) -> str:
        """
        Подготавливает текстовое представление игры для векторизации
        
        Args:
            game_data: Словарь с данными игры из БД
            
        Returns:
            Текстовое представление игры
        """
        parts = []
        
        # Название
        if game_data.get('title'):
            parts.append(f"Название: {game_data['title']}")
        
        # Полное описание (очищаем от HTML)
        if game_data.get('full_description'):
            clean_desc = self.clean_html(game_data['full_description'])
            if clean_desc:  # Добавляем только если после очистки что-то осталось
                parts.append(f"Описание: {clean_desc}")
        
        # Издательство
        if game_data.get('publisher'):
            parts.append(f"Издательство: {game_data['publisher']}")
        
        # Категории
        if game_data.get('categories'):
            parts.append(f"Категории: {game_data['categories']}")
        
        # Теги
        if game_data.get('tags'):
            parts.append(f"Теги: {game_data['tags']}")
        
        # Характеристики
        game_info = []
        if game_data.get('min_players') and game_data.get('max_players'):
            game_info.append(f"{game_data['min_players']}-{game_data['max_players']} игроков")
        elif game_data.get('min_players'):
            game_info.append(f"от {game_data['min_players']} игроков")
        
        if game_data.get('average_time_playing'):
            game_info.append(f"{game_data['average_time_playing']} минут")
        
        if game_data.get('difficulty_level'):
            levels = {1: "легкая", 2: "средняя", 3: "сложная", 4: "очень сложная", 5: "экспертная"}
            game_info.append(f"сложность: {levels.get(game_data['difficulty_level'], 'неизвестна')}")
        
        if game_data.get('is_for_kids'):
            game_info.append("для детей")
        
        if game_info:
            parts.append("Характеристики: " + ", ".join(game_info))
        
        return " | ".join(parts)
    
    async def fetch_games_data(
        self, 
        session: AsyncSession,
        only_missing: bool = True,
        limit: Optional[int] = None
    ) -> List[dict]:
        """
        Получает данные игр напрямую через SQL запрос
        Не требует импорта моделей из приложения
        
        Args:
            session: Сессия БД
            only_missing: Получить только игры без embeddings
            limit: Максимальное количество игр
            
        Returns:
            Список словарей с данными игр
        """
        base_cte = """
            WITH game_categories_agg AS (
                SELECT 
                    gc.game_id,
                    STRING_AGG(c.name, ', ') as categories
                FROM game_categories gc
                LEFT JOIN categories c ON gc.category_id = c.id
                GROUP BY gc.game_id
            ),
            game_tags_agg AS (
                SELECT 
                    gt.game_id,
                    STRING_AGG(t.name, ', ') as tags
                FROM game_tags gt
                LEFT JOIN tags t ON gt.tag_id = t.id
                GROUP BY gt.game_id
            )
            SELECT 
                g.id,
                g.title,
                g.full_description,
                g.short_description,
                g.publisher,
                g.min_players,
                g.max_players,
                g.average_time_playing,
                g.difficulty_level,
                g.is_for_kids,
                gca.categories,
                gta.tags
            FROM games g
            LEFT JOIN game_categories_agg gca ON g.id = gca.game_id
            LEFT JOIN game_tags_agg gta ON g.id = gta.game_id
        """

        if only_missing:
            sql = base_cte + """
                LEFT JOIN game_embeddings ge ON g.id = ge.game_id
                WHERE ge.game_id IS NULL
                ORDER BY g.id
            """
        else:
            sql = base_cte + "ORDER BY g.id"

        if limit:
            sql += f" LIMIT {limit}"

        result = await session.execute(text(sql))
        rows = result.fetchall()

        return [
            {
                'id':                   row[0],
                'title':                row[1],
                'full_description':     row[2],
                'short_description':    row[3],
                'publisher':            row[4],
                'min_players':          row[5],
                'max_players':          row[6],
                'average_time_playing': row[7],
                'difficulty_level':     row[8],
                'is_for_kids':          row[9],
                'categories':           row[10],
                'tags':                 row[11],
            }
            for row in rows
        ]
    
    async def save_embeddings(
        self,
        session: AsyncSession,
        game_ids: List[int],
        embeddings: np.ndarray,
        update_existing: bool = False
    ):
        """
        Сохраняет embeddings в БД одним батчевым запросом.
        """
        params = [
            {
                "game_id": gid,
                "embedding": str(emb.tolist()),
                "model_version": self.model_name,
            }
            for gid, emb in zip(game_ids, embeddings)
        ]

        if update_existing:
            query = text("""
                INSERT INTO game_embeddings (game_id, embedding, model_version, created_at, updated_at)
                VALUES (:game_id, :embedding, :model_version, NOW(), NOW())
                ON CONFLICT (game_id) DO UPDATE SET
                    embedding = EXCLUDED.embedding,
                    model_version = EXCLUDED.model_version,
                    updated_at = NOW()
            """)
        else:
            query = text("""
                INSERT INTO game_embeddings (game_id, embedding, model_version, created_at, updated_at)
                VALUES (:game_id, :embedding, :model_version, NOW(), NOW())
                ON CONFLICT (game_id) DO NOTHING
            """)

        await session.execute(query, params)  # один вызов на весь батч
    
    async def generate_and_save_embeddings(
        self,
        games_data: List[dict],
        session: AsyncSession,
        update_existing: bool = False
    ) -> int:
        """
        Генерирует и сохраняет embeddings
        
        Args:
            games_data: Список словарей с данными игр
            session: Сессия БД
            update_existing: Обновлять существующие embeddings
            
        Returns:
            Количество обработанных игр
        """
        if not games_data:
            logger.info("Нет игр для обработки")
            return 0
        
        processed = 0
        total = len(games_data)
        
        # Обрабатываем батчами
        for i in tqdm(range(0, total, self.batch_size), desc="Обработка батчей"):
            batch = games_data[i:i + self.batch_size]
            
            # Подготавливаем тексты
            texts = [self.prepare_text_for_embedding(game) for game in batch]
            game_ids = [game['id'] for game in batch]
            
            try:
                # Генерируем embeddings
                embeddings = self.model.encode(
                    texts,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                    batch_size=self.batch_size
                )
                
                # Сохраняем в БД
                await self.save_embeddings(
                    session,
                    game_ids,
                    embeddings,
                    update_existing
                )
                
                await session.commit()
                processed += len(batch)
                
            except Exception as e:
                logger.error(f"Ошибка при обработке батча {i}: {e}")
                await session.rollback()
                continue
        
        return processed
    
    async def process_all_games(
        self,
        limit: Optional[int] = None,
        update_existing: bool = False,
        only_missing: bool = True
    ):
        """
        Главная функция - обрабатывает все игры
        
        Args:
            limit: Максимальное количество игр
            update_existing: Обновлять существующие embeddings
            only_missing: Обрабатывать только игры без embeddings
        """
        async with self.async_session() as session:
            # Получаем данные игр
            logger.info("Загрузка данных игр из БД...")
            games_data = await self.fetch_games_data(
                session,
                only_missing=only_missing,
                limit=limit
            )
            
            if only_missing:
                logger.info(f"Найдено {len(games_data)} игр без embeddings")
            else:
                logger.info(f"Найдено {len(games_data)} игр")
            
            if not games_data:
                logger.info("Все игры уже обработаны")
                return
            
            # Генерируем и сохраняем embeddings
            logger.info("Начало генерации embeddings...")
            start_time = datetime.now()
            
            processed = await self.generate_and_save_embeddings(
                games_data,
                session,
                update_existing
            )
            
            elapsed = (datetime.now() - start_time).total_seconds()
            logger.info(f"Обработано игр: {processed}")
            logger.info(f"Затрачено времени: {elapsed:.2f} секунд")
            logger.info(f"Скорость: {processed/elapsed:.2f} игр/сек")
    
    async def close(self):
        """Закрывает подключение к БД"""
        await self.engine.dispose()


def load_config_from_env():
    """
    Загружает конфигурацию из переменных окружения
    
    Можно использовать .env файл с python-dotenv
    """
    from dotenv import load_dotenv
    load_dotenv()
    
    return {
        'database_url': os.getenv(
            'DATABASE_URL',
            'postgresql+asyncpg://user:password@localhost/dbname'
        ),
        'model_name': os.getenv('EMBEDDING_MODEL', 'paraphrase-multilingual-mpnet-base-v2'),
        'batch_size': int(os.getenv('BATCH_SIZE', '32')),
        'cache_dir': os.getenv('MODEL_CACHE_DIR', None)
    }


async def main():
    """Главная функция"""
    
    # Вариант 1: Из переменных окружения
    try:
        config = load_config_from_env()
        logger.info("Конфигурация загружена из .env файла")
    except:
        # Вариант 2: Прямая настройка
        config = {
            'database_url': 'postgresql+asyncpg://user:password@localhost:5432/dbname',
            'model_name': 'paraphrase-multilingual-mpnet-base-v2',
            'batch_size': 32,
            'cache_dir': None  # или '/path/to/cache'
        }
        logger.info("Используется прямая конфигурация")
    
    logger.info(f"Подключение к БД: {config['database_url'].split('@')[1] if '@' in config['database_url'] else 'N/A'}")
    logger.info(f"Модель: {config['model_name']}")
    logger.info(f"Размер батча: {config['batch_size']}")
    
    # Создаем генератор
    generator = StandaloneEmbeddingGenerator(**config)
    
    try:
        # Обрабатываем игры
        await generator.process_all_games(
            limit=None,  # None = все игры
            update_existing=True,  # True = обновить существующие
            only_missing=False  # True = только новые игры
        )
    except KeyboardInterrupt:
        logger.info("Прервано пользователем")
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}", exc_info=True)
    finally:
        await generator.close()
        logger.info("Завершение работы")


if __name__ == "__main__":
    # Проверяем наличие необходимых пакетов
    required_packages = ['sentence_transformers', 'sqlalchemy', 'asyncpg', 'tqdm']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Отсутствуют необходимые пакеты: {', '.join(missing_packages)}")
        print(f"Установите их: pip install {' '.join(missing_packages)}")
        sys.exit(1)
    
    # Запускаем
    asyncio.run(main())