"""
Микросервис для векторизации текстов
Используется для преобразования поисковых запросов в векторы
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from typing import List, Optional
import logging
import time

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Создаем FastAPI приложение
app = FastAPI(
    title="Embedding Service",
    description="Микросервис для векторизации текстов игр",
    version="1.0.0"
)

# Загружаем модель при старте
MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"
logger.info(f"Загрузка модели {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME)
logger.info("Модель загружена успешно")


# Pydantic модели для валидации
class VectorizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Текст для векторизации")
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "кооперативный квест с загадками"
            }
        }


class VectorizeBatchRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1, max_items=100, description="Список текстов")
    
    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "стратегическая игра",
                    "семейная настолка",
                    "детский квест"
                ]
            }
        }


class VectorizeResponse(BaseModel):
    embedding: List[float] = Field(..., description="Вектор размерности 768")
    dimension: int = Field(..., description="Размерность вектора")
    model: str = Field(..., description="Используемая модель")
    processing_time: float = Field(..., description="Время обработки в секундах")


class VectorizeBatchResponse(BaseModel):
    embeddings: List[List[float]] = Field(..., description="Список векторов")
    dimension: int = Field(..., description="Размерность векторов")
    model: str = Field(..., description="Используемая модель")
    count: int = Field(..., description="Количество векторизованных текстов")
    processing_time: float = Field(..., description="Время обработки в секундах")


class HealthResponse(BaseModel):
    status: str
    model: str
    dimension: int


@app.get("/", response_model=dict)
async def root():
    """Корневой эндпоинт"""
    return {
        "service": "Embedding Service",
        "version": "1.0.0",
        "model": MODEL_NAME,
        "dimension": 768,
        "endpoints": {
            "vectorize": "/vectorize - Векторизация одного текста",
            "vectorize_batch": "/vectorize-batch - Векторизация нескольких текстов",
            "health": "/health - Проверка здоровья сервиса"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Проверка работоспособности сервиса"""
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "dimension": 768
    }


@app.post("/vectorize", response_model=VectorizeResponse)
async def vectorize_text(request: VectorizeRequest):
    """
    Векторизует один текст
    
    Args:
        request: Запрос с текстом для векторизации
        
    Returns:
        Вектор (список из 768 чисел)
    """
    try:
        start_time = time.time()
        
        # Векторизуем текст
        embedding = model.encode(
            request.text,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        
        processing_time = time.time() - start_time
        
        logger.info(f"Векторизован текст: '{request.text[:50]}...' за {processing_time:.4f}с")
        
        return VectorizeResponse(
            embedding=embedding.tolist(),
            dimension=len(embedding),
            model=MODEL_NAME,
            processing_time=processing_time
        )
    
    except Exception as e:
        logger.error(f"Ошибка при векторизации: {e}")
        raise HTTPException(status_code=500, detail=f"Ошибка векторизации: {str(e)}")


@app.post("/vectorize-batch", response_model=VectorizeBatchResponse)
async def vectorize_batch(request: VectorizeBatchRequest):
    """
    Векторизует несколько текстов за один запрос (эффективнее чем по одному)
    
    Args:
        request: Запрос со списком текстов
        
    Returns:
        Список векторов
    """
    try:
        start_time = time.time()
        
        # Векторизуем все тексты одним батчом (быстрее!)
        embeddings = model.encode(
            request.texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=len(request.texts)
        )
        
        processing_time = time.time() - start_time
        
        logger.info(
            f"Векторизовано {len(request.texts)} текстов за {processing_time:.4f}с "
            f"({processing_time/len(request.texts):.4f}с на текст)"
        )
        
        return VectorizeBatchResponse(
            embeddings=[emb.tolist() for emb in embeddings],
            dimension=len(embeddings[0]),
            model=MODEL_NAME,
            count=len(embeddings),
            processing_time=processing_time
        )
    
    except Exception as e:
        logger.error(f"Ошибка при пакетной векторизации: {e}")
        raise HTTPException(status_code=500, detail=f"Ошибка векторизации: {str(e)}")


@app.get("/model-info")
async def model_info():
    """Информация о модели"""
    return {
        "name": MODEL_NAME,
        "dimension": 768,
        "max_sequence_length": model.max_seq_length,
        "description": "Multilingual sentence embedding model",
        "languages": "100+ languages including Russian",
        "use_cases": [
            "Semantic search",
            "Similar items recommendation",
            "Text clustering",
            "Duplicate detection"
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)