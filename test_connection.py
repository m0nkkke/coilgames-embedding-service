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