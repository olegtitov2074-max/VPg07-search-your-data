"""
Инициализация пакета pipelines.

Haystack Pipeline'ы для VPg07 hay_v2_bot:
- ingestion_pipeline: загрузка документов (Docling → chunking → embedding → Pinecone)
- generation_pipeline: RAG для ответов на вопросы (embedding → retrieval → prompt → LLM)
"""
