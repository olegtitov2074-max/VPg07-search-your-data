"""Менеджер Pinecone для работы с векторной памятью."""

import os
from openai import OpenAI
import pinecone
from dotenv import load_dotenv

# Настройка порога сходства для проверки дубликатов
SIMILARITY_THRESHOLD = 0.5


class PineconeManager:
    """Класс для работы с Pinecone и OpenAI-compatible API."""

    def __init__(self):
        load_dotenv()

        self.pinecone_api_key = os.getenv("PINECONE_API_KEY")
        self.index_name = os.getenv("PINECONE_INDEX_NAME")
        self.namespace = os.getenv("PINECONE_MEMORY_NAMESPACE")
        self.llm_base_url = os.getenv("LLM_BASE_URL")
        self.proxy_api_key = os.getenv("PROXYAPI_KEY")
        self.embedding_model = os.getenv("EMBEDDING_MODEL")
        self.chat_model = os.getenv("CHAT_MODEL")

        # Проверка обязательных переменных (без вывода секретов)
        required_vars = {
            "PINECONE_API_KEY": self.pinecone_api_key,
            "PINECONE_INDEX_NAME": self.index_name,
            "PINECONE_MEMORY_NAMESPACE": self.namespace,
            "LLM_BASE_URL": self.llm_base_url,
            "PROXYAPI_KEY": self.proxy_api_key,
            "EMBEDDING_MODEL": self.embedding_model,
            "CHAT_MODEL": self.chat_model,
        }

        for name, value in required_vars.items():
            if not value:
                raise ValueError(f"Отсутствует обязательная переменная окружения: {name}")

        # Инициализация клиентов
        self.pc = pinecone.Pinecone(api_key=self.pinecone_api_key)
        self.index = self.pc.Index(self.index_name)
        self.client = OpenAI(
            api_key=self.proxy_api_key,
            base_url=self.llm_base_url,
        )

    def create_embedding(self, text: str) -> list[float]:
        """Создаёт embedding для текста."""
        if not text or not text.strip():
            raise ValueError("Текст не может быть пустым")

        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=text,
        )
        return response.data[0].embedding

    def generate_response(self, user_message: str) -> str:
        """Генерирует ответ на сообщение пользователя."""
        response = self.client.chat.completions.create(
            model=self.chat_model,
            messages=[
                {"role": "system", "content": "Ты полезный ассистент."},
                {"role": "user", "content": user_message},
            ],
        )
        return response.choices[0].message.content

    def query_by_vector(self, vector: list[float], top_k: int = 1, filter: dict = None) -> list[dict]:
        """Выполняет поиск по вектору в namespace."""
        result = self.index.query(
            vector=vector,
            top_k=top_k,
            namespace=self.namespace,
            include_metadata=True,
            filter=filter,
        )
        matches = result.get("matches", [])
        return [
            {
                "id": m["id"],
                "score": m["score"],
                "metadata": m.get("metadata"),
            }
            for m in matches
        ]

    def query_by_text(self, text: str, top_k: int = 1, filter: dict = None) -> list[dict]:
        """Выполняет поиск по тексту."""
        vector = self.create_embedding(text)
        return self.query_by_vector(vector, top_k=top_k, filter=filter)

    def check_similarity(self, vector: list[float], metadata_filter: dict = None) -> dict | None:
        """Проверяет сходство вектора с существующими записями.

        Args:
            vector: Вектор для сравнения.
            metadata_filter: Фильтр по metadata (обязателен для целевого поиска).
        """
        result = self.index.query(
            vector=vector,
            top_k=1,
            namespace=self.namespace,
            include_metadata=True,
            filter=metadata_filter,
        )
        matches = result.get("matches", [])
        if not matches:
            return None
        m = matches[0]
        return {
            "id": m["id"],
            "score": m["score"],
            "metadata": m.get("metadata"),
        }

    def upsert_vector(
        self,
        vector_id: str,
        vector: list[float],
        metadata: dict = None,
        check_similarity: bool = True,
    ) -> dict:
        """Сохраняет вектор в Pinecone с проверкой дубликатов."""
        similarity_score = None

        if check_similarity:
            sim = self.check_similarity(vector, metadata_filter=None)
            if sim and sim["score"] >= SIMILARITY_THRESHOLD:
                return {
                    "action": "skipped",
                    "similarity_score": sim["score"],
                    "existing_id": sim["id"],
                }
            similarity_score = sim["score"] if sim else None

        self.index.upsert(
            vectors=[
                {
                    "id": vector_id,
                    "values": vector,
                    "metadata": metadata or {},
                }
            ],
            namespace=self.namespace,
        )

        return {
            "action": "inserted",
            "similarity_score": similarity_score,
            "existing_id": None,
        }

    def upsert_document(
        self,
        document_id: str,
        text: str,
        metadata: dict = None,
        check_similarity: bool = True,
    ) -> dict:
        """Сохраняет документ с проверкой дубликатов по user_id."""
        if metadata is None:
            metadata = {}

        # Сохраняем только оригинальный текст пользователя
        metadata["user_message"] = text

        # Фильтр по user_id для проверки дубликатов
        metadata_filter = None
        if metadata.get("user_id"):
            metadata_filter = {"user_id": {"$eq": metadata["user_id"]}}

        vector = self.create_embedding(text)
        return self.upsert_vector(
            document_id, vector, metadata=metadata, check_similarity=check_similarity
        )

    def describe_index_stats(self) -> dict:
        """Возвращает безопасную статистику индекса."""
        stats = self.index.describe_index_stats()
        return {
            "dimension": stats.get("dimension"),
            "total_vectors": stats.get("total_vector_count", 0),
            "namespace_count": len(stats.get("namespaces", {})),
        }

    def delete_all_in_current_namespace(self) -> None:
        """
        Удаляет все данные в текущем namespace.

        ПРЕДУПРЕЖДЕНИЕ: Этот метод очищает тестовую память VPg05.
        Данные в других namespace не затрагиваются.
        """
        self.index.delete(delete_all=True, namespace=self.namespace)

    def delete_demo_data(self) -> None:
        """
        Удаляет исключительно тестовые данные demo_user_vpg05 в текущем namespace.

        Удаляет записи с:
        - user_id = demo_user_vpg05
        - test_data = True
        """
        self.index.delete(
            filter={
                "user_id": {"$eq": "demo_user_vpg05"},
                "test_data": {"$eq": True},
            },
            namespace=self.namespace,
        )


def demo_similarity_test(manager: PineconeManager) -> None:
    """Тестирует cosine similarity в текущем namespace.

    Не затрагивает другие namespace.
    Не выполняет delete_all автоматически.
    """
    user_id = "demo_user_vpg05"
    test_phrases = [
        "Я хочу полететь на Марс",
        "Я мечтаю отправиться на Марс",
        "Я люблю пиццу",
    ]

    print("\n=== Тест cosine similarity ===\n")

    for i, text in enumerate(test_phrases, start=1):
        metadata = {
            "user_id": user_id,
            "user_message": text,
            "message_type": "user_message",
            "test_data": True,
        }
        vector_id = f"demo_{user_id}_{i}"

        result = manager.upsert_vector(
            vector_id=vector_id,
            vector=manager.create_embedding(text),
            metadata=metadata,
            check_similarity=True,
        )

        print(f"Текст: {text}")
        print(f"  action: {result['action']}")
        print(f"  similarity_score: {result['similarity_score']}")
        print(f"  existing_id: {result['existing_id']}")
        print()


def main():
    """Ручной тест PineconeManager."""
    manager = PineconeManager()
    print(f"Namespace: {manager.namespace}")

    text = "test message"
    emb = manager.create_embedding(text)
    print(f"Embedding length: {len(emb)}")

    results = manager.query_by_text(text)
    print(f"Query results: {results}")

    stats = manager.describe_index_stats()
    print(f"Index stats: {stats}")


if __name__ == "__main__":
    main()
