from elasticsearch import AsyncElasticsearch

from dataclasses import asdict

from elasticsearch import AsyncElasticsearch

from app.entities.value_info import ValueInfo

class ValueESRepository:

    index_name = 'value_index'
    index_mappings = {
        "dynamic": False,
        "properties": {
            "id": {"type": "keyword"},
            "value": {"type": "text", "analyzer": "ik_max_word", "search_analyzer": "ik_max_word"}, # analyzer 和 search_analyzer是分词器
            "column_id": {"type": "keyword"}
        }
    }

    def __init__(self, client: AsyncElasticsearch):
        self.client: AsyncElasticsearch = client

    async def ensure_index(self):
        if not await self.client.indices.exists(index=self.index_name):
            await self.client.indices.create(index=self.index_name, mappings=self.index_mappings)

    async def index(self, value_infos: list[ValueInfo], batch_size=20):

        for i in range(0, len(value_infos), batch_size):
            batch = value_infos[i:i + batch_size]
            operations = []
            for value_info in batch:
                '''
                    # Bulk API 的第一行是操作信息, 例如：
                    operations.append(
                        {
                            "index": {
                                "_index": index_name,
                                "_id": document_id,
                            }
                        }
                    )
            
                    # Bulk API 的第二行是要写入的文档数据。
                    operations.append(document)
                '''
                operations.append({"index": {"_index": self.index_name, "_id": value_info.id}})
                operations.append(asdict(value_info))# asdict ： 把业务类对象转为字典value_info
            await self.client.bulk(operations=operations)


    async def search(self, keyword: str, score_threshold: float = 0.6, limit: int = 20) -> list[ValueInfo]:
        resp = await self.client.search(
            index=self.index_name,
            query={
                "match": {
                    "value": keyword
                }
            },
            size=limit,
            min_score=score_threshold
        )
        return [ValueInfo(**hit['_source']) for hit in resp['hits']['hits']]


