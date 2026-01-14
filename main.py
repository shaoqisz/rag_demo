from typing import List
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
import chromadb
from langchain_ollama import OllamaLLM

# 1. 文档处理类：负责文档读取、分块
class DocumentProcessor:
    @staticmethod
    def split_into_chunks(doc_file: str) -> List[str]:
        """从指定文档文件中读取内容并按空行分块"""
        with open(doc_file, 'r', encoding='utf-8') as file:
            content = file.read()
        # 过滤空字符串块，提升鲁棒性
        return [chunk.strip() for chunk in content.split("\n\n") if chunk.strip()]


# 2. 嵌入模型类：负责文本向量化（生成embedding）
class EmbeddingModel:
    def __init__(self, model_name: str):
        """初始化句子嵌入模型"""
        self.model = SentenceTransformer(model_name)
    
    def embed_chunk(self, chunk: str) -> List[float]:
        """将单个文本块转换为归一化的嵌入向量（list格式）"""
        if not chunk:  # 空文本防护
            return []
        embedding = self.model.encode(chunk, normalize_embeddings=True)
        return embedding.tolist()
    
    def embed_chunks_batch(self, chunks: List[str]) -> List[List[float]]:
        """批量处理文本块，生成嵌入向量列表（便捷方法）"""
        return [self.embed_chunk(chunk) for chunk in chunks]


# 3. 向量数据库类：负责embedding的存储与检索
class ChromaVectorDB:
    def __init__(self, db_path: str = "./chroma.db", collection_name: str = "default"):
        """初始化Chroma DB客户端并获取/创建集合"""
        # self.client = chromadb.PersistentClient(db_path)
        self.client = chromadb.EphemeralClient()

        self.collection = self.client.get_or_create_collection(name=collection_name)
    
    def save_embeddings(self, chunks: List[str], embeddings: List[List[float]]) -> None:
        """将文本块与对应的嵌入向量批量保存到向量数据库"""
        # 校验输入数据长度一致性
        if len(chunks) != len(embeddings):
            raise ValueError("文本块数量与嵌入向量数量不匹配，无法保存")
        
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            if not embedding:  # 跳过空嵌入向量
                continue
            self.collection.add(
                documents=[chunk],
                embeddings=[embedding],
                ids=[str(i)]
            )
    
    def retrieve(self, query_embedding: List[float], top_k: int) -> List[str]:
        """根据查询向量检索top_k个最相似的文本块"""
        if not query_embedding:  # 空查询向量防护
            return []
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        return results['documents'][0] if results.get('documents') else []


# 4. 重排序与回答生成类：负责检索结果重排、LLM回答生成
class RerankAndGenerator:
    def __init__(self, cross_encoder_name: str, ollama_base_url: str, ollama_model: str):
        """初始化重排序模型与本地LLM模型"""
        self.cross_encoder = CrossEncoder(cross_encoder_name)
        self.llm = OllamaLLM(base_url=ollama_base_url, model=ollama_model)
    
    def rerank(self, query: str, retrieved_chunks: List[str], top_k: int) -> List[str]:
        """使用CrossEncoder对检索结果进行重排序，返回前top_k个最优结果"""
        if not query or not retrieved_chunks:  # 空值防护
            return []
        
        # 构造查询-文本对
        pairs = [(query, chunk) for chunk in retrieved_chunks]
        # 生成相似度分数
        scores = self.cross_encoder.predict(pairs)
        
        # print(f'scores len={len(scores)}, v={scores}')
        
        # 按分数降序排序
        scored_chunks = list(zip(retrieved_chunks, scores))
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        
        # 返回前top_k个结果
        return [chunk for chunk, _ in scored_chunks][:top_k]
    
    def generate(self, query: str, chunks: List[str]) -> str:
        """基于用户查询和相关文本块，生成LLM回答"""
        # 构造格式化的文本块字符串
        chunks_str = ""
        for idx, chunk in enumerate(chunks):
            chunks_str += f'[{idx}] {chunk}\n'
        
        # 构造提示词模板
        prompt = f"""
你是一位知识助手，请根据用户的问题和下列片段生成准确的回答。
用户问题: {query}
相关片段:
{chunks_str}
请基于上述内容作答，不要编造信息。
"""
        print(f"{prompt}\n\n---\n")
        
        # 调用本地LLM生成回答
        response = self.llm.invoke(prompt)
        
        return response


# 5. RAG流程封装类（拆分离线/在线两个核心方法）
class RAGPipeline:
    def __init__(
        self,
        embedding_model_name: str = "shibing624/text2vec-base-chinese",
        chroma_db_path: str = "./chroma.db",
        chroma_collection_name: str = "default",
        cross_encoder_name: str = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1',
        ollama_base_url: str = "http://localhost:11434",
        ollama_model: str = "qwen:14b"
    ):
        """初始化RAG流程所需的所有组件（统一配置入口）"""
        self.doc_processor = DocumentProcessor()
        self.embedding_model = EmbeddingModel(embedding_model_name)
        self.vector_db = ChromaVectorDB(chroma_db_path, chroma_collection_name)
        self.rerank_generator = RerankAndGenerator(cross_encoder_name, ollama_base_url, ollama_model)
    
    def run_offline_pipeline(self, doc_file: str) -> None:
        """
        离线数据处理流程（仅需在文档新增/更新时执行一次）
        步骤：文档分块 → 批量生成嵌入向量 → 保存到Chroma DB
        """
        print("=== 开始执行离线数据构建流程 ===")
        # 1. 文档分块
        chunks = self.doc_processor.split_into_chunks(doc_file)
        if not chunks:
            print("警告：未从文档中提取到有效文本块，离线流程终止")
            return
        for i, chunk in enumerate(chunks):
            print(f"【分块结果】[{i}] {chunk}")
        
        # 2. 生成批量嵌入向量
        embeddings = self.embedding_model.embed_chunks_batch(chunks)
        print(f"\n【嵌入结果】文本块数量：{len(embeddings)}")
        for i, e in enumerate(embeddings):
            if e:
                print(f"【嵌入结果】第{i}个向量维度：{len(e)}，前5个值：{e[:5]}...")
            else:
                print(f"【嵌入结果】第{i}个向量为空（无效文本块）")
        
        # 3. 保存嵌入向量到Chroma DB
        try:
            self.vector_db.save_embeddings(chunks, embeddings)
            print("\n=== 离线数据构建流程执行完成（向量库已更新）===")
        except ValueError as e:
            print(f"\n错误：离线流程保存向量失败 - {e}")
    
    def run_online_pipeline(self, query: str, retrieve_top_k: int = 5, rerank_top_k: int = 3) -> str:
        """
        在线查询推理流程（用户实时查询时执行，可反复调用）
        步骤：查询嵌入 → 向量检索 → 结果重排 → LLM生成回答
        返回：LLM生成的最终回答
        """
        print("\n=== 开始执行在线查询推理流程 ===")
        if not query.strip():
            raise ValueError("查询语句不能为空")
        
        # 1. 对查询语句生成嵌入向量（与离线阶段使用相同模型，保证向量空间一致）
        query_embedding = self.embedding_model.embed_chunk(query)
        
        # 2. 从向量数据库检索相关文本块
        retrieved_chunks = self.vector_db.retrieve(query_embedding, retrieve_top_k)
        print(f"\n【检索结果】共获取到 {len(retrieved_chunks)} 个相关文本块")
        for i, chunk in enumerate(retrieved_chunks):
            print(f"【检索结果】[{i}] {chunk}\n")
        
        # 3. 对检索结果进行重排序
        reranked_chunks = self.rerank_generator.rerank(query, retrieved_chunks, rerank_top_k)
        
        # 4. 生成最终回答并返回
        answer = self.rerank_generator.generate(query, reranked_chunks)
        print("=== 在线查询推理流程执行完成 ===")
        return answer


# 程序入口
if __name__ == "__main__":
    rag_pipeline = RAGPipeline()
    rag_pipeline.run_offline_pipeline(doc_file="story1.md")
    user_querys = ["在海边的故事中, 我最终抓到了什么?", "在海边的故事中, 我最终抓到了几只螃蟹?", "在海边的故事中, 我是谁?"]
    
    # rag_pipeline.run_offline_pipeline(doc_file="story2.md")
    # user_querys = ["哆啦A梦与超级赛亚人的故事中, 三件秘密道具分别是什么?"]

    for user_query in user_querys:
        answer = rag_pipeline.run_online_pipeline(
            query=user_query,
            retrieve_top_k=5,
            rerank_top_k=3
        )
        # 输出最终结果
        print(f"关于: [{user_query}] 的回答是: {answer}")
        