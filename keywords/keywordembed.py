from sentence_transformers import SentenceTransformer
import numpy as np

class KeywordEmbedder:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        # 加载预训练模型
        self.model = SentenceTransformer(model_name)
    
    def embed_keywords(self, keywords_list):
        """
        将关键词列表转换为嵌入向量
        """
        # 直接编码关键词短语
        embeddings = self.model.encode(
            keywords_list, 
            convert_to_tensor=False,
            show_progress_bar=True,
            batch_size=32
        )
        return embeddings

# 使用示例
if __name__ == "__main__":
    # 假设这是从面经中提取的关键词
    sample_keywords = [
        "HashMap实现原理", "垃圾回收算法", "TCP三次握手", 
        "二叉树遍历", "Redis持久化", "Spring Bean生命周期",
        "动态规划", "线程池参数", "MySQL索引优化", "JVM内存模型"
    ]
    
    embedder = KeywordEmbedder()
    keyword_embeddings = embedder.embed_keywords(sample_keywords)
    print(f"生成 {len(keyword_embeddings)} 个关键词的向量，维度: {keyword_embeddings.shape}")