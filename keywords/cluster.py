from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist
import matplotlib.pyplot as plt

class KeywordHierarchyBuilder:
    def __init__(self, method='ward', metric='cosine'):
        self.method = method
        self.metric = metric
    
    def build_hierarchy(self, embeddings, keywords):
        """
        构建层次聚类树
        """
        # 计算距离矩阵
        print("计算距离矩阵...")
        distance_matrix = pdist(embeddings, metric=self.metric)
        
        # 进行层次聚类
        print("进行层次聚类...")
        Z = linkage(distance_matrix, method=self.method)
        
        return Z, distance_matrix
    
    def extract_clusters(self, Z, keywords, distance_threshold=0.6):
        """
        根据距离阈值提取簇
        """
        # 根据阈值切割树状图得到扁平簇
        clusters = fcluster(Z, distance_threshold, criterion='distance')
        
        # 组织簇结构
        cluster_dict = {}
        for keyword, cluster_id in zip(keywords, clusters):
            if cluster_id not in cluster_dict:
                cluster_dict[cluster_id] = []
            cluster_dict[cluster_id].append(keyword)
        
        return cluster_dict
    
    def visualize_dendrogram(self, Z, keywords, save_path=None):
        """
        可视化树状图，帮助选择距离阈值
        """
        plt.figure(figsize=(12, 8))
        dendrogram(Z, labels=keywords, leaf_rotation=90)
        plt.title("关键词层次聚类树状图")
        plt.xlabel("关键词")
        plt.ylabel("距离")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

# 使用示例
def build_keyword_tree(keywords, embeddings, distance_threshold=0.6):
    builder = KeywordHierarchyBuilder()
    
    # 构建层次结构
    Z, distance_matrix = builder.build_hierarchy(embeddings, keywords)
    
    # 可视化（可选，用于调试和选择阈值）
    builder.visualize_dendrogram(Z, keywords, "dendrogram.png")
    
    # 提取簇
    clusters = builder.extract_clusters(Z, keywords, distance_threshold)
    
    print(f"在阈值 {distance_threshold} 下生成 {len(clusters)} 个簇")
    for cluster_id, cluster_keywords in list(clusters.items())[:5]:  # 只显示前5个
        print(f"簇 {cluster_id}: {cluster_keywords}")
    
    return clusters, Z