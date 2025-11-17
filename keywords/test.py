from keywordembed import KeywordEmbedder
from cluster import build_keyword_tree
from tag_llm import generate_cluster_labels
from json_tree import build_hierarchical_tree, save_tree_to_json


def complete_keyword_tree_pipeline(keywords, api_key, distance_threshold=0.6):
    """
    完整的关键词树构建流程
    """
    print("步骤1: 生成关键词向量...")
    embedder = KeywordEmbedder()
    embeddings = embedder.embed_keywords(keywords)
    
    print("步骤2: 构建层次聚类...")
    clusters, Z = build_keyword_tree(keywords, embeddings, distance_threshold)
    
    print("步骤3: 为簇生成标签...")
    labeled_clusters = generate_cluster_labels(clusters, api_key)
    
    print("步骤4: 构建完整树状结构...")
    tree_structure = build_hierarchical_tree(Z, keywords, labeled_clusters, clusters)
    
    print("步骤5: 保存结果...")
    save_tree_to_json(tree_structure)
    
    # 打印摘要信息
    print("\n=== 构建完成 ===")
    print(f"总关键词数量: {len(keywords)}")
    print(f"生成簇数量: {len(labeled_clusters)}")
    print("前10个簇的标签:")
    for i, (cluster_id, info) in enumerate(list(labeled_clusters.items())[:10]):
        print(f"  {i+1}. {info['label']} (包含 {info['size']} 个关键词)")
    
    return tree_structure, labeled_clusters

def load_keywords_from_your_data():
    test_keywords = [
    # 数据结构与算法 (25个)
    "二叉树遍历", "动态规划", "快速排序", "哈希表", "链表反转",
    "二分查找", "堆排序", "图的遍历", "红黑树", "贪心算法",
    "回溯算法", "拓扑排序", "最短路径", "并查集", "滑动窗口",
    "双指针", "KMP算法", "LRU缓存", "位运算", "字典树",
    "布隆过滤器", "一致性哈希", "跳表", "最小生成树", "背包问题",
    
    # Java相关 (15个)
    "JVM内存模型", "垃圾回收机制", "HashMap原理", "ConcurrentHashMap", "线程池参数",
    "synchronized锁", "volatile关键字", "Java反射", "Spring IOC", "Spring AOP",
    "Spring Boot自动配置", "MyBatis缓存", "JUC包", "类加载机制", "Java泛型",
    
    # 数据库 (15个)
    "MySQL索引", "B+树原理", "事务隔离级别", "MVCC机制", "SQL优化",
    "分库分表", "数据库锁", "Redis持久化", "Redis哨兵模式", "Redis集群",
    "MongoDB分片", "SQL注入", "连接池配置", "慢查询优化", "主从复制",
    
    # 计算机网络 (15个)
    "TCP三次握手", "TCP四次挥手", "HTTP状态码", "HTTPS原理", "DNS解析过程",
    "CDN原理", "负载均衡", "RESTful API", "WebSocket", "TCP粘包",
    "HTTP2特性", "QUIC协议", "网络分层模型", "ARP协议", "NAT转换",
    
    # 系统设计 (15个)
    "微服务架构", "分布式事务", "消息队列", "服务发现", "配置中心",
    "限流降级", "熔断机制", "CAP理论", "BASE理论", "分布式锁",
    "系统可用性", "数据一致性", "缓存策略", "API网关", "容器化部署",
    
    # 操作系统 (10个)
    "进程线程区别", "虚拟内存", "页面置换算法", "死锁条件", "生产者消费者问题",
    "Linux常用命令", "文件系统", "IO多路复用", "零拷贝技术", "上下文切换",
    
    # 其他 (5个)
    "设计模式", "单元测试", "代码重构", "敏捷开发", "DevOps流程"
]
    return test_keywords
# 主执行入口
if __name__ == "__main__":
    # 这里应该是从你的数据集中加载的真实关键词
    your_keywords = load_keywords_from_your_data()  # 需要你实现这个函数
    
    # 你的OpenAI API key
    your_api_key = "sk-f8c59c4875654c80b1f589e39c730a41"
    
    # 运行完整流程
    tree, clusters = complete_keyword_tree_pipeline(
        keywords=your_keywords,
        api_key=your_api_key,
        distance_threshold=0.6  # 可以调整这个阈值来控制聚类粒度
    )