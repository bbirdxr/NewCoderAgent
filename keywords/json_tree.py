import json
from collections import defaultdict

def build_hierarchical_tree(Z, keywords, labeled_clusters, original_clusters):
    """
    构建层次化的树状JSON结构
    """
    n = len(keywords)
    
    # 递归构建树结构的函数
    def build_tree(node_index):
        if node_index < n:
            # 叶子节点：单个关键词
            keyword = keywords[node_index]
            # 找到这个关键词所属的簇
            cluster_id = None
            for cid, kw_list in original_clusters.items():
                if keyword in kw_list:
                    cluster_id = cid
                    break
            
            return {
                "name": keyword,
                "type": "keyword",
                "cluster_id": cluster_id,
                "cluster_label": labeled_clusters.get(cluster_id, {}).get("label", "未知") if cluster_id else "未知"
            }
        else:
            # 内部节点
            left_idx = int(Z[node_index - n, 0])
            right_idx = int(Z[node_index - n, 1])
            distance = Z[node_index - n, 2]
            
            left_child = build_tree(left_idx)
            right_child = build_tree(right_idx)
            
            # 为内部节点生成一个临时标签（可以基于子节点的标签）
            children_labels = [left_child.get('cluster_label', ''), right_child.get('cluster_label', '')]
            node_label = _merge_labels(children_labels)
            
            return {
                "name": node_label,
                "type": "category",
                "distance": float(distance),
                "children": [left_child, right_child]
            }
    
    def _merge_labels(labels):
        """合并子节点标签生成父节点标签"""
        valid_labels = [label for label in labels if label and label != "未知"]
        if valid_labels:
            # 简单的合并策略：取最长的标签（通常更具体）
            return max(valid_labels, key=len)
        return "技术概念"
    
    # 从根节点开始构建（Z矩阵的最后一个节点）
    root_index = 2 * n - 2
    tree_structure = build_tree(root_index)
    
    return tree_structure

def save_tree_to_json(tree_structure, filename="keyword_tree.json"):
    """保存树状结构到JSON文件"""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(tree_structure, f, ensure_ascii=False, indent=2)
    print(f"树状结构已保存到 {filename}")