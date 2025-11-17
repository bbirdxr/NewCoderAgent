import openai
from typing import List, Dict
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor

# Please install OpenAI SDK first: `pip3 install openai`
import os

import os
os.environ['OBJC_DISABLE_INITIALIZE_FORK_SAFETY'] = 'YES'

class ClusterLabelGenerator:
    def __init__(self, api_key, model="deepseek-chat", batch_size=5, max_workers=3):
        self.client = openai.OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        self.model = model
        self.batch_size = batch_size  # 每批处理的簇数量
        self.max_workers = max_workers  # 最大并发工作线程数
    
    def generate_cluster_label(self, keywords: List[str], max_retries=3) -> str:
        """
        使用LLM为关键词簇生成概括性标签
        """
        prompt = self._build_prompt(keywords)
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "你是一个技术领域专家，擅长用精炼准确的术语概括技术概念。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1,  # 低温度保证输出稳定
                    max_tokens=20,
                    stream=False
                )
                
                label = response.choices[0].message.content.strip()
                # 清理输出，移除可能的引号等
                label = label.strip('"\'')
                return label
                
            except Exception as e:
                print(f"API调用失败 (尝试 {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2)
                else:
                    return "未分类"  # 失败时返回默认标签
    
    def _build_prompt(self, keywords: List[str]) -> str:
        """构建LLM提示词"""
        keywords_str = ", ".join(keywords[:10])  # 最多显示10个关键词
        
        return f"""以下是一组在软件工程师面试中相关的技术术语：

{keywords_str}

请用一个最精炼的、在计算机领域通用的技术概念名称来概括这些术语。这个名称应该：
1. 准确覆盖这些术语的共同主题
2. 使用标准的技术术语
3. 需要具体不能过于抽象和概括

只需输出概括性的名称，不要任何解释。"""

    def label_all_clusters(self, clusters: Dict[int, List[str]]) -> Dict[int, str]:
        """
        为所有簇生成标签（顺序处理）
        """
        labeled_clusters = {}
        
        print("开始为簇生成标签...")
        total = len(clusters)
        
        for i, (cluster_id, keywords) in enumerate(clusters.items()):
            print(f"处理簇 {i+1}/{total}: 包含 {len(keywords)} 个关键词")
            
            label = self.generate_cluster_label(keywords)
            labeled_clusters[cluster_id] = {
                "label": label,
                "keywords": keywords,
                "size": len(keywords)
            }
            
            # 添加延迟避免API限制
            time.sleep(0.5)
        
        return labeled_clusters
    
    def _process_single_cluster(self, cluster_id: int, keywords: List[str]) -> tuple:
        """
        处理单个簇（用于批处理）
        """
        label = self.generate_cluster_label(keywords)
        return cluster_id, {
            "label": label,
            "keywords": keywords,
            "size": len(keywords)
        }
    
    def label_all_clusters_batch(self, clusters: Dict[int, List[str]]) -> Dict[int, str]:
        """
        为所有簇生成标签（批量并发处理）
        
        使用线程池并发处理多个簇，大幅提高效率
        """
        labeled_clusters = {}
        total = len(clusters)
        
        print(f"开始批量处理 {total} 个簇...")
        print(f"批次大小: {self.batch_size}, 并发工作线程: {self.max_workers}")
        
        cluster_items = list(clusters.items())
        processed_count = 0
        
        # 分批处理
        for batch_start in range(0, total, self.batch_size):
            batch_end = min(batch_start + self.batch_size, total)
            batch = cluster_items[batch_start:batch_end]
            
            print(f"\n处理批次 {batch_start//self.batch_size + 1}/{(total + self.batch_size - 1)//self.batch_size}")
            
            # 使用线程池并发处理当前批次
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = [
                    executor.submit(self._process_single_cluster, cluster_id, keywords)
                    for cluster_id, keywords in batch
                ]
                
                # 收集结果
                for future in futures:
                    try:
                        cluster_id, result = future.result()
                        labeled_clusters[cluster_id] = result
                        processed_count += 1
                        print(f"  完成 {processed_count}/{total}: 簇 {cluster_id} -> '{result['label']}'")
                    except Exception as e:
                        print(f"  处理簇时出错: {e}")
            
            # 批次之间短暂延迟，避免API限流
            if batch_end < total:
                time.sleep(1)
        
        print(f"\n批量处理完成！共处理 {processed_count} 个簇")
        return labeled_clusters
    
    async def _async_process_cluster(self, cluster_id: int, keywords: List[str]) -> tuple:
        """
        异步处理单个簇
        """
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None, 
            self._process_single_cluster, 
            cluster_id, 
            keywords
        )
        return result
    
    async def _label_clusters_async(self, clusters: Dict[int, List[str]]) -> Dict[int, str]:
        """
        异步批量处理所有簇
        """
        labeled_clusters = {}
        total = len(clusters)
        
        cluster_items = list(clusters.items())
        processed_count = 0
        
        # 分批处理
        for batch_start in range(0, total, self.batch_size):
            batch_end = min(batch_start + self.batch_size, total)
            batch = cluster_items[batch_start:batch_end]
            
            print(f"\n异步处理批次 {batch_start//self.batch_size + 1}/{(total + self.batch_size - 1)//self.batch_size}")
            
            # 创建异步任务
            tasks = [
                self._async_process_cluster(cluster_id, keywords)
                for cluster_id, keywords in batch
            ]
            
            # 并发执行
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # 收集结果
            for result in results:
                if isinstance(result, Exception):
                    print(f"  处理簇时出错: {result}")
                else:
                    cluster_id, cluster_result = result
                    labeled_clusters[cluster_id] = cluster_result
                    processed_count += 1
                    print(f"  完成 {processed_count}/{total}: 簇 {cluster_id} -> '{cluster_result['label']}'")
            
            # 批次之间短暂延迟
            if batch_end < total:
                await asyncio.sleep(1)
        
        return labeled_clusters
    
    def label_all_clusters_async(self, clusters: Dict[int, List[str]]) -> Dict[int, str]:
        """
        为所有簇生成标签（异步批量处理）
        
        使用异步方式并发处理，效率最高
        """
        print(f"开始异步批量处理 {len(clusters)} 个簇...")
        print(f"批次大小: {self.batch_size}, 最大并发数: {self.max_workers}")
        
        try:
            # 获取或创建事件循环
            loop = asyncio.get_event_loop()
            if loop.is_closed():
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        result = loop.run_until_complete(self._label_clusters_async(clusters))
        print(f"\n异步批量处理完成！")
        return result

# 使用示例（需要配置API key） 
def generate_cluster_labels(clusters, api_key, use_batch=True, use_async=True):
    """
    生成簇标签
    
    Args:
        clusters: 簇字典
        api_key: API密钥
        use_batch: 是否使用批量处理（线程池）
        use_async: 是否使用异步处理（最快）
    """
    label_generator = ClusterLabelGenerator(
        api_key, 
        batch_size=5,      # 每批处理5个簇
        max_workers=3      # 最多3个并发线程
    )
    
    if use_async:
        # 使用异步批量处理（推荐，效率最高）
        labeled_clusters = label_generator.label_all_clusters_async(clusters)
    elif use_batch:
        # 使用线程池批量处理（效率较高）
        labeled_clusters = label_generator.label_all_clusters_batch(clusters)
    else:
        # 使用传统顺序处理（效率较低）
        labeled_clusters = label_generator.label_all_clusters(clusters)
    
    return labeled_clusters

if __name__ == "__main__":
    clusters = {
        0: ["二叉树遍历", "动态规划", "快速排序", "哈希表", "链表反转"],
        1: ["二分查找", "堆排序", "图的遍历", "红黑树", "贪心算法"],
        2: ["回溯算法", "拓扑排序", "最短路径", "并查集", "滑动窗口"],
        3: ["双指针", "KMP算法", "LRU缓存", "位运算", "字典树"],
        4: ["布隆过滤器", "一致性哈希", "跳表", "最小生成树", "背包问题"],
    }
    api_key = "sk-f8c59c4875654c80b1f589e39c730a41"
    
    labeled_clusters = generate_cluster_labels(clusters, api_key, use_async=True)
    
    print("\n最终结果:")
    for cluster_id, info in labeled_clusters.items():
        print(f"簇 {cluster_id}: {info['label']} (包含 {info['size']} 个关键词)")