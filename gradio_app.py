# -*- coding: utf-8 -*-
"""
牛客网爬虫前端界面 - Gradio 实现（完整工作流版本）
"""
import gradio as gr
import sqlite3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
import openai
import json
import sys

# 配置
DB_PATH = "newcoder.db"
DEEPSEEK_API_KEY = "sk-f8c59c4875654c80b1f589e39c730a41"
DEEPSEEK_MODEL = "deepseek-chat"


def load_data_from_db():
    """从数据库加载处理后的面经数据"""
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    
    conn = sqlite3.connect(DB_PATH)
    
    try:
        query = """
        SELECT 
            i.post_id as id,
            n.user,
            i.title,
            n.content,
            i.url,
            n.created_time,
            n.edited_time,
            i.is_interview,
            i.company,
            i.position,
            i.position_type,
            i.processed_time
        FROM interview_posts i
        LEFT JOIN newcoder_search n ON i.post_id = n.id
        WHERE i.is_interview = 1
        ORDER BY n.edited_time DESC
        """
        df = pd.read_sql_query(query, conn)
        
        if df.empty:
            query = "SELECT id, user, title, content, url, created_time, edited_time FROM newcoder_search ORDER BY edited_time DESC"
            df = pd.read_sql_query(query, conn)
            df['company'] = '未知'
            df['position'] = '未知'
            df['position_type'] = '其他'
            df['is_interview'] = 1
    except Exception as e:
        query = "SELECT id, user, title, content, url, created_time, edited_time FROM newcoder_search ORDER BY edited_time DESC"
        df = pd.read_sql_query(query, conn)
        df['company'] = '未知'
        df['position'] = '未知'
        df['position_type'] = '其他'
        df['is_interview'] = 1
    
    conn.close()
    return df


def filter_search_results(keywords, company_filter, position_filter, position_type_filter):
    """搜索条件筛选"""
    df = load_data_from_db()
    
    if df.empty:
        return pd.DataFrame(), None, "❌ 暂无数据"
    
    original_count = len(df)
    
    if keywords and keywords.strip():
        mask = (
            df['title'].str.contains(keywords, case=False, na=False) | 
            df['content'].str.contains(keywords, case=False, na=False) |
            df['company'].str.contains(keywords, case=False, na=False) |
            df['position'].str.contains(keywords, case=False, na=False) |
            df['position_type'].str.contains(keywords, case=False, na=False)
        )
        df = df[mask]
    
    if company_filter and company_filter.strip() and company_filter != "全部":
        df = df[df['company'].str.contains(company_filter, case=False, na=False)]
    
    if position_filter and position_filter.strip() and position_filter != "全部":
        df = df[df['position'].str.contains(position_filter, case=False, na=False)]
    
    if position_type_filter and position_type_filter != "全部":
        df = df[df['position_type'] == position_type_filter]
    
    filtered_count = len(df)
    status_msg = f"✅ 找到 {filtered_count} 条面经（共 {original_count} 条）"
    
    result_df = df[['id', 'company', 'position', 'position_type', 'title', 'edited_time']].head(100)
    
    return result_df, df, status_msg


def generate_cluster_chart(df):
    """生成职位类型统计图"""
    if df is None or df.empty:
        fig = go.Figure()
        fig.add_annotation(text="暂无数据", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig
    
    if 'position_type' in df.columns:
        type_counts = df['position_type'].value_counts()
        fig = px.pie(values=type_counts.values, names=type_counts.index, title="职位类型", hole=0.4)
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10))
    else:
        fig = go.Figure()
        fig.add_annotation(text="暂无数据", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    
    return fig


def generate_company_chart(df):
    """生成热门公司统计图"""
    if df is None or df.empty:
        fig = go.Figure()
        fig.add_annotation(text="暂无数据", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig
    
    if 'company' in df.columns:
        company_df = df[df['company'] != '未知']
        company_counts = company_df['company'].value_counts().head(10)
        
        if len(company_counts) > 0:
            fig = px.bar(x=company_counts.values, y=company_counts.index, orientation='h', title="热门公司 Top 10")
            fig.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10), yaxis={'categoryorder':'total ascending'})
        else:
            fig = go.Figure()
            fig.add_annotation(text="暂无公司数据", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    else:
        fig = go.Figure()
        fig.add_annotation(text="暂无数据", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    
    return fig


def show_full_text(evt: gr.SelectData, df_state):
    """显示单条帖子全文"""
    if df_state is None or df_state.empty:
        return "请先进行搜索", ""
    
    row_idx = evt.index[0] if evt.index else 0
    
    if row_idx >= len(df_state):
        return "数据索引错误", ""
    
    row = df_state.iloc[row_idx]
    
    full_text = f"""# {row['title']}

**公司**: {row.get('company', '未知')}  
**职位**: {row.get('position', '未知')}  
**类型**: {row.get('position_type', '其他')}  
**作者**: {row['user']}  
**发布时间**: {row['created_time']}  
**编辑时间**: {row['edited_time']}  
**链接**: [{row['url']}]({row['url']})

---

## 内容

{row['content']}
    """
    
    return full_text, row['content']


def ask_ai(question, context, history):
    """AI 对话功能 - 支持上下文对话"""
    
    if not question or not question.strip():
        return history, ""
    
    try:
        client = openai.OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
        
        system_prompt = """你是一个专业的面试经验分析助手，擅长：
1. 分析面经内容，提取关键信息
2. 总结面试考察点和技术要点
3. 提供面试准备建议
4. 回答关于面试流程、难度、公司的问题

请基于用户提供的面经内容，准确、专业地回答问题。"""
        
        messages = [{"role": "system", "content": system_prompt}]
        
        if context and len(context) > 0:
            context_preview = context[:2000] if len(context) > 2000 else context
            messages.append({"role": "system", "content": f"当前面经内容：\n{context_preview}"})
        
        for user_q, ai_a in history[-5:]:
            messages.append({"role": "user", "content": user_q})
            messages.append({"role": "assistant", "content": ai_a})
        
        messages.append({"role": "user", "content": question})
        
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=1000,
            stream=False
        )
        
        answer = response.choices[0].message.content.strip()
        history.append((question, answer))
        
        return history, ""
        
    except Exception as e:
        error_msg = f"❌ 发生错误: {str(e)}"
        history.append((question, error_msg))
        return history, ""


def run_crawler(keywords_text, skip_words_text, page_num):
    """运行爬虫"""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'newcoder-crawler'))
    from crawler_sqlite import run as crawler_run
    
    keywords = [k.strip() for k in keywords_text.split(',') if k.strip()]
    skip_words = [s.strip() for s in skip_words_text.split(',') if s.strip()]
    
    if not keywords:
        yield "❌ 请输入至少一个关键词", 0, pd.DataFrame()
        return
    
    try:
        # 开始爬取
        yield f"🚀 开始爬取...\n关键词: {', '.join(keywords)}\n页数: {page_num}", 0, pd.DataFrame()
        
        # 运行爬虫
        crawler_run(keywords, skip_words, DB_PATH, page_num=page_num)
        
        # 加载并显示数据
        df = load_data_from_db()
        preview_df = df[['id', 'user', 'title', 'created_time']].head(20) if not df.empty else pd.DataFrame()
        
        yield f"✅ 爬虫完成！已保存到数据库: {DB_PATH}\n共 {len(df)} 条数据", 1.0, preview_df
        
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        yield f"❌ 爬虫失败: {str(e)}\n\n详细错误:\n{error_detail}", 0, pd.DataFrame()


def run_filter_extract(limit=None):
    """运行面经过滤和元数据提取 - 捕获实时输出"""
    import logging
    import io
    
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'newcoder-crawler'))
    
    try:
        from filter_and_extract import (
            InterviewPostProcessor, 
            load_posts_from_db, 
            save_results_to_db,
            logger as filter_logger
        )
        
        # 创建一个字符串流来捕获日志
        log_stream = io.StringIO()
        stream_handler = logging.StreamHandler(log_stream)
        stream_handler.setFormatter(logging.Formatter('%(message)s'))
        
        # 临时添加这个handler
        filter_logger.addHandler(stream_handler)
        
        try:
            yield "🤖 开始使用 LLM 过滤和提取元数据...\n", 0
            
            posts = load_posts_from_db(DB_PATH, limit=limit)
            
            if not posts:
                yield "❌ 数据库中没有帖子，请先运行爬虫\n", 0
                return
            
            # 读取并输出日志
            output = log_stream.getvalue()
            yield f"{output}\n开始处理...\n", 0.1
            
            processor = InterviewPostProcessor(api_key=DEEPSEEK_API_KEY, batch_size=5, max_workers=3)
            
            # 处理帖子（会输出日志）
            results = processor.process_posts_batch(posts)
            
            # 读取所有日志输出
            output = log_stream.getvalue()
            yield output, 0.8
            
            if not results:
                yield f"{output}\n❌ 没有成功处理任何帖子\n", 0
                return
            
            # 保存结果
            save_results_to_db(results, DB_PATH)
            
            # 获取最终输出
            output = log_stream.getvalue()
            interview_count = len([r for r in results if r.get('is_interview')])
            
            final_output = f"{output}\n\n" + "="*60 + f"\n✅ 全部完成！\n总处理: {len(results)} 条\n面经数: {interview_count} 条\n已保存到 interview_posts 表\n" + "="*60
            
            yield final_output, 1.0
            
        finally:
            # 移除临时handler
            filter_logger.removeHandler(stream_handler)
            log_stream.close()
        
    except ImportError as e:
        import traceback
        error_detail = traceback.format_exc()
        yield f"❌ 导入模块失败: {str(e)}\n\n请确保 filter_and_extract.py 文件存在\n\n详细错误:\n{error_detail}", 0
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        yield f"❌ 处理失败: {str(e)}\n\n详细错误:\n{error_detail}", 0


def export_to_csv(df_state):
    """导出表格中的所有内容为 CSV"""
    if df_state is None or df_state.empty:
        return None
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"interview_posts_{timestamp}.csv"
    df_state.to_csv(filename, index=False, encoding='utf-8-sig')
    
    return filename


# 创建 Gradio 界面
with gr.Blocks(title="牛客网爬虫工作流", theme=gr.themes.Soft()) as app:
    gr.Markdown("# 🐮 牛客网面经爬虫工作流")
    
    df_state = gr.State(value=pd.DataFrame())
    selected_post_text = gr.State(value="")
    
    with gr.Tabs():
        # Tab 1: 工作流
        with gr.TabItem("🚀 工作流"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 步骤 1: 爬取数据")
                    crawler_keywords = gr.Textbox(
                        label="搜索关键词（逗号分隔）",
                        value="面经,面试,算法实习,大模型,Agent,LLM",
                        lines=2
                    )
                    crawler_skip_words = gr.Textbox(
                        label="过滤词（逗号分隔）",
                        value="offer,内推,开奖群,Java,C++,SpringBoot",
                        lines=2
                    )
                    crawler_page_num = gr.Slider(
                        label="每个关键词抓取页数",
                        minimum=1,
                        maximum=50,
                        value=10,
                        step=1
                    )
                    crawler_btn = gr.Button("▶️ 开始爬取", variant="primary", size="lg")
                    crawler_progress = gr.Progress()
                    crawler_progress_bar = gr.Slider(
                        label="爬取进度",
                        minimum=0,
                        maximum=1,
                        value=0,
                        interactive=False
                    )
                    crawler_status = gr.Textbox(label="爬取状态", lines=3, interactive=False)
                
                with gr.Column(scale=1):
                    gr.Markdown("### 步骤 2: 提取面经标签数据")
                    filter_limit = gr.Slider(
                        label="处理数量限制（0=全部）",
                        minimum=0,
                        maximum=500,
                        value=0,
                        step=10
                    )
                    filter_btn = gr.Button("🤖 开始处理", variant="primary", size="lg")
                    filter_progress_bar = gr.Slider(
                        label="处理进度",
                        minimum=0,
                        maximum=1,
                        value=0,
                        interactive=False
                    )
                    filter_status = gr.Textbox(label="处理状态", lines=3, interactive=False)
            
            # 数据预览表格
            with gr.Group():
                gr.Markdown("### 📊 数据预览（最新 20 条）")
                crawler_preview_table = gr.Dataframe(
                    headers=["ID", "用户", "标题", "创建时间"],
                    interactive=False,
                    wrap=True
                )
        
        # Tab 2: 搜索和查看
        with gr.TabItem("🔍 搜索查看"):
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Group():
                        gr.Markdown("### 搜索条件")
                        keyword_input = gr.Textbox(label="关键词", placeholder="算法、深度学习...")
                        
                        with gr.Row():
                            company_input = gr.Textbox(label="公司", placeholder="字节、阿里...")
                            position_input = gr.Textbox(label="职位", placeholder="全职、实习...")
                        
                        position_type_dropdown = gr.Dropdown(
                            choices=["全部", "算法", "Agent", "LLM（大模型）", "深度学习", 
                                     "机器学习", "数据分析", "数据", "推理优化", "模型部署", "其他"],
                            value="全部",
                            label="职位类型"
                        )
                        
                        search_btn = gr.Button("🔍 搜索", variant="primary", size="lg")
                        search_status = gr.Markdown("💡 输入搜索条件后点击搜索")
                    
                    with gr.Group():
                        gr.Markdown("### 搜索结果")
                        results_dataframe = gr.Dataframe(
                            headers=["ID", "公司", "职位", "职位类型", "标题", "时间"],
                            interactive=False,
                            wrap=True
                        )
                        export_btn = gr.Button("📥 导出当前结果", size="sm")
                        export_file = gr.File(label="下载文件", visible=False)
                
                with gr.Column(scale=1):
                    # 统计图（缩小）
                    with gr.Row():
                        with gr.Column(scale=1):
                            cluster_chart = gr.Plot(label="职位类型")
                        with gr.Column(scale=1):
                            company_chart = gr.Plot(label="热门公司")
                    
                    # 单条全文
                    with gr.Group():
                        gr.Markdown("### 📄 面经详情")
                        full_text_display = gr.Markdown("点击左侧表格查看详情")
                    
                    # AI 对话
                    with gr.Group():
                        gr.Markdown("### 💬 AI 助手")
                        chatbot = gr.Chatbot(value=[], height=300, label="对话历史")
                        
                        # 快捷提问
                        with gr.Row():
                            quick_q1 = gr.Button("📝 总结要点", size="sm")
                            quick_q2 = gr.Button("🎯 考察内容", size="sm")
                            quick_q3 = gr.Button("💡 准备建议", size="sm")
                            clear_chat_btn = gr.Button("🗑️ 清空", size="sm", variant="stop")
                        
                        with gr.Row():
                            ai_input = gr.Textbox(label="输入问题", placeholder="向 AI 提问...", lines=2, scale=4)
                            ask_btn = gr.Button("发送", scale=1, variant="primary")
    
    # 事件绑定
    
    # 爬虫功能
    crawler_btn.click(
        fn=run_crawler,
        inputs=[crawler_keywords, crawler_skip_words, crawler_page_num],
        outputs=[crawler_status, crawler_progress_bar, crawler_preview_table]
    )
    
    # 过滤提取功能
    def run_filter_with_limit(limit):
        limit_val = None if limit == 0 else int(limit)
        for status, progress in run_filter_extract(limit_val):
            yield status, progress
    
    filter_btn.click(
        fn=run_filter_with_limit,
        inputs=[filter_limit],
        outputs=[filter_status, filter_progress_bar]
    )
    
    # 搜索功能
    def on_search(keywords, company, position, position_type):
        result_df, df, status = filter_search_results(keywords, company, position, position_type)
        type_chart = generate_cluster_chart(df)
        comp_chart = generate_company_chart(df)
        return result_df, df, type_chart, comp_chart, status
    
    search_btn.click(
        fn=on_search,
        inputs=[keyword_input, company_input, position_input, position_type_dropdown],
        outputs=[results_dataframe, df_state, cluster_chart, company_chart, search_status]
    )
    
    # 点击表格显示详情
    results_dataframe.select(
        fn=show_full_text,
        inputs=[df_state],
        outputs=[full_text_display, selected_post_text]
    )
    
    # AI 对话
    ask_btn.click(
        fn=ask_ai,
        inputs=[ai_input, selected_post_text, chatbot],
        outputs=[chatbot, ai_input]
    )
    
    ai_input.submit(
        fn=ask_ai,
        inputs=[ai_input, selected_post_text, chatbot],
        outputs=[chatbot, ai_input]
    )
    
    # 快捷提问
    quick_q1.click(
        fn=lambda ctx, hist: ask_ai("请总结这篇面经的关键要点", ctx, hist),
        inputs=[selected_post_text, chatbot],
        outputs=[chatbot, ai_input]
    )
    
    quick_q2.click(
        fn=lambda ctx, hist: ask_ai("这篇面经主要考察了哪些知识点和技能？", ctx, hist),
        inputs=[selected_post_text, chatbot],
        outputs=[chatbot, ai_input]
    )
    
    quick_q3.click(
        fn=lambda ctx, hist: ask_ai("基于这篇面经，我应该如何准备？", ctx, hist),
        inputs=[selected_post_text, chatbot],
        outputs=[chatbot, ai_input]
    )
    
    # 清空聊天
    clear_chat_btn.click(
        fn=lambda: ([], ""),
        inputs=[],
        outputs=[chatbot, ai_input]
    )
    
    # 导出功能
    def on_export(df):
        file = export_to_csv(df)
        return gr.File(value=file, visible=True)
    
    export_btn.click(
        fn=on_export,
        inputs=[df_state],
        outputs=export_file
    )
    
    # 页面加载时初始化
    def init_page():
        df = load_data_from_db()
        type_chart = generate_cluster_chart(df)
        comp_chart = generate_company_chart(df)
        return df, type_chart, comp_chart
    
    app.load(
        fn=init_page,
        inputs=[],
        outputs=[df_state, cluster_chart, company_chart]
    )


# 启动应用
if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )

