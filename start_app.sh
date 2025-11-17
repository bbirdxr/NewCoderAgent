#!/bin/bash
# 启动牛客网爬虫前端应用

echo "🚀 启动牛客网爬虫前端..."
echo "================================"

# 检查数据库文件
if [ ! -f "newcoder.db" ]; then
    echo "⚠️  警告: newcoder.db 不存在"
    echo "请先运行爬虫获取数据:"
    echo "  python newcoder-crawler/crawler_sqlite.py"
    echo ""
fi

# 启动应用
echo "启动 Gradio 应用..."
echo "访问地址: http://localhost:7860"
echo "按 Ctrl+C 停止应用"
echo "================================"
echo ""

python gradio_app.py

