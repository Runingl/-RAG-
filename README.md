# 维基百科 RAG 知识库系统

基于检索增强生成（Retrieval-Augmented Generation）技术的维基百科智能问答系统。

## 数据集来源

本项目使用的维基百科数据集来自 Hugging Face：
[omarkamali/wikipedia-monthly](https://huggingface.co/datasets/omarkamali/wikipedia-monthly)

## 项目参考

本项目架构和实现思路参考 DataWhaleChina 的 all-in-rag 开源项目：
[all-in-rag](https://github.com/datawhalechina/all-in-rag/tree/main/docs)

## 功能特性

- 📚 **数据准备模块**：加载JSON格式的维基百科数据，进行智能文本分块
- 🔍 **向量索引构建**：使用FAISS向量数据库和通义千问Embedding模型构建高效检索索引
- ⚡ **混合检索优化**：向量相似度检索 + BM25关键词检索 + RRF融合重排序
- 🤖 **智能生成集成**：集成通义千问大模型，支持查询重写、路由分类、流式输出
- 💬 **交互式问答**：友好的交互式问答界面，支持列表/详情/基础三类回答

## 项目结构

```
weijibaike-rag/
├── src/
│   ├── __init__.py
│   ├── data_preparation.py      # 数据准备模块
│   ├── index_construction.py     # 向量索引构建模块
│   ├── retrieval_optimization.py # 检索优化模块
│   └── generation_integration.py # 生成集成模块
├── data/
│   └── wiki_data.json           # 维基百科数据源文件
├── config.py                     # 配置文件
├── main.py                       # 主程序入口
├── requirements.txt              # 依赖包列表
└── .env.example                  # 环境变量示例
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，并填入你的配置：

```env
OPENAI_API_KEY=your_dashscope_api_key_here
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

> 提示：`OPENAI_API_KEY` 实际是阿里云百炼的API密钥，请到阿里云百炼控制台获取。

### 3. 准备数据

将维基百科数据放入 `data/wiki_data.json`，格式要求：

```json
[
  {
    "id": "1",
    "title": "词条标题",
    "description": "词条内容描述",
    "url": "https://zh.wikipedia.org/wiki/xxx"
  }
]
```

### 4. 运行系统

```bash
python main.py
```

系统会自动：
1. 初始化所有模块
2. 构建/加载向量索引
3. 进入交互式问答模式

## 系统架构流程

```
用户输入问题
    ↓
【查询重写】优化模糊/口语化查询
    ↓
【查询路由】分类为 list/detail/general 三类
    ↓
【混合检索】向量检索 + BM25关键词检索 → RRF融合重排序
    ↓
【生成回答】根据路由类型选择对应的生成策略
    ↓
流式输出结果
```

## 核心模块说明

### DataPreparationModule
- 加载JSON维基百科数据
- 递归字符文本分块
- 维护父子文档映射关系

### IndexConstructionModule
- 初始化DashScope嵌入模型
- 构建FAISS向量索引
- 支持索引保存与加载

### RetrievalOptimizationModule
- 向量相似度检索
- BM25关键词检索
- RRF（Reciprocal Rank Fusion）重排序
- 元数据过滤检索

### GenerationIntegrationModule
- 查询智能重写
- 问题类型路由分类
- 三种回答生成策略
- 全流式输出生成

## 技术栈

- **LangChain** - LLM应用开发框架
- **FAISS** - Meta开源向量数据库
- **DashScope** - 阿里云百炼大模型服务
- **Python 3.7+**

## License

MIT
