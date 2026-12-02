<div align="center">

# 🎯 启航者 AI — 智能学习导航助手

**集 RAG 知识问答、对话式机器学习实验与个性化学习路径规划于一体的全栈 AI 教学平台 🚀**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![Flask](https://img.shields.io/badge/Flask-2.3.3-000000?style=flat-square&logo=flask&logoColor=white)](app.py)
[![LangChain](https://img.shields.io/badge/LangChain-RAG%20%2B%20Agent-1C3C3C?style=flat-square)](rag_core.py)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-F59E0B?style=flat-square)](config.py)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](ml_models.py)
[![Baidu ERNIE](https://img.shields.io/badge/LLM-Baidu%20AI%20Studio%20ERNIE-2932E1?style=flat-square&logo=baidu&logoColor=white)](baidu_llm.py)

[✨ 核心亮点](#-项目背景与核心亮点) · [🏗️ 系统架构](#-系统全景架构) · [🔬 技术模块](#-主要技术模块) · [🏁 快速上手](#-新手快速上手) · [📚 术语表](#-机器学习术语速查--faq) · [📖 详细文档](项目介绍文档.md)

</div>

---

## ✨ 项目背景与核心亮点

- 🧠 **RAG + ML 深度融合**：将检索增强生成（RAG）与 `scikit-learn` 多模型机器学习引擎结合，既能查知识库问答，也能直接训练与评估模型。
- 💬 **对话式 AI 实验体验**：在 Web 工作台用自然语言驱动数据预览、模型训练、多模型对比、集成学习与预测可视化。
- 🗺️ **个性化学习路径规划**：基于知识图谱（`data/knowledge/knowledge_graph.json`）与拓扑排序算法，结合用户先验基础与每周学习时长自动规划学习路线。
- 📊 **可解释与多模型集成**：覆盖线性/逻辑回归、KNN、决策树、随机森林、SVM、朴素贝叶斯、K-Means 以及 Voting / Stacking 集成学习，并提供可视化结果解释。
- 🧩 **前后端模块化架构**：Flask REST API + Chart.js 交互式前端界面，开箱附带多组公开教学样例数据集（`data/samples/`）。

---

## 🏗️ 系统全景架构

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-zh-light.svg" />
    <img src="docs/assets/architecture-zh-light.svg" alt="启航者 AI 系统架构图" width="100%" />
  </picture>
</p>

<p align="center"><sub>自动适配 GitHub 深色 / 浅色模式</sub></p>

---

## 🔬 主要技术模块

| 模块 | 核心文件 | 功能说明 |
| :--- | :--- | :--- |
| 🌐 **Web 服务与接口** | [`app.py`](app.py) · [`ml_api_endpoints.py`](ml_api_endpoints.py) · [`templates/index.html`](templates/index.html) | Flask 后端路由、文件上传、模型管理、学习路径 API 与响应式 Chart.js 前端 |
| 📚 **RAG 智能问答** | [`rag_core.py`](rag_core.py) · [`rag_core_enhanced.py`](rag_core_enhanced.py) · [`baidu_llm.py`](baidu_llm.py) | 基于 LangChain + ChromaDB + 百度 AI Studio（`ernie-4.5-turbo-128k` / `bge-large-zh`）的文档语义检索与问答 |
| 🤖 **ML 代理与实验室** | [`ml_agents.py`](ml_agents.py) · [`ml_models.py`](ml_models.py) · [`tech_lab.py`](tech_lab.py) · [`ml_predictor.py`](ml_predictor.py) | 自然语言驱动模型训练、特征分析（[`feature_analysis.py`](feature_analysis.py)）、Voting/Stacking 集成与推理预测 |
| 🧭 **学习路径规划** | [`learning_planner.py`](learning_planner.py) · [`data/knowledge/knowledge_graph.json`](data/knowledge/knowledge_graph.json) | 拓扑排序 + 先验知识过滤，按目标与每周学时生成个性化学习计划并追踪进度 |
| 📊 **内置样例数据** | [`data/samples/`](data/samples/README.md) · `北京市空气质量数据.xlsx` · `离婚诉讼文本.json` | 覆盖回归、分类、聚类、情感分析与中文文本分类等教学实验场景 |

<details>
<summary><strong>🧩 点击展开核心入口代码片段</strong></summary>

```python
# rag_core.py — RAG 问答入口
class RAGSystem:
    def query_rag(self, question: str) -> Dict[str, Any]:
        result = self.qa_chain.invoke({"query": question})
        return self.format_response(result)

# ml_agents.py — 机器学习代理
class MLAgent:
    def query_ml_agent(self, question: str) -> Dict[str, Any]:
        result = self.agent.run(question)
        return self.enhance_with_visualization(result)

# learning_planner.py — 个性化学习路径生成
def generate_learning_path(user_id, goal, prior_knowledge, weekly_hours):
    modules = build_learning_path(goal, prior_knowledge)
    total_hours = sum(m["estimated_hours"] for m in modules)
    return {"modules": modules, "total_hours": total_hours}
```

</details>

---

## 🏁 新手快速上手

### 1. 克隆仓库并配置环境变量

```bash
git clone https://github.com/YOIMIYA66/Machine-Learning.git
cd Machine-Learning
cp .env.example .env
```

编辑 `.env`，填入你自己的百度飞桨 AI Studio Access Token（**切勿提交 `.env` 到 Git**）：

```dotenv
AI_STUDIO_API_KEY=your_baidu_aistudio_api_key_here
```

### 2. 安装依赖并准备知识库（可选）

```bash
pip install -r requirements.txt
```

如需启用本地文档 RAG 检索，可将你自己的 `.md` / `.txt` / `.pdf` / `.docx` 学习资料放入 [`knowledge_base/`](knowledge_base/README.md)，首次运行或点击界面重建按钮会自动生成本地向量库 `chroma_db/`。

### 3. 启动服务

```bash
python run_app.py
```

打开浏览器访问 **`http://localhost:5000`**，即可体验「学习导航」「数据与模型」「技术实验室」功能！

### 💬 示例提问

- 🎯 *"我想零基础学深度学习，每周 10 小时，帮我制定学习路径"*
- 📈 *"加载 `air_data.csv`，使用随机森林预测 PM2.5 并展示特征重要性"*
- 🧪 *"对比逻辑回归与决策树在空气质量分类上的准确率"*

---

## 🌟 项目亮点对比

| 特性 | 启航者 AI 🎯 | 传统 ML 练习脚本 |
| :--- | :---: | :---: |
| RAG 知识问答 + ML 实验融合 | ✅ | ❌ |
| 自然语言对话式驱动训练与预测 | ✅ | ❌ |
| 知识图谱个性化学习路径 | ✅ | ❌ |
| 多模型对比与 Voting/Stacking 集成 | ✅ | 部分 |
| 可视化图表与交互式 Web 界面 | ✅ | ❌ |

---

## 📚 机器学习术语速查 & FAQ

<details>
<summary><strong>📖 点击展开精选术语表与常见启动问题</strong></summary>

### 术语速查
| 术语 | 通俗解释 |
| :--- | :--- |
| **RAG** | 检索增强生成：先从向量知识库找依据，再交给大模型生成回答 |
| **向量嵌入 (Embedding)** | 将文本转为高维数字向量，用于计算语义相似度 |
| **LLM** | 大语言模型（本项目默认接入百度 ERNIE 系列） |
| **集成学习 (Ensemble)** | 组合多个基模型（投票法 / 堆叠法）以提升泛化与准确率 |
| **拓扑排序** | 确保前置基础课程始终排在进阶主题之前的图算法 |

### 常见问题
- **API 调用失败**：检查根目录 `.env` 是否已配置有效的 `AI_STUDIO_API_KEY`（参考 [`.env.example`](.env.example)）。
- **首次 RAG 检索为空**：请先向 `knowledge_base/` 放入学习文档并触发向量库构建。
- **Chart.js 图表未加载**：检查网络连通性或刷新页面确保前端资源完整加载。

</details>

---

📘 更详细的系统设计、接口说明与测试指引请参阅 [`项目介绍文档.md`](项目介绍文档.md) 与 [`run_test_guide.md`](run_test_guide.md)。
