# Clinical Pathway Deviation Archaeology（临床路径偏离考古学）

## Project Overview (English)

A Python tool that analyzes clinical pathway deviations to discover what standard pathways don't cover. Instead of checking compliance, it learns FROM deviations — clustering deviation patterns and using LLM to generate insights about edge cases and knowledge gaps in standard care protocols.

Key capabilities:
- **Deviation Data Loading**: CSV and database (SQLAlchemy) support with built-in validation
- **Deviation Encoding**: TF-IDF text encoding + categorical encoding + numerical encoding
- **Smart Clustering**: DBSCAN (density-based) + KMeans with auto-tuning and silhouette evaluation
- **Cluster Validation**: Automated clinical coherence checks (min cluster size, outlier ratio, purity)
- **LLM Insight Generation**: Generate clinical insights, pathway gap descriptions, and update recommendations for each deviation cluster
- **Multi-format Reports**: Text (ASCII tables), JSON, HTML (interactive charts)
- **Anti-pattern Detection**: Identify harmful deviation patterns (dangerous drug substitutions, critical step skips)
- **Exploratory Analysis**: Pathway deviation rate ranking, temporal trends, severity heatmaps, outlier patient analysis
- **CLI Interface**: Complete command-line analysis workflow
- **Web UI**: Streamlit interactive visualization interface
- **REST API**: FastAPI async analysis endpoints

## 项目概述

临床路径偏离考古学是一个 Python 工具，用于分析临床路径偏离数据，发现标准路径未覆盖的边缘案例。与传统的合规检查不同，它从偏离行为中学习——通过对偏离模式进行聚类，并使用 LLM 生成关于标准护理协议中的边缘案例和知识缺口的洞察。

## 核心功能

- **偏离数据加载**：支持 CSV 和数据库（SQLAlchemy）加载，内置数据验证
- **偏离编码**：TF-IDF 文本编码 + 类别编码 + 数值编码组合特征矩阵
- **智能聚类**：DBSCAN（密度聚类）+ KMeans，支持自动调参和轮廓系数评估
- **聚类验证**：自动化临床合理性检查（最小簇大小、离群比例、纯度）
- **LLM 洞察生成**：对每个偏离簇生成临床洞察、路径缺口描述、更新建议
- **多格式报告**：文本（ASCII 表格）、JSON、HTML（交互式图表）
- **反模式检测**：识别危险药物替代、关键步骤跳过等有害偏离模式
- **探索性分析**：路径偏离率排名、时间趋势、严重度热图、离群患者分析
- **CLI 界面**：完整的命令行分析流程
- **Web UI**：Streamlit 交互式可视化界面
- **REST API**：FastAPI 异步分析接口

## 技术栈

- Python 3.11+
- pandas, scikit-learn（数据处理与聚类）
- openai / anthropic（LLM 洞察生成）
- sqlalchemy（数据库支持）
- fastapi + uvicorn（REST API）
- streamlit（Web UI）
- matplotlib, seaborn（可视化）
- jinja2（模板渲染）

## 目录结构

```
pathway-archaeology/
├── src/                    # 源代码
│   ├── __init__.py
│   ├── __main__.py         # CLI 入口
│   ├── cli.py             # 命令行界面
│   ├── config.py          # 配置管理
│   ├── data_loader.py     # 数据加载模块
│   ├── encoder.py         # 偏离编码模块
│   ├── clusterer.py       # 聚类模块
│   ├── llm_analyzer.py    # LLM 分析模块
│   ├── pipeline.py        # 核心分析流程
│   ├── reporter.py        # 报告生成模块
│   └── anti_patterns.py   # 反模式检测
├── api/                   # FastAPI 服务
│   └── main.py
├── templates/             # 模板文件
│   ├── *.json            # 临床路径模板
│   ├── llm_prompts.j2    # LLM 提示模板
│   └── deviation_report.j2
├── data/                  # 数据目录
│   └── sample_deviations.csv
├── tests/                # 测试文件
├── streamlit_app.py      # Web UI 入口
├── requirements.txt      # 依赖列表
├── .env.example          # 环境变量示例
└── .gitignore
```

## 安装

```bash
# 克隆项目
git clone <repo_url>
cd pathway-archaeology

# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or
.venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env 填入 API 密钥
```

## 快速开始

### CLI 分析

```bash
# 分析偏离数据
python -m src analyze --data data/sample_deviations.csv --output output/

# 指定 LLM 模型
python -m src analyze --data data/sample_deviations.csv --model gpt-4 --validate

# 生成多格式报告
python -m src analyze --data data/sample_deviations.csv --output output/ --format text,json,html

# 仅使用缓存结果生成报告
python -m src report --cached-results output/cache/ --format html --output report.html
```

### Web UI

```bash
streamlit run streamlit_app.py
# 访问 http://localhost:8501
```

### API 服务

```bash
# 启动 API 服务
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
# 访问 http://localhost:8000/docs 查看 Swagger 文档

# Docker 部署
docker-compose up
```

## 配置参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| LLM_MODEL | LLM 模型名称 | gpt-4 |
| LLM_TEMPERATURE | LLM 温度参数 | 0.7 |
| EMBEDDING_MODEL | 文本嵌入模型 | text-embedding-3-small |
| DBSCAN_EPS | DBSCAN 邻域半径 | 0.5 |
| DBSCAN_MIN_SAMPLES | DBSCAN 最小样本数 | 5 |
| REPORT_FORMAT | 报告格式 | text,json,html |

## 数据格式

### 偏离记录 CSV 列

- `patient_id`：患者ID
- `pathway_id`：路径ID
- `pathway_name`：路径名称（如：社区获得性肺炎）
- `deviation_type`：偏离类型（skip/replace/delay/early）
- `deviation_step`：偏离步骤
- `deviation_reason_free_text`：偏离原因（自由文本）
- `severity`：严重程度（1-5）
- `outcome`：患者结局
- `timestamp`：时间戳

## 临床路径模板

模板定义每个路径的标准步骤、预期 duration 和可接受偏离规则。JSON 格式：

```json
{
  "pathway_name": "社区获得性肺炎",
  "standard_steps": ["入院评估", "抗生素治疗", "影像复查", "出院评估"],
  "expected_duration_days": 7,
  "deviation_tolerance_rules": {
    "delay": {"max_days": 2},
    "early_discharge": {"warning_threshold": 0.3}
  }
}
```

## 开发

```bash
# 运行测试
pytest tests/

# 代码检查
python -m pytest tests/ -v
```

## 贡献指南

欢迎贡献代码！请遵循以下步骤：

### 提交问题

- 使用 GitHub Issues 提交 bug 报告或功能请求
- 描述问题时请提供尽可能多的细节（Python 版本、操作系统、错误日志等）

### 提交代码

1. Fork 本项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建 Pull Request

### 代码规范

- 遵循 PEP 8 代码规范
- 使用有意义的变量和函数命名
- 为新功能添加单元测试
- 确保所有测试通过后再提交 PR

### 测试覆盖率

```bash
# 运行完整测试套件
pytest tests/ -v --cov=src --cov-report=html

# 查看覆盖率报告
open htmlcov/index.html  # Linux/Mac
start htmlcov/index.html  # Windows
```

## 许可证

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
