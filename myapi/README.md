# MyAPI

FastAPI RESTful API 项目

## 项目结构

```
myapi/
├── app/
│   ├── api/          # API路由
│   │   ├── endpoints # 具体接口
│   │   └── deps      # 依赖注入
│   ├── core/         # 核心配置
│   ├── models/       # 数据库模型
│   ├── schemas/      # Pydantic模型
│   ├── services/     # 业务逻辑
│   └── utils/        # 工具函数
├── scripts/          # 脚本
├── tests/            # 测试
├── docs/             # 文档
└── requirements.txt
```

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 运行
uvicorn app.main:app --reload

# 测试
pytest
```

## API文档

启动后访问: http://localhost:8000/docs