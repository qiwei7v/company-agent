import os

class Settings:
    # 聊天推理模型配置（默认兼容 DeepSeek，也可改为 OpenAI 或硅基流动）
    LLM_API_KEY: str = os.getenv("OPENAI_API_KEY", "sk-你的真实Key")
    LLM_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
    LLM_MODEL: str = os.getenv("OPENAI_MODEL", "deepseek-chat")

    # Embedding 向量模型配置（注意：DeepSeek 官方暂不提供 Embedding 接口，可用硅基流动免费 BGE 或 OpenAI）
    EMBED_API_KEY: str = os.getenv("EMBED_API_KEY", LLM_API_KEY)
    EMBED_BASE_URL: str = os.getenv("EMBED_BASE_URL", "https://api.siliconflow.cn/v1")
    EMBED_MODEL: str = os.getenv("EMBED_MODEL", "BAAI/bge-m3")

    CHROMA_DIR: str = "./data/chroma"
    DOCS_DIR: str = "./docs"
    MAX_HISTORY_TOKENS: int = 3000  # 上下文滑动窗口最大 Token 预算

settings = Settings()