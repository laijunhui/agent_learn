import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from app.config import settings

def get_model(
    model: str = None,
    temperature: int = 1,
    max_tokens: int = 2048,
    **kwargs
) -> ChatOpenAI:
    """获取语言模型实例"""
    model_name = model or settings.minimax_model
    api_key = settings.minimax_api_key
    base_url = settings.minimax_base_url

    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
        base_url=base_url,
        **kwargs
    )

# Default model instance
default_model = get_model()
