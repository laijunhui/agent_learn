from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # MiniMax API 配置
    minimax_api_key: str = "sk-cp-IUnhs469o8JADr3vZA5lWBBHOT4Fvm5Jm_6F7YKHyMxG6-zPiq-k2hTtimuFLT7memlaX8WDdgfUmelL8giW4xpSSM4j-23WPhkriX4dAfqtougC2ckkkOs"
    minimax_model: str = "MiniMax-M2.5"
    minimax_base_url: str = "https://api.minimaxi.com/v1"

    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "ignore"


settings = Settings()