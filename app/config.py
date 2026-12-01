from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "postgresql+psycopg://meetings:meetings@localhost:5432/meetings"
    llm_provider: str = "gemini"  # gemini | ollama | anthropic
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_num_ctx: int = 16384
    llm_chunk_words: int = 2500  # transcripts longer than this are summarized in chunks
    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-5-5"
    whisper_model: str = "base"
    upload_dir: str = "uploads"
    chunk_seconds: int = 600
    max_retries: int = 3


settings = Settings()
