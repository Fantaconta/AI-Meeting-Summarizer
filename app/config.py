from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "postgresql+psycopg://meetings:meetings@localhost:5432/meetings"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"          # summaries, decisions, action items
    groq_whisper_model: str = "whisper-large-v3-turbo"   # speech-to-text
    llm_chunk_words: int = 2500  # pasted transcripts longer than this are analyzed in sections
    upload_dir: str = "uploads"
    chunk_seconds: int = 600     # recordings are cut into pieces of this length
    max_retries: int = 3


settings = Settings()
