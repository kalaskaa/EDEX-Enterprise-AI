from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config=SettingsConfigDict(env_file='.env',extra='ignore')
    aws_region:str='us-east-1'
    aws_access_key_id:str=''
    aws_secret_access_key:str=''
    s3_bucket:str=''
    database_url:str=''  # Render PostgreSQL External Database URL
    #bedrock_embed_model:str='amazon.titan-embed-text-v2:0'
    #bedrock_chat_model:str='amazon.nova-lite-v1:0'
    groq_api_key:str=''
    groq_chat_model:str='openai/gpt-oss-120b'
    hf_token:str=''
    hf_embed_model:str='BAAI/bge-m3'
    embed_model_path:str=''  # local folder with bge-m3 (e.g. C:\hf-models\bge-m3); empty = download from Hub
    embed_dim:int=1024            # bge-m3 is also 1024, so this stays the same
    max_upload_bytes:int=10485760
    pinecone_api_key:str=''
    pinecone_index_name:str='edex-bge-m3-index'
    pinecone_cloud:str='aws'
    pinecone_region:str='us-east-1'
    pinecone_ready_timeout:int=180
    min_relevance:float=0.55  # bge-m3: unrelated text scores ~0.45-0.50, related ~0.7+
    hitl_enabled:bool=True
    memory_turns:int=6


@lru_cache
def settings() -> Settings:
    return Settings()