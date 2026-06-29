"""Configuration schemas with pydantic-settings and YAML support."""

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


class YamlSettingsSource(PydanticBaseSettingsSource):
    """Custom settings source for loading from YAML files."""

    def __init__(self, settings_cls: type[BaseSettings], config_path: Path | None = None):
        super().__init__(settings_cls)
        self.config_path = config_path or Path('config.yaml')

    def _expand_env_vars(self, value: Any) -> Any:
        """Recursively expand environment variables in configuration values."""
        if isinstance(value, str):
            import re

            def replacer(match):
                var_name = match.group(1)
                default_value = match.group(3) if match.group(3) is not None else ''
                return os.environ.get(var_name, default_value)

            pattern = r'\$\{([^:}]+)(:([^}]*))?\}'

            full_match = re.fullmatch(pattern, value)
            if full_match:
                result = replacer(full_match)
                if isinstance(result, str):
                    lower_result = result.lower().strip()
                    if lower_result in ('true', '1', 'yes', 'on'):
                        return True
                    elif lower_result in ('false', '0', 'no', 'off'):
                        return False
                    elif lower_result == '':
                        return None
                return result
            else:
                return re.sub(pattern, replacer, value)
        elif isinstance(value, dict):
            return {k: self._expand_env_vars(v) for k, v in value.items()}
        elif isinstance(value, list):
            return [self._expand_env_vars(item) for item in value]
        return value

    def get_field_value(self, field_name: str, field_info: Any) -> Any:
        return None

    def __call__(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return {}
        with open(self.config_path) as f:
            raw_config = yaml.safe_load(f) or {}
        return self._expand_env_vars(raw_config)


class ServerConfig(BaseModel):
    transport: str = Field(
        default='http',
        description='Transport type: http (default, recommended), stdio, or sse (deprecated)',
    )
    host: str = Field(default='0.0.0.0', description='Server host')
    port: int = Field(default=8000, description='Server port')


class OpenAIProviderConfig(BaseModel):
    api_key: str | None = None
    api_url: str = 'https://api.openai.com/v1'
    organization_id: str | None = None


class AzureOpenAIProviderConfig(BaseModel):
    api_key: str | None = None
    api_url: str | None = None
    api_version: str = '2024-10-21'
    deployment_name: str | None = None
    use_azure_ad: bool = False


class AnthropicProviderConfig(BaseModel):
    api_key: str | None = None
    api_url: str = 'https://api.anthropic.com'
    max_retries: int = 3


class GeminiProviderConfig(BaseModel):
    api_key: str | None = None
    project_id: str | None = None
    location: str = 'us-central1'


class GroqProviderConfig(BaseModel):
    api_key: str | None = None
    api_url: str = 'https://api.groq.com/openai/v1'


class VoyageProviderConfig(BaseModel):
    api_key: str | None = None
    api_url: str = 'https://api.voyageai.com/v1'
    model: str = 'voyage-3'


# ---- NEW: Bedrock Provider Configuration ----
class BedrockProviderConfig(BaseModel):
    """AWS Bedrock configuration – maps directly to your flat .env variables."""

    aws_region: str = Field(
        default='',
        alias='AWS_REGION',
        description='AWS region (e.g., us-east-2)',
    )
    aws_access_key_id: str | None = Field(
        default=None,
        alias='AWS_ACCESS_KEY_ID',
        description='AWS access key ID',
    )
    aws_secret_access_key: str | None = Field(
        default=None,
        alias='AWS_SECRET_ACCESS_KEY',
        description='AWS secret access key',
    )
    aws_session_token: str | None = Field(
        default=None,
        alias='AWS_SESSION_TOKEN',
        description='AWS session token (optional)',
    )
    model: str = Field(
        default='anthropic.claude-haiku-4-5-20251001-v1:0',
        alias='BEDROCK_MODEL',
        description='Bedrock model ID for LLM',
    )
    small_model: str = Field(
        default='anthropic.claude-haiku-4-5-20251001-v1:0',
        alias='BEDROCK_SMALL_MODEL',
        description='Bedrock small/fallback model ID',
    )
    temperature: float = Field(
        default=0.1,
        alias='BEDROCK_TEMPERATURE',
        description='Temperature for generation',
    )
    max_tokens: int = Field(
        default=4096,
        alias='BEDROCK_MAX_TOKENS',
        description='Max tokens per generation',
    )
    embedding_model: str = Field(
        default='amazon.titan-embed-text-v2:0',
        alias='BEDROCK_EMBEDDING_MODEL',
        description='Bedrock embedding model ID',
    )
    embedding_dimensions: int = Field(
        default=1024,
        alias='BEDROCK_EMBEDDING_DIMENSIONS',
        description='Embedding vector dimensions',
    )

    model_config = {
        'populate_by_name': True,   # allow both field name and alias
        'extra': 'ignore',
    }


# ---- LLM Providers Container ----
class LLMProvidersConfig(BaseModel):
    openai: OpenAIProviderConfig | None = None
    azure_openai: AzureOpenAIProviderConfig | None = None
    anthropic: AnthropicProviderConfig | None = None
    gemini: GeminiProviderConfig | None = None
    groq: GroqProviderConfig | None = None
    bedrock: BedrockProviderConfig | None = None   # <-- added


class LLMConfig(BaseModel):
    provider: str = Field(
        default='openai',
        alias='LLM_PROVIDER',          # allows setting via .env
        description='LLM provider (openai, azure_openai, anthropic, gemini, groq, bedrock)',
    )
    model: str = Field(
        default='gpt-5.5',
        alias='LLM_MODEL',
        description='Model name (overrides provider-specific model)',
    )
    temperature: float | None = Field(
        default=None,
        alias='LLM_TEMPERATURE',
        description='Temperature (optional)',
    )
    max_tokens: int = Field(
        default=4096,
        alias='LLM_MAX_TOKENS',
        description='Max tokens',
    )
    providers: LLMProvidersConfig = Field(default_factory=LLMProvidersConfig)

    model_config = {'populate_by_name': True, 'extra': 'ignore'}


# ---- Embedder Providers Container ----
class EmbedderProvidersConfig(BaseModel):
    openai: OpenAIProviderConfig | None = None
    azure_openai: AzureOpenAIProviderConfig | None = None
    gemini: GeminiProviderConfig | None = None
    voyage: VoyageProviderConfig | None = None
    bedrock: BedrockProviderConfig | None = None   # <-- added


class EmbedderConfig(BaseModel):
    provider: str = Field(
        default='openai',
        alias='EMBEDDER_PROVIDER',
        description='Embedder provider',
    )
    model: str = Field(
        default='text-embedding-3-small',
        alias='EMBEDDER_MODEL',
        description='Embedding model name',
    )
    dimensions: int = Field(
        default=1536,
        alias='EMBEDDER_DIMENSIONS',
        description='Embedding dimensions',
    )
    providers: EmbedderProvidersConfig = Field(default_factory=EmbedderProvidersConfig)

    model_config = {'populate_by_name': True, 'extra': 'ignore'}


# ---- Database Providers ----
class Neo4jProviderConfig(BaseModel):
    uri: str = 'bolt://localhost:7687'
    username: str = 'neo4j'
    password: str | None = None
    database: str = 'neo4j'
    use_parallel_runtime: bool = False


class FalkorDBProviderConfig(BaseModel):
    uri: str = 'redis://localhost:6379'
    password: str | None = None
    database: str = 'default_db'


class DatabaseProvidersConfig(BaseModel):
    neo4j: Neo4jProviderConfig | None = None
    falkordb: FalkorDBProviderConfig | None = None


class DatabaseConfig(BaseModel):
    provider: str = Field(default='falkordb', alias='DB_PROVIDER')
    providers: DatabaseProvidersConfig = Field(default_factory=DatabaseProvidersConfig)

    model_config = {'populate_by_name': True, 'extra': 'ignore'}


# ---- Graphiti Entity/Edge Types ----
class EntityTypeConfig(BaseModel):
    name: str
    description: str


class EdgeTypeConfig(BaseModel):
    name: str
    description: str


class EdgeTypeMapEntry(BaseModel):
    source: str = Field(default='Entity')
    target: str = Field(default='Entity')
    edge_types: list[str] = Field(default_factory=list)


class GraphitiAppConfig(BaseModel):
    group_id: str = Field(default='main', alias='GRAPHITI_GROUP_ID')
    episode_id_prefix: str | None = Field(default='', alias='GRAPHITI_EPISODE_PREFIX')
    user_id: str = Field(default='mcp_user', alias='GRAPHITI_USER_ID')
    entity_types: list[EntityTypeConfig] = Field(default_factory=list)
    edge_types: list[EdgeTypeConfig] = Field(default_factory=list)
    edge_type_map: list[EdgeTypeMapEntry] = Field(default_factory=list)

    def model_post_init(self, __context) -> None:
        if self.episode_id_prefix is None:
            self.episode_id_prefix = ''

    model_config = {'populate_by_name': True, 'extra': 'ignore'}


# ---- Main GraphitiConfig ----
class GraphitiConfig(BaseSettings):
    server: ServerConfig = Field(default_factory=ServerConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    graphiti: GraphitiAppConfig = Field(default_factory=GraphitiAppConfig)

    destroy_graph: bool = Field(default=False, alias='DESTROY_GRAPH_ON_STARTUP')

    model_config = SettingsConfigDict(
        env_prefix='',
        env_nested_delimiter='__',
        case_sensitive=False,
        extra='ignore',
        populate_by_name=True,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        config_path = Path(os.environ.get('CONFIG_PATH', 'config/config.yaml'))
        yaml_settings = YamlSettingsSource(settings_cls, config_path)
        return (init_settings, env_settings, yaml_settings, dotenv_settings)

    def apply_cli_overrides(self, args) -> None:
        if hasattr(args, 'transport') and args.transport:
            self.server.transport = args.transport
        if hasattr(args, 'host') and args.host:
            self.server.host = args.host
        if hasattr(args, 'port') and args.port is not None:
            self.server.port = args.port

        if hasattr(args, 'llm_provider') and args.llm_provider:
            self.llm.provider = args.llm_provider
        if hasattr(args, 'model') and args.model:
            self.llm.model = args.model
        if hasattr(args, 'temperature') and args.temperature is not None:
            self.llm.temperature = args.temperature

        if hasattr(args, 'embedder_provider') and args.embedder_provider:
            self.embedder.provider = args.embedder_provider
        if hasattr(args, 'embedder_model') and args.embedder_model:
            self.embedder.model = args.embedder_model

        if hasattr(args, 'database_provider') and args.database_provider:
            self.database.provider = args.database_provider

        if hasattr(args, 'group_id') and args.group_id:
            self.graphiti.group_id = args.group_id
        if hasattr(args, 'user_id') and args.user_id:
            self.graphiti.user_id = args.user_id
