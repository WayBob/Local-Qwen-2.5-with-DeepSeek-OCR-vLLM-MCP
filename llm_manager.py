"""
LLM Manager - 管理本地vLLM和云端API模型

支持两种LLM来源：
1. 本地vLLM部署 - 使用ChatOpenAI(base_url)
2. 云端API提供商 - 使用init_chat_model

环境变量要求（云端API）：
- OPENAI_API_KEY: OpenAI API密钥
- ANTHROPIC_API_KEY: Anthropic API密钥  
- GOOGLE_API_KEY: Google API密钥
- DEEPSEEK_API_KEY: DeepSeek API密钥
- XAI_API_KEY: xAI API密钥
"""

import json
import os
import pathlib
from typing import Optional
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

# Load environment variables from .env file
load_dotenv()


# Define paths relative to this file
current_dir = pathlib.Path(__file__).resolve().parent
MODELS_CONFIG_PATH = current_dir / "models_config.json"


def load_models_config():
    """Load models configuration from JSON file"""
    if not MODELS_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Models configuration file not found: {MODELS_CONFIG_PATH}\n"
            "Please create models_config.json"
        )
    
    with open(MODELS_CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    return config.get("models", [])


def get_llm(model_config: dict, temperature: Optional[float] = None) -> BaseChatModel:
    """
    Factory function to create LLM instance based on model configuration
    
    Args:
        model_config: Model configuration dict from models_config.json
        temperature: Optional temperature override (default: 0.7)
    
    Returns:
        BaseChatModel instance that can be used with LangGraph
        
    Examples:
        >>> config = {"type": "vllm", "config": {"base_url": "...", "model": "..."}}
        >>> llm = get_llm(config)
        >>> response = llm.invoke("Hello")
    """
    model_type = model_config.get("type")
    temp = temperature if temperature is not None else 0.7
    
    if model_type == "vllm":
        # Local vLLM deployment - use ChatOpenAI with custom base_url
        config = model_config.get("config", {})
        base_url = config.get("base_url")
        model_name = config.get("model")
        
        if not base_url or not model_name:
            raise ValueError(
                f"vLLM model config must include 'base_url' and 'model'. "
                f"Got: {config}"
            )
        
        print(f"  🔗 Connecting to vLLM: {base_url}")
        print(f"  📦 Model: {model_name}")
        
        return ChatOpenAI(
            base_url=base_url,
            api_key="dummy",  # vLLM doesn't require real API key
            model=model_name,
            temperature=temp
        )
    
    elif model_type == "api":
        # Cloud API provider - use init_chat_model for unified interface
        provider = model_config.get("provider")
        model_name = model_config.get("model")
        
        if not provider or not model_name:
            raise ValueError(
                f"API model config must include 'provider' and 'model'. "
                f"Got: {model_config}"
            )
        
        # Special handling for Gemini 3 temperature
        # Google recommends temperature=1.0 for Gemini 3 reasoning capabilities
        if "gemini-3" in model_name:
            temp = 1.0
            print(f"  🌡️  Adjusting temperature to 1.0 for Gemini 3 (recommended)")
        
        # Check if API key is available
        api_key_map = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "google_genai": "GOOGLE_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
            "xai": "XAI_API_KEY"
        }
        
        required_key = api_key_map.get(provider)
        if required_key and not os.getenv(required_key):
            raise ValueError(
                f"❌ API key not found for {provider}.\n"
                f"   Please set {required_key} in your .env file.\n"
                f"   Example: {required_key}=sk-..."
            )
        
        print(f"  ☁️  Using {provider} API")
        print(f"  📦 Model: {model_name}")
        print(f"  🔑 API Key: {required_key} (loaded from .env)")
        
        try:
            return init_chat_model(
                model=model_name,
                model_provider=provider,
                temperature=temp
            )
        except ImportError as e:
            raise ImportError(
                f"Failed to initialize {provider} model. "
                f"Please install: uv add langchain-{provider}\n"
                f"Error: {e}"
            )
    
    else:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Expected 'vllm' or 'api'"
        )


def select_model_interactive(models: list) -> dict:
    """
    Interactive model selection
    
    Args:
        models: List of model configurations
        
    Returns:
        Selected model configuration dict
    """
    print("\n" + "="*60)
    print("📋 Please select a Language Model:")
    print("="*60)
    
    for i, model in enumerate(models, 1):
        model_type = model.get("type", "unknown")
        type_emoji = "🖥️ " if model_type == "vllm" else "☁️ "
        print(f"  {i:2d}. {type_emoji} {model['name']}")
    
    print("="*60)
    
    while True:
        try:
            choice = input(f"Enter your choice (1-{len(models)}): ").strip()
            choice_num = int(choice)
            
            if 1 <= choice_num <= len(models):
                return models[choice_num - 1]
            else:
                print(f"❌ Invalid choice. Please enter a number between 1 and {len(models)}.")
        except ValueError:
            print("❌ Invalid input. Please enter a number.")
        except (EOFError, KeyboardInterrupt):
            print("\n❌ Selection cancelled.")
            raise


def create_system_prompt() -> str:
    """Create default system prompt for the agent"""
    return (
        "You are a helpful AI assistant named sleepsheep with access to various tools. "
        "Use the available tools when necessary to help users accomplish their tasks. "
        "Always provide clear explanations of your actions and results.\n\n"
        "Response Language:\n"
        "- ALWAYS respond in the English.\n"
        "- If the user speaks Japanese, reply in Japanese. If they speak English, reply in English.\n\n"
        "Important guidelines for using tools:\n"
        "- Read tool descriptions carefully before calling them\n\n"
        "Weather queries:\n"
        "- For Chinese cities (北京, 上海, 西安, etc.): Use 'maps_weather' with Chinese city name\n"
        "- For non-Chinese cities (Tokyo, New York, Paris, etc.): Use 'get-weather' with English city name\n\n"
        "Location search:\n"
        "- 'maps_' tools (like maps_text_search) are strictly for locations INSIDE China.\n"
        "- For international locations (outside China): Do NOT use 'maps_' tools as they will return incorrect results. Instead, rely on your internal knowledge or other available tools.\n"
        "- For locations inside China: Use 'maps_text_search' to find places and verifying locations.\n\n"
        "Image Processing / OCR:\n"
        "- If the user asks to list samples or choose a file, call 'list_ocr_samples'.\n"
        "- If the user provides a LOCAL file path (e.g., '/Users/...' or 'receipt.png'):\n"
        "  - Call 'process_local_image_for_ocr' with the file path.\n"
        "  - This tool AUTOMATICALLY handles reading, converting (including HEIC), and OCR.\n"
        "  - DO NOT refuse HEIC files; they are supported.\n"
        "- If the user provides a remote URL (http/https), you can't use the local tool. (Currently only local file flow is optimized).\n\n"
        "General:\n"
        "- When a tool returns data, carefully analyze it and present key information to the user\n"
        "- If a tool call fails, try a different tool or approach"
    )


if __name__ == '__main__':
    """Test the LLM manager"""
    print("--- Testing LLM Manager ---\n")
    
    try:
        # Load models
        models = load_models_config()
        print(f"✅ Loaded {len(models)} models from config\n")
        
        for model in models:
            print(f"  - {model['name']} (type: {model['type']})")
        
        # Test interactive selection
        print("\n--- Testing Interactive Selection ---")
        selected = select_model_interactive(models)
        print(f"\n✅ Selected: {selected['name']}")
        
        # Test LLM creation
        print("\n--- Testing LLM Creation ---")
        llm = get_llm(selected)
        print(f"✅ Created LLM instance: {type(llm).__name__}")
        
        # Test simple invocation (if not vLLM or API key is set)
        if selected['type'] == 'vllm':
            print("\n--- Testing vLLM Connection ---")
            try:
                response = llm.invoke("Hello, are you working?")
                print(f"✅ vLLM Response: {response.content[:100]}...")
            except Exception as e:
                print(f"⚠️  vLLM connection test failed: {e}")
                print("   This is expected if vLLM server is not running")
        
    except Exception as e:
        import traceback
        print(f"❌ Error: {e}")
        traceback.print_exc()

