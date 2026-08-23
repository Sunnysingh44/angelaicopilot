# Ollama Service Documentation

## Purpose

The Ollama service provides a simple interface to communicate with a locally running Ollama instance. It allows sending prompts to configured models and receiving generated responses.

## Architecture

The service follows a strict separation of concerns:
- **RAG** → **Evidence** → **Prompt construction** → **Ollama interface** → **Qwen**

The Ollama interface is the final step in this chain, responsible only for communication with the LLM.

## Configuration

The service supports configuration through environment variables:

- `OLLAMA_BASE_URL`: Ollama API base URL (default: `http://localhost:11434`)
- `OLLAMA_MODEL`: Default model name (default: `qwen3-coder:30b`)
- `OLLAMA_TIMEOUT`: Request timeout in seconds (default: `120`)

## Usage

### Basic Usage

```python
from app.services.ollama import ollama_service

# Simple generation
result = ollama_service.generate("What is the capital of France?")
print(result.text)

# With system prompt
result = ollama_service.generate(
    prompt="Explain quantum computing",
    system_prompt="You are an expert in physics and computer science"
)

# Use a different model for this specific request
result = ollama_service.generate(
    prompt="Summarize this text",
    model="qwen3:14b"
)

#### Advanced Usage

# Create a custom service instance
service = OllamaService(
    base_url="http://my-ollama-server:11434",
    model="my-custom-model:7b",
    timeout=180
)

result = service.generate("My custom prompt")

# Using context manager for resource cleanup
with OllamaService() as service:
    result = service.generate("My prompt")
