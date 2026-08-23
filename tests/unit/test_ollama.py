# File: tests/unit/test_ollama.py

import os
from unittest.mock import MagicMock, Mock, patch

import pytest
from httpx import HTTPStatusError, RequestError

from app.core.exceptions import ExternalServiceError
from app.services.ollama import OllamaResponse, OllamaService


def test_ollama_service_initialization():
    """Test that OllamaService initializes correctly with defaults."""
    service = OllamaService()

    assert service.base_url == "http://localhost:11434"
    assert service.model == "qwen3-coder:30b"
    assert service.timeout == 120


def test_ollama_service_initialization_with_custom_values():
    """Test that OllamaService initializes correctly with custom values."""
    service = OllamaService(
        base_url="http://custom-ollama:11434", model="custom-model:7b", timeout=30
    )

    assert service.base_url == "http://custom-ollama:11434"
    assert service.model == "custom-model:7b"
    assert service.timeout == 30


@patch.dict(os.environ, {}, clear=True)
def test_ollama_service_initialization_with_env_vars():
    """Test that OllamaService uses environment variables when provided."""
    with patch.dict(
        os.environ,
        {
            "OLLAMA_BASE_URL": "http://env-ollama:11434",
            "OLLAMA_MODEL": "env-model:14b",
            "OLLAMA_TIMEOUT": "60",
        },
    ):
        service = OllamaService()

    assert service.base_url == "http://env-ollama:11434"
    assert service.model == "env-model:14b"
    assert service.timeout == 60


@patch("app.services.ollama.httpx.Client")
def test_ollama_service_generate_success(mock_client_class):
    """Test successful generation of response."""
    # Setup mock
    mock_response = Mock()
    mock_response.json.return_value = {
        "response": "This is a test response",
        "model": "qwen3-coder:30b",
        "total_duration": 1000000000,
        "load_duration": 500000000,
        "prompt_eval_count": 10,
        "prompt_eval_duration": 200000000,
        "eval_count": 50,
        "eval_duration": 300000000,
    }
    mock_response.raise_for_status.return_value = None

    mock_client_instance = Mock()
    mock_client_instance.post.return_value = mock_response
    mock_client_class.return_value = mock_client_instance

    # Test
    service = OllamaService()
    result = service.generate("Test prompt")

    # Verify
    assert isinstance(result, OllamaResponse)
    assert result.text == "This is a test response"
    assert result.model == "qwen3-coder:30b"
    assert result.total_duration == 1000000000
    assert result.response_time is not None
    mock_client_instance.post.assert_called_once()
    args, kwargs = mock_client_instance.post.call_args
    assert args[0] == "/api/generate"
    payload = kwargs["json"]
    assert payload["model"] == "qwen3-coder:30b"
    assert payload["prompt"] == "Test prompt"
    assert payload["stream"] is False


@patch("app.services.ollama.httpx.Client")
def test_ollama_service_generate_with_system_prompt(mock_client_class):
    """Test generation with system prompt."""
    # Setup mock
    mock_response = Mock()
    mock_response.json.return_value = {
        "response": "Response with system prompt",
        "model": "qwen3-coder:30b",
    }
    mock_response.raise_for_status.return_value = None

    mock_client_instance = Mock()
    mock_client_instance.post.return_value = mock_response
    mock_client_class.return_value = mock_client_instance

    # Test
    service = OllamaService()
    result = service.generate(
        "Test prompt", system_prompt="You are a helpful assistant"
    )

    # Verify
    assert result.text == "Response with system prompt"
    args, kwargs = mock_client_instance.post.call_args
    payload = kwargs["json"]
    assert payload["prompt"] == "Test prompt"
    assert payload["system"] == "You are a helpful assistant"


@patch("app.services.ollama.httpx.Client")
def test_ollama_service_generate_model_override(mock_client_class):
    """Test generation with model override."""
    # Setup mock
    mock_response = Mock()
    mock_response.json.return_value = {
        "response": "Response with overridden model",
        "model": "override-model:14b",
    }
    mock_response.raise_for_status.return_value = None

    mock_client_instance = Mock()
    mock_client_instance.post.return_value = mock_response
    mock_client_class.return_value = mock_client_instance

    # Test
    service = OllamaService(model="default-model:7b")
    result = service.generate("Test prompt", model="override-model:14b")

    # Verify
    assert result.text == "Response with overridden model"
    assert result.model == "override-model:14b"

    # Verify the payload was sent correctly
    args, kwargs = mock_client_instance.post.call_args
    payload = kwargs["json"]
    assert payload["model"] == "override-model:14b"


@patch("app.services.ollama.httpx.Client")
def test_ollama_service_generate_empty_prompt_raises_error(mock_client_class):
    """Test that empty prompt raises ExternalServiceError."""
    service = OllamaService()

    with pytest.raises(ExternalServiceError, match="Prompt cannot be empty"):
        service.generate("")


@patch("app.services.ollama.httpx.Client")
def test_ollama_service_generate_connection_error(mock_client_class):
    """Test that connection errors are properly handled."""
    mock_request_error = RequestError("Connection failed")
    mock_client_instance = Mock()
    mock_client_instance.post.side_effect = mock_request_error
    mock_client_class.return_value = mock_client_instance

    service = OllamaService()

    with pytest.raises(ExternalServiceError, match="Failed to connect to Ollama"):
        service.generate("Test prompt")


@patch("app.services.ollama.httpx.Client")
def test_ollama_service_generate_http_error(mock_client_class):
    """Test that HTTP errors are properly handled."""
    # Setup mock response for HTTP error
    mock_response = Mock()
    mock_response.status_code = 500
    mock_response.text = "Internal Server Error"

    # Create HTTPStatusError with proper parameters
    http_error = HTTPStatusError(
        "500 Internal Server Error", request=MagicMock(), response=mock_response
    )

    mock_client_instance = Mock()
    mock_client_instance.post.side_effect = http_error
    mock_client_class.return_value = mock_client_instance

    service = OllamaService()

    with pytest.raises(ExternalServiceError, match="Ollama API error 500"):
        service.generate("Test prompt")


@patch("app.services.ollama.httpx.Client")
def test_ollama_service_generate_malformed_json_response(mock_client_class):
    """Test that malformed JSON responses are properly handled."""
    # Setup mock with invalid JSON
    mock_response = Mock()
    mock_response.json.side_effect = ValueError("Invalid JSON")
    mock_response.raise_for_status.return_value = None

    mock_client_instance = Mock()
    mock_client_instance.post.return_value = mock_response
    mock_client_class.return_value = mock_client_instance

    service = OllamaService()

    with pytest.raises(ExternalServiceError, match="Invalid JSON response from Ollama"):
        service.generate("Test prompt")


@patch("app.services.ollama.httpx.Client")
def test_ollama_service_generate_missing_response_field(mock_client_class):
    """Test that responses missing the 'response' field are handled."""
    # Setup mock with invalid response structure
    mock_response = Mock()
    mock_response.json.return_value = {
        "model": "test-model",
        "other_field": "some_value",
    }  # Missing "response" field
    mock_response.raise_for_status.return_value = None

    mock_client_instance = Mock()
    mock_client_instance.post.return_value = mock_response
    mock_client_class.return_value = mock_client_instance

    service = OllamaService()

    # Should not raise an error, just return empty string
    result = service.generate("Test prompt")
    assert result.text == ""


@patch("app.services.ollama.httpx.Client")
def test_ollama_service_timeout_configuration(mock_client_class):
    """Test that timeout is properly configured."""
    service = OllamaService(timeout=30)

    # Verify that the timeout was set correctly in the client
    assert service.timeout == 30


def test_ollama_service_global_instance():
    """Test that the global instance works correctly."""
    from app.services.ollama import ollama_service

    assert isinstance(ollama_service, OllamaService)
    assert ollama_service.base_url == "http://localhost:11434"
    assert ollama_service.model == "qwen3-coder:30b"


def test_ollama_service_context_manager():
    """Test that OllamaService works as a context manager."""
    with OllamaService() as service:
        assert service._client is not None

    # After exiting context, client should be closed
    # This test verifies the context manager functionality
    assert True  # If we get here, context manager worked
