from unittest.mock import MagicMock, patch

import pytest

from src.models.conversation import Conversation, Message, Role
from src.services.llm import GeminiLLMService


class TestConversation:
    def test_add_message(self) -> None:
        convo = Conversation()
        convo.add(Role.USER, "Hello")
        assert len(convo.messages) == 1
        assert convo.messages[0].role == Role.USER
        assert convo.messages[0].content == "Hello"

    def test_max_history_truncation(self) -> None:
        convo = Conversation(max_history=3)
        for i in range(5):
            convo.add(Role.USER, f"msg {i}")
        assert len(convo.messages) == 3
        assert convo.messages[0].content == "msg 2"
        assert convo.messages[-1].content == "msg 4"

    def test_to_gemini_contents_excludes_system(self) -> None:
        convo = Conversation()
        convo.add(Role.SYSTEM, "system prompt")
        convo.add(Role.USER, "hello")
        convo.add(Role.ASSISTANT, "hi")

        contents = convo.to_gemini_contents()
        assert len(contents) == 2
        assert contents[0]["role"] == "user"
        assert contents[1]["role"] == "assistant"

    def test_to_gemini_contents_format(self) -> None:
        convo = Conversation()
        convo.add(Role.USER, "test")
        contents = convo.to_gemini_contents()
        assert contents[0] == {"role": "user", "parts": [{"text": "test"}]}

    def test_clear(self) -> None:
        convo = Conversation()
        convo.add(Role.USER, "hello")
        convo.clear()
        assert len(convo.messages) == 0


class TestGeminiLLMService:
    @patch("src.services.llm.genai.Client")
    def test_generate_basic(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.text = "I'm doing well, thanks!"
        mock_client.models.generate_content.return_value = mock_response

        llm = GeminiLLMService(api_key="test-key", system_instruction="Be helpful.")
        result = llm.generate("How are you?")

        assert result == "I'm doing well, thanks!"
        mock_client.models.generate_content.assert_called_once()

    @patch("src.services.llm.genai.Client")
    def test_generate_adds_to_conversation(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.text = "Reply"
        mock_client.models.generate_content.return_value = mock_response

        llm = GeminiLLMService(api_key="test-key")
        llm.generate("Hello")

        assert len(llm.conversation.messages) == 2
        assert llm.conversation.messages[0].role == Role.USER
        assert llm.conversation.messages[1].role == Role.ASSISTANT

    @patch("src.services.llm.genai.Client")
    def test_generate_with_context(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.text = "Based on context..."
        mock_client.models.generate_content.return_value = mock_response

        llm = GeminiLLMService(api_key="test-key", system_instruction="Be helpful.")
        result = llm.generate("What is X?", context="X is a thing.")

        assert result == "Based on context..."
        call_kwargs = mock_client.models.generate_content.call_args
        config_arg = call_kwargs.kwargs.get("config") or call_kwargs[1].get("config")
        assert "context" in config_arg.system_instruction.lower()

    @patch("src.services.llm.genai.Client")
    def test_generate_truncates_long_response(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        long_text = "A" * 600 + ". This is cut."
        mock_response = MagicMock()
        mock_response.text = long_text
        mock_client.models.generate_content.return_value = mock_response

        llm = GeminiLLMService(api_key="test-key", max_response_chars=500)
        result = llm.generate("Tell me a story")

        assert len(result) <= 501  # up to 500 + the period

    @patch("src.services.llm.genai.Client")
    def test_generate_empty_response(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.text = None
        mock_client.models.generate_content.return_value = mock_response

        llm = GeminiLLMService(api_key="test-key")
        result = llm.generate("Hello")
        assert result == ""

    @patch("src.services.llm.genai.Client")
    def test_reset_clears_conversation(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.text = "Reply"
        mock_client.models.generate_content.return_value = mock_response

        llm = GeminiLLMService(api_key="test-key")
        llm.generate("Hello")
        assert len(llm.conversation.messages) == 2

        llm.reset()
        assert len(llm.conversation.messages) == 0

    @patch("src.services.llm.genai.Client")
    def test_generate_stream(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        chunk1 = MagicMock()
        chunk1.text = "Hello "
        chunk2 = MagicMock()
        chunk2.text = "world"
        mock_client.models.generate_content_stream.return_value = [chunk1, chunk2]

        llm = GeminiLLMService(api_key="test-key")
        chunks = list(llm.generate_stream("Hi"))

        assert chunks == ["Hello ", "world"]
        assert len(llm.conversation.messages) == 2
        assert llm.conversation.messages[1].content == "Hello world"
