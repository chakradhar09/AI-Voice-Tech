from __future__ import annotations

from google import genai
from google.genai import types

from src.models.conversation import Conversation, Role


class GeminiLLMService:
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        system_instruction: str = "",
        max_response_chars: int = 500,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._system_instruction = system_instruction
        self._max_response_chars = max_response_chars
        self._conversation = Conversation()

    @property
    def conversation(self) -> Conversation:
        return self._conversation

    def generate(self, user_text: str, context: str | None = None) -> str:
        self._conversation.add(Role.USER, user_text)

        system_parts = [self._system_instruction]
        if context:
            system_parts.append(
                f"\nUse the following context to answer if relevant:\n{context}"
            )
        system_text = "\n".join(system_parts)

        response = self._client.models.generate_content(
            model=self._model,
            contents=self._conversation.to_gemini_contents(),
            config=types.GenerateContentConfig(
                system_instruction=system_text,
                max_output_tokens=1024,
            ),
        )

        reply = (response.text or "").strip()
        if len(reply) > self._max_response_chars:
            # Truncate at last sentence boundary
            truncated = reply[: self._max_response_chars]
            last_period = truncated.rfind(".")
            if last_period > 0:
                reply = truncated[: last_period + 1]
            else:
                reply = truncated

        self._conversation.add(Role.ASSISTANT, reply)
        return reply

    def generate_stream(self, user_text: str, context: str | None = None):
        """Yield text chunks as they arrive from Gemini streaming."""
        self._conversation.add(Role.USER, user_text)

        system_parts = [self._system_instruction]
        if context:
            system_parts.append(
                f"\nUse the following context to answer if relevant:\n{context}"
            )
        system_text = "\n".join(system_parts)

        stream = self._client.models.generate_content_stream(
            model=self._model,
            contents=self._conversation.to_gemini_contents(),
            config=types.GenerateContentConfig(
                system_instruction=system_text,
                max_output_tokens=1024,
            ),
        )

        full_reply_parts: list[str] = []
        for chunk in stream:
            text = chunk.text or ""
            if text:
                full_reply_parts.append(text)
                yield text

        full_reply = "".join(full_reply_parts).strip()
        self._conversation.add(Role.ASSISTANT, full_reply)

    def reset(self) -> None:
        self._conversation.clear()
