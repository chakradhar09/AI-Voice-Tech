from dataclasses import dataclass, field
from enum import Enum


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass(slots=True)
class Message:
    role: Role
    content: str


@dataclass(slots=True)
class Conversation:
    messages: list[Message] = field(default_factory=list)
    max_history: int = 20

    def add(self, role: Role, content: str) -> None:
        self.messages.append(Message(role=role, content=content))
        if len(self.messages) > self.max_history:
            self.messages = self.messages[-self.max_history :]

    def to_messages(self) -> list[dict[str, str]]:
        """OpenAI-style chat messages. The caller adds the system prompt."""
        return [
            {"role": msg.role.value, "content": msg.content}
            for msg in self.messages
            if msg.role != Role.SYSTEM
        ]

    def clear(self) -> None:
        self.messages.clear()
