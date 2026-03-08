from unittest.mock import MagicMock, patch, PropertyMock
import threading

import pytest

from src.services.tts import TTSService


class TestTTSService:
    @patch("src.services.tts.ElevenLabs")
    def test_init(self, mock_elevenlabs_cls: MagicMock) -> None:
        tts = TTSService(api_key="test-key", voice_id="voice123")
        assert tts.is_playing is False

    @patch("src.services.tts.ElevenLabs")
    def test_speak_empty_text_noop(self, mock_elevenlabs_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_elevenlabs_cls.return_value = mock_client

        tts = TTSService(api_key="test-key")
        tts.speak("")
        mock_client.text_to_speech.convert.assert_not_called()

    @patch("src.services.tts.ElevenLabs")
    def test_speak_whitespace_noop(self, mock_elevenlabs_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_elevenlabs_cls.return_value = mock_client

        tts = TTSService(api_key="test-key")
        tts.speak("   ")
        mock_client.text_to_speech.convert.assert_not_called()

    @patch("src.services.tts.ElevenLabs")
    def test_stop_sets_flag(self, mock_elevenlabs_cls: MagicMock) -> None:
        tts = TTSService(api_key="test-key")
        tts.stop()
        assert tts._stop_flag.is_set()

    @patch("src.services.tts.ElevenLabs")
    def test_speak_calls_api(self, mock_elevenlabs_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_elevenlabs_cls.return_value = mock_client
        mock_client.text_to_speech.convert.return_value = iter([b"fake_audio"])

        tts = TTSService(api_key="test-key")

        # Mock the playback to avoid actual audio
        with patch.object(tts, "_play_audio_bytes"):
            tts.speak("Hello world")
        mock_client.text_to_speech.convert.assert_called_once()

    @patch("src.services.tts.ElevenLabs")
    def test_speak_async_returns_thread(self, mock_elevenlabs_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_elevenlabs_cls.return_value = mock_client
        mock_client.text_to_speech.convert.return_value = iter([b"data"])

        tts = TTSService(api_key="test-key")
        with patch.object(tts, "_play_audio_bytes"):
            thread = tts.speak_async("test")
        assert isinstance(thread, threading.Thread)
        thread.join(timeout=2.0)

    @patch("src.services.tts.ElevenLabs")
    def test_speak_stopped_early(self, mock_elevenlabs_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_elevenlabs_cls.return_value = mock_client
        mock_client.text_to_speech.convert.return_value = iter([b"data"])

        tts = TTSService(api_key="test-key")
        tts.stop()  # Set stop flag before speak
        tts.speak("Hello")
        # Should not attempt playback since stop flag is set

    @patch("src.services.tts.ElevenLabs")
    def test_generate_audio_chunks(self, mock_elevenlabs_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_elevenlabs_cls.return_value = mock_client
        mock_client.text_to_speech.convert.return_value = iter([b"chunk1", b"chunk2"])

        tts = TTSService(api_key="test-key")
        chunks = list(tts._generate_audio_chunks("Hello"))
        assert chunks == [b"chunk1", b"chunk2"]

