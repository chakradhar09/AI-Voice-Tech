import base64
import threading
from unittest.mock import MagicMock, patch

from src.services.tts import TTSService


def _audio_response(audio: bytes = b"wav-bytes") -> MagicMock:
    response = MagicMock()
    response.json.return_value = {"request_id": "r1", "audios": [base64.b64encode(audio).decode()]}
    return response


@patch("src.services.tts.make_client")
class TestTTSService:
    def test_init(self, mock_make_client: MagicMock) -> None:
        assert TTSService(api_key="k").is_playing is False

    def test_speak_empty_text_noop(self, mock_make_client: MagicMock) -> None:
        TTSService(api_key="k").speak("")
        mock_make_client.return_value.post.assert_not_called()

    def test_speak_whitespace_noop(self, mock_make_client: MagicMock) -> None:
        TTSService(api_key="k").speak("   ")
        mock_make_client.return_value.post.assert_not_called()

    def test_stop_sets_flag(self, mock_make_client: MagicMock) -> None:
        tts = TTSService(api_key="k")
        tts.stop()
        assert tts._stop_flag.is_set()

    def test_speak_plays_decoded_audio(self, mock_make_client: MagicMock) -> None:
        client = mock_make_client.return_value
        client.post.return_value = _audio_response(b"abc")
        tts = TTSService(api_key="k", speaker="simran_en_customer")

        with patch.object(tts, "_play_audio_bytes") as play:
            tts.speak("Hello world", language="te-IN")

        play.assert_called_once_with(b"abc")
        assert client.post.call_args.args[0] == "/text-to-speech"
        assert client.post.call_args.kwargs["json"] == {
            "text": "Hello world",
            "language_code": "te-IN",
            "model": "bulbul:v4-flash",
            "speaker": "simran_en_customer",
        }

    def test_unsupported_language_falls_back(self, mock_make_client: MagicMock) -> None:
        client = mock_make_client.return_value
        client.post.return_value = _audio_response()
        tts = TTSService(api_key="k")

        with patch.object(tts, "_play_audio_bytes"):
            tts.speak("Hello", language="ur-IN")  # Saaras detects Urdu; Bulbul can't speak it
            tts.speak("Hello", language=None)

        for call in client.post.call_args_list:
            assert call.kwargs["json"]["language_code"] == "en-IN"
            assert "speaker" not in call.kwargs["json"]

    def test_empty_audio_not_played(self, mock_make_client: MagicMock) -> None:
        mock_make_client.return_value.post.return_value.json.return_value = {"audios": []}
        tts = TTSService(api_key="k")
        with patch.object(tts, "_play_audio_bytes") as play:
            tts.speak("Hello")
        play.assert_not_called()
