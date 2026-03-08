"""
VisionAssist — pyttsx3 offline TTS backend.

Used only in **local / offline mode**.  On headless servers (Render) the
engine cannot initialise — we catch the error and return ``None`` so the
client handles speech via ``SpeechSynthesis``.
"""

from __future__ import annotations

import io
import tempfile

from server.tts.base import BaseTTS
from server.utils.logging import get_logger

_logger = get_logger(__name__)

try:
    import pyttsx3

    _engine = pyttsx3.init()
    _logger.info("pyttsx3 engine initialised successfully")
except Exception as exc:
    _engine = None
    _logger.warning("pyttsx3 not available (headless server?): %s", exc)


class Pyttsx3TTS(BaseTTS):
    """Offline TTS using ``pyttsx3``."""

    def speak(self, text: str) -> bytes | None:
        """Speak *text* using pyttsx3 or return ``None`` on headless servers.

        On platforms where pyttsx3 is available, the text is spoken
        synchronously and ``None`` is returned (audio goes to local
        speakers).  On headless servers ``None`` is returned immediately
        so the client can handle speech via the Web Speech API.

        Returns:
            Always ``None`` — audio is played locally or speech is
            delegated to the browser.
        """
        if _engine is None:
            return None

        try:
            _engine.say(text)
            _engine.runAndWait()
        except Exception as exc:
            _logger.warning("pyttsx3 speak failed: %s", exc)

        return None
