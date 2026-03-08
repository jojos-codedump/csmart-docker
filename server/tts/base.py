"""
VisionAssist — Abstract TTS base class.

All TTS backends (pyttsx3, cloud, future) inherit from ``BaseTTS``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseTTS(ABC):
    """Interface for text-to-speech backends."""

    @abstractmethod
    def speak(self, text: str) -> bytes | None:
        """Convert *text* to speech.

        Returns:
            WAV audio bytes if the backend produces audio locally,
            or ``None`` when the client should handle speech itself
            (e.g., server running headless on Render).
        """
        ...
