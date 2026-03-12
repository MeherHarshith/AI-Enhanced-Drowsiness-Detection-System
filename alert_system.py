"""
Alert System — audio alarm + on-screen warnings.

Plays an audio beep when drowsiness is detected.
Uses pygame for cross-platform audio; falls back to system beep if unavailable.
"""

import os
import sys
import time
import logging
import threading
import numpy as np

logger = logging.getLogger("AlertSystem")

# Try importing pygame for audio
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    logger.warning("pygame not installed. Falling back to system beep.")


class AlertSystem:
    """
    Manages drowsiness alerts with a cooldown to avoid alert fatigue.

    Parameters
    ----------
    cooldown_sec : float
        Minimum seconds between consecutive alarm triggers.
    sound_path   : str | None
        Path to a .wav/.ogg alarm file.  If None, a synthetic beep is used.
    """

    def __init__(self, cooldown_sec: float = 3.0, sound_path: str | None = None):
        self.cooldown_sec   = cooldown_sec
        self._last_alert_ts = 0.0
        self._alert_active  = False
        self._lock          = threading.Lock()

        self._sound_path = sound_path or os.path.join(
            os.path.dirname(__file__), "..", "sounds", "alarm.wav"
        )

        self._init_audio()

    # ─────────────────────────────────────────
    # Initialisation
    # ─────────────────────────────────────────

    def _init_audio(self):
        if PYGAME_AVAILABLE:
            pygame.mixer.pre_init(frequency=44100, size=-16, channels=1, buffer=512)
            pygame.mixer.init()

            if os.path.exists(self._sound_path):
                try:
                    self._sound = pygame.mixer.Sound(self._sound_path)
                    logger.info(f"Loaded alarm sound: {self._sound_path}")
                except Exception as e:
                    logger.warning(f"Could not load sound file: {e}. Using synthetic beep.")
                    self._sound = self._make_beep_sound()
            else:
                logger.info("No alarm.wav found — using synthetic beep.")
                self._sound = self._make_beep_sound()
        else:
            self._sound = None

    def _make_beep_sound(self):
        """Generate a 880 Hz sine-wave beep as a pygame Sound object."""
        if not PYGAME_AVAILABLE:
            return None
        sample_rate = 44100
        duration    = 0.6          # seconds
        freq        = 880          # Hz
        t           = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        wave        = (np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
        sound       = pygame.sndarray.make_sound(wave)
        return sound

    # ─────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────

    def trigger(self, status: dict):
        """
        Trigger an alert if cooldown has elapsed.

        Parameters
        ----------
        status : dict
            Status dict from the detector containing 'drowsy', 'yawning',
            and 'head_nodding' keys.
        """
        now = time.time()
        with self._lock:
            if now - self._last_alert_ts < self.cooldown_sec:
                return
            self._last_alert_ts = now
            self._alert_active  = True

        reasons = []
        if status.get("drowsy"):        reasons.append("DROWSY EYES")
        if status.get("yawning"):       reasons.append("YAWNING")
        if status.get("head_nodding"):  reasons.append("HEAD NODDING")
        reason_str = " | ".join(reasons) if reasons else "DROWSINESS"

        logger.warning(f"ALERT triggered: {reason_str}")
        self._play_alarm()

    def reset(self):
        """Call when the driver is no longer drowsy."""
        with self._lock:
            self._alert_active = False

    def cleanup(self):
        """Release audio resources."""
        if PYGAME_AVAILABLE:
            pygame.mixer.quit()

    # ─────────────────────────────────────────
    # Internal
    # ─────────────────────────────────────────

    def _play_alarm(self):
        """Play alarm sound in a daemon thread (non-blocking)."""
        thread = threading.Thread(target=self._alarm_worker, daemon=True)
        thread.start()

    def _alarm_worker(self):
        if PYGAME_AVAILABLE and self._sound:
            try:
                self._sound.play()
                # Wait for the sound to finish (max 3 s)
                pygame.time.wait(min(3000, int(self._sound.get_length() * 1000)))
            except Exception as e:
                logger.error(f"Audio playback error: {e}")
                self._system_beep()
        else:
            self._system_beep()

    @staticmethod
    def _system_beep():
        """Fallback: write BEL character to terminal (works on most OS)."""
        sys.stdout.write("\a")
        sys.stdout.flush()
