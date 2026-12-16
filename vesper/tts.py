"""Spoken replies: Kokoro (offline, natural-sounding neural TTS), or Piper as a fallback,
played through PipeWire.

Sentences are queued as the reply streams in. One thread synthesises the next
sentence while another plays the current one, so speech starts after the first
sentence, not after the whole reply. stop() cuts it off immediately.
"""
from __future__ import annotations

import logging
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable

log = logging.getLogger("vesper.tts")

ROOT = Path(__file__).resolve().parent.parent
TTS_DIR = ROOT / "tts"


KOKORO_MODEL = TTS_DIR / "kokoro-v1.0.int8.onnx"
KOKORO_VOICES = TTS_DIR / "voices-v1.0.bin"
DEFAULT_VOICE = "bf_emma"  # British female. Others: bf_isabella, bm_george, bm_lewis, af_heart, am_michael...


def _find_voice() -> Path | None:
    voices = sorted(TTS_DIR.glob("en_*.onnx"))  # Piper voices
    return voices[0] if voices else None


def clean(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)           # code blocks aren't for speaking
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)          # [link](url) -> link
    text = re.sub(r"https?://\S+", "a link", text)
    text = re.sub(r"[*_`#>|~]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


class Speaker:
    def __init__(self, on_state: Callable[[bool], None] = lambda s: None, voice: str | None = None,
                 speed: float = 1.05):
        self.piper = TTS_DIR / "piper" / "piper"
        self.voice = _find_voice()
        self.player = shutil.which("pw-play") or shutil.which("paplay") or shutil.which("aplay")
        self.kokoro = None
        self.kokoro_voice, self.speed = voice or DEFAULT_VOICE, speed
        if KOKORO_MODEL.is_file() and KOKORO_VOICES.is_file():
            try:
                from kokoro_onnx import Kokoro
                self.kokoro = Kokoro(str(KOKORO_MODEL), str(KOKORO_VOICES))
                if self.kokoro_voice not in self.kokoro.get_voices():
                    log.warning("no Kokoro voice %r; using %s", self.kokoro_voice, DEFAULT_VOICE)
                    self.kokoro_voice = DEFAULT_VOICE
            except Exception as exc:  # noqa: BLE001 - fall back to Piper
                log.warning("Kokoro unavailable (%s); using Piper", exc)
                self.kokoro = None
        piper_ok = self.piper.is_file() and self.voice is not None
        self.available = (self.kokoro is not None or piper_ok) and self.player is not None
        self.enabled = True
        self.on_state = on_state
        self.on_level: Callable[[list[float], int], None] | None = None  # loudness curve of each clip
        self._text: queue.Queue = queue.Queue()
        self._audio: queue.Queue = queue.Queue(maxsize=3)
        self._gen = 0                  # bumped by stop(): anything older is dropped
        self._play_proc: subprocess.Popen | None = None
        self._speaking = False
        self._buf = ""
        self._lock = threading.Lock()
        if self.available:
            threading.Thread(target=self._synth_loop, daemon=True).start()
            threading.Thread(target=self._play_loop, daemon=True).start()
            log.info("voice: %s", f"Kokoro {self.kokoro_voice}" if self.kokoro else f"Piper {self.voice.stem}")
        else:
            log.warning("no Piper voice in %s; spoken replies are off", TTS_DIR)

    # ----------------------------------------------------------------- feeding

    def feed(self, chunk: str) -> None:
        """Streamed reply text; speaks each sentence as soon as it's complete."""
        with self._lock:
            self._buf += chunk
            while True:
                m = re.search(r"[.!?](?:[\"')\]]*)(\s+)", self._buf)
                if not m:
                    break
                sentence, self._buf = self._buf[:m.start(1)].strip(), self._buf[m.end():]
                self.say(sentence)

    def flush(self) -> None:
        with self._lock:
            rest, self._buf = self._buf.strip(), ""
        if rest:
            self.say(rest)

    def say(self, text: str) -> None:
        text = clean(text)
        if text and self.enabled and self.available:
            self._text.put((self._gen, text))

    def stop(self) -> None:
        with self._lock:
            self._buf = ""
            self._gen += 1
        for q in (self._text, self._audio):
            try:
                while True:
                    q.get_nowait()
            except queue.Empty:
                pass
        p = self._play_proc
        if p and p.poll() is None:
            p.terminate()
        self._set_speaking(False)

    # ----------------------------------------------------------------- workers

    def _set_speaking(self, on: bool) -> None:
        if on != self._speaking:
            self._speaking = on
            self.on_state(on)

    @property
    def speaking(self) -> bool:
        return self._speaking

    def _synth_loop(self) -> None:
        while True:
            gen, text = self._text.get()
            if gen != self._gen:
                continue
            fd, path = tempfile.mkstemp(prefix="vesper-", suffix=".wav")
            if self.kokoro is not None:
                os.close(fd)
                try:
                    self._kokoro_wav(text, path)
                except Exception as exc:  # noqa: BLE001
                    log.warning("Kokoro failed: %s", exc)
                    Path(path).unlink(missing_ok=True)
                    continue
                if gen == self._gen:
                    self._audio.put((gen, path))
                else:
                    Path(path).unlink(missing_ok=True)
                continue
            try:
                r = subprocess.run([str(self.piper), "--model", str(self.voice), "--output_file", path,
                                    "--sentence_silence", "0.15", "--quiet"],
                                   input=text, capture_output=True, text=True, timeout=30)
                if r.returncode != 0:
                    log.warning("piper failed: %s", r.stderr.strip()[-300:])
                    Path(path).unlink(missing_ok=True)
                    continue
            except (OSError, subprocess.SubprocessError) as exc:
                log.warning("piper failed: %s", exc)
                Path(path).unlink(missing_ok=True)
                continue
            finally:
                os.close(fd)
            if gen == self._gen:
                self._audio.put((gen, path))
            else:
                Path(path).unlink(missing_ok=True)

    def _kokoro_wav(self, text: str, path: str) -> None:
        import wave
        import numpy as np
        lang = "en-gb" if self.kokoro_voice[:1] == "b" else "en-us"
        samples, rate = self.kokoro.create(text, voice=self.kokoro_voice, speed=self.speed, lang=lang)
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(pcm.tobytes())

    @staticmethod
    def _envelope(path: str, fps: int = 30) -> tuple[list[float], int]:
        """How loud the clip is, fps times a second, 0..1, for the brain picture."""
        import wave
        import numpy as np
        with wave.open(path, "rb") as w:
            rate, n = w.getframerate(), w.getnframes()
            a = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
        hop = max(1, rate // fps)
        frames = a[: len(a) // hop * hop].reshape(-1, hop)
        rms = np.sqrt((frames ** 2).mean(axis=1)) if len(frames) else np.zeros(0)
        peak = float(rms.max()) if len(rms) else 1.0
        return [round(float(v), 3) for v in rms / max(peak, 1e-4)], fps

    def _play_loop(self) -> None:
        while True:
            try:
                gen, path = self._audio.get(timeout=0.4)
            except queue.Empty:
                if self._text.empty():
                    self._set_speaking(False)
                continue
            try:
                if gen != self._gen:
                    continue
                self._set_speaking(True)
                if self.on_level:
                    try:
                        self.on_level(*self._envelope(path))
                    except Exception as exc:  # noqa: BLE001 - the picture is optional
                        log.debug("no envelope: %s", exc)
                self._play_proc = subprocess.Popen([self.player, path], stdout=subprocess.DEVNULL,
                                                   stderr=subprocess.DEVNULL)
                self._play_proc.wait()
            except OSError as exc:
                log.warning("couldn't play audio: %s", exc)
            finally:
                Path(path).unlink(missing_ok=True)
