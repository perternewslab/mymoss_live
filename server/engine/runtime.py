"""Process-wide wiring: one model client, the speech worker addresses and the built-in tools."""

import asyncio
from contextlib import asynccontextmanager, suppress

from ..config import env, llm_key, settings, speech_key
from ..live_media import LiveMedia
from ..live_tools import LiveTools
from ..speech import vad
from ..speech.client import Recognizer, SpeechError, Synthesizer
from . import brain, builtin
from .session import LiveSession

DEFAULT_VOICE = "xiaoya"


class Runtime:
    def __init__(self, config=None):
        self.config = config or settings()
        self.brain = brain.from_settings(self.config, llm_key() if self.config.has_local else "")
        self.builtins = builtin.defaults()
        self.key = speech_key()

    async def start(self):
        await self.brain.start()
        await asyncio.to_thread(vad.warmup)

    async def close(self):
        await self.brain.close()

    @asynccontextmanager
    async def open(self, history, interpretation=None):
        """One conversation: its own recognizer and synthesizer connections and voice-activity state."""
        asr = Recognizer(self.config.asr_url, self.key)
        tts = Synthesizer(self.config.tts_url, self.key)
        try:
            await asyncio.gather(asr.connect(), tts.connect())
        except SpeechError:
            await asyncio.gather(asr.close(), tts.close(), return_exceptions=True)
            raise
        if interpretation:
            from .interpret import Interpreter

            session = Interpreter(asr=asr, tts=tts, brain=self.brain, vad=vad.Vad(), history=history,
                                  settings=self.config, plan=interpretation)  # fmt: skip
        else:
            session = LiveSession(
                asr=asr,
                tts=tts,
                brain=self.brain,
                vad=vad.Vad(),
                history=history,
                settings=self.config,
                toolset=LiveTools(),
                media=LiveMedia(),
                builtins=self.builtins,
            )
            if history.delegation == "server":
                from .agent import Agent, Vault

                session.agent = Agent(session, Vault(history.principal))
        try:
            yield session
        finally:
            await session.close()
            if session.media is not None:
                session.media.close()
            await asyncio.gather(asr.close(), tts.close(), return_exceptions=True)

    async def _synthesizer(self):
        tts = Synthesizer(self.config.tts_url, self.key)
        await tts.connect()
        return tts

    async def voices(self):
        tts = await self._synthesizer()
        try:
            return await tts.voices()
        finally:
            await tts.close()

    def delegations(self):
        """Delegation modes this deployment can really provide."""
        modes = {"none", "client"}
        if env("LIVE_DELEGATION", "1") != "0" and (self.brain.deep or self.brain.cloud):
            modes.add("server")
        return modes

    def default_voice(self, ids):
        return DEFAULT_VOICE if DEFAULT_VOICE in ids else None

    async def register_voice(self, voice_id, name, language, pcm, rate):
        tts = await self._synthesizer()
        try:
            return await tts.register(voice_id, name, language, pcm, rate)
        finally:
            await tts.close()

    async def health(self):
        info = {"front": self.config.front, "local_model": bool(self.brain.local), "cloud_model": bool(self.brain.cloud)}
        with suppress(Exception):
            info["voices"] = len(await self.voices())
        return info
