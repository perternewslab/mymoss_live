"""Run scripted scenarios against one Live endpoint and keep the complete evidence.

    python -m tools.duplex.run local --out data/duplex/runs/local-1
    python -m tools.duplex.run moss --allow-cloud --out data/duplex/runs/moss-1
    python -m tools.duplex.run local --only latency,pause --rounds 3

`moss` sends the fixed synthetic test speech to the metered cloud service and is
refused without --allow-cloud. Results are one JSON file per scenario and round,
with every protocol event, the measured network round trip and (optionally) the
audio a listener would have heard.
"""

import argparse
import asyncio
import json
import os
import re
import time
import traceback
import wave
from pathlib import Path

from tools.duplex import corpus, scenarios
from tools.duplex.client import LiveClient

ROOT = Path(__file__).resolve().parents[2]
MODEL = "moss-live-1.1"


def _secret(name, pattern):
    if value := os.getenv(name):
        return value.strip()
    for path in (ROOT / "security_info.md", ROOT / ".env.local"):
        if path.is_file() and (found := re.search(pattern, path.read_text("utf-8"))):
            return found.group(1)
    return None


def target(name):
    """Endpoint base URL (no path suffix) and auth headers."""
    if name == "moss":
        key = _secret("MOSS_API_KEY", r"MOSS Live Key\s*\n(\S+)|MOSS_API_KEY=(\S+)")
        if not key:
            key_file = ROOT / "ai_keys" / "moss_api.txt"
            key = key_file.read_text("utf-8-sig").strip() if key_file.is_file() else None
        if not key:
            raise SystemExit("MOSS key missing: set MOSS_API_KEY")
        return "wss://api.mosi.cn/v1/realtime", {"Authorization": "Bearer " + key}
    base = os.getenv("LIVE_URL", "ws://127.0.0.1:18770/v1/realtime")
    token = os.getenv("LIVE_TOKEN")
    if not token:
        token_file = ROOT / "data" / "live-gateway" / "token.txt"
        token = token_file.read_text("ascii").strip() if token_file.is_file() else ""
    return base, {"Authorization": "Bearer " + token}


async def run_one(provider, item, round_index, out, *, save_audio, preset, attempts=6):
    base, headers = target(provider)
    url = f"{base}{item.path}{'&' if '?' in item.path else '?'}model={MODEL}"
    row = {
        "scenario": item.name,
        "group": item.group,
        "provider": provider,
        "round": round_index,
        "started_unix": round(time.time(), 3),
        "attempts": [],
    }
    for attempt in range(attempts):
        client = LiveClient(url, headers=headers, name=f"{provider}:{item.name}", tagged=bool(item.path) or item.video)
        try:
            async with client:
                await client.attach()
                row["attempts"].append("ready")
                row["connect_ms"] = client.connect_ms
                if not item.path:
                    settings = {"persona": scenarios.PERSONA, "instructions": scenarios.INSTRUCTIONS, "scenario": {"preset": preset}}
                    await client.update(**{**settings, **item.session})
                video = {"video": {"stream": {"codecs": ["vp8"], "fps": 5}, "interval_ms": 500}} if item.video else {}
                await client.media(playback="client", **video)
                await client.microphone(True)
                await client.sleep(0.5)
                try:
                    row["result"] = await asyncio.wait_for(item.run(client), 420)
                except Exception as exc:  # keep partial evidence
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    row["trace"] = traceback.format_exc()[-1500:]
                await client.close()
                row["usage"] = client.trace.usage
                row["rtt_ms"] = client.median_rtt()
                row["max_send_late_ms"] = round(client.max_late * 1000)
                row["server_error"] = client.error
                row["events"] = client.trace.summary_events()
                if save_audio and client.trace.chunks:
                    pcm = client.trace.waveform()
                    with wave.open(str(out / f"{round_index}-{item.name}.wav"), "wb") as handle:
                        handle.setparams((1, 2, 48000, 0, "NONE", ""))
                        handle.writeframes(pcm.tobytes())
            break
        except Exception as exc:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            label = f"{type(exc).__name__}{':' + str(code) if code else ''}"
            row["attempts"].append(label)
            if "result" in row or attempt == attempts - 1:
                row.setdefault("error", label)
                break
            await asyncio.sleep(min(15, 3 + 3 * attempt))
    return row


async def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = [s for s in scenarios.SCENARIOS if not args.only or s.name in args.only or s.group in args.only]
    await corpus.prepare(sorted({tuple(x) for s in chosen for x in s.speech}))
    for round_index in range(1, args.rounds + 1):
        for item in chosen:
            path = out / f"{round_index}-{item.name}.json"
            if path.exists() and not args.force:
                continue
            row = await run_one(
                args.provider, item, round_index, out, save_audio=args.audio, preset=args.preset
            )
            path.write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8")
            brief = json.dumps(row.get("result", row.get("error")), ensure_ascii=False)
            print(f"[{args.provider} r{round_index}] {item.name}: rtt={row.get('rtt_ms')} {brief[:260]}", flush=True)
            await asyncio.sleep(args.gap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("provider", choices=("local", "moss"))
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument("--only", type=lambda s: set(s.split(",")), default=None, help="scenario or group names")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--preset", default="normal", choices=("eager", "normal", "cautious"))
    parser.add_argument("--audio", action="store_true", help="also save what a listener would have heard")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--gap", type=float, default=1.0, help="seconds between sessions")
    options = parser.parse_args()
    if options.provider == "moss" and not options.allow_cloud:
        parser.error("moss sends audio to a metered cloud service. Pass --allow-cloud to proceed.")
    options.out = options.out or str(ROOT / "data" / "duplex" / "runs" / options.provider)
    asyncio.run(main(options))
