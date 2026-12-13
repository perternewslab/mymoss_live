"""Summarize one or two result folders produced by tools.duplex.run.

    python -m tools.duplex.report data/duplex/runs/local-1 [data/duplex/runs/moss-1] [--json=summary.json]

Several folders of one system can be joined with "+".

Latencies are reported as measured at the client and, where a network round
trip was measured (application ping), also with that round trip removed.
"""

import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

from server.engine.reply import BRIDGES
from server.engine.text import is_pure_stop
from tools.duplex import scenarios

REASON_KEYS = {text: keys for _, text, keys in scenarios._REASON}
INTERRUPT_KEYS = {item[1]: item[2] for item in scenarios._INTERRUPTS if item[2]}


def load(folder):
    rows = {}
    for path in sorted(Path(folder).glob("*.json")):
        row = json.loads(path.read_text("utf-8"))
        rows.setdefault(row["scenario"], []).append(row)
    return rows


def med(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values)) if values else None


def p95(values):
    values = sorted(v for v in values if v is not None)
    return values[max(0, -(-len(values) * 95 // 100) - 1)] if values else None


_DIGITS = dict(zip("零〇一二两三四五六七八九", (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9), strict=True))
_UNITS = {"十": 10, "百": 100, "千": 1000}


def _number(run):
    """Chinese numeral run -> digits. Positional runs become their value, digit runs stay digit by digit."""
    if not any(ch in _UNITS or ch == "万" for ch in run):
        return "".join(str(_DIGITS[ch]) for ch in run)
    total = section = digit = 0
    for ch in run:
        if ch in _DIGITS:
            digit = _DIGITS[ch]
        elif ch == "万":
            total, section, digit = (total + section + digit) * 10000, 0, 0
        else:
            section += (digit or 1) * _UNITS[ch]
            digit = 0
    return str(total + section + digit)


def squash(text):
    """Comparable form: case, width and punctuation removed, numbers written as digits."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub("[零〇一二两三四五六七八九十百千万]+", lambda m: _number(m[0]) if len(m[0]) > 1 or m[0] in "十百千万" else m[0], text)
    digits = str.maketrans("一二两三四五六七八九零〇", "122345678900")
    return "".join(ch for ch in text if ch.isalnum()).translate(digits)


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def completer(row):
    """A function that turns a reply text stored in a result row into the final caption of that reply.

    A service may send its last caption after playback has ended. A result row written before that holds the
    caption as it stood, a few words short. The complete text is in the event log.
    """
    finals = [e["data"].get("text", "") for e in row.get("events", []) if e.get("action") == "output.transcript.done"]

    def complete(text):
        if not text:
            return text
        short = squash(text)
        for final in finals:
            if final.startswith(text.rstrip()) or squash(final).startswith(short):
                return final
        return text

    return complete


def mentions(reply, keys):
    """Does the reply contain one of the keywords? A reply recorded up to the middle of a keyword counts."""
    text = reply.lower()
    for key in (k.lower() for k in keys):
        if key in text or any(text.endswith(key[:size]) for size in range(1, len(key))):
            return True
    return False


def withdrawn(sessions):
    """How long each reply was audible before the service took it back because the user had not finished.

    Only meaningful for scripts that never talk over the assistant: there, every stop is a false start.
    """
    spans = []
    for row in sessions:
        started = None
        for event in row.get("events", []):
            action = event.get("action")
            if action == "response.audio.started":
                started = event["t"]
            elif action == "response.audio.stop" and started is not None:
                spans.append(event["t"] - started)
                started = None
            elif action == "response.ended":
                started = None
    return spans


def summarize(rows):
    out = {}
    rtts = [r["rtt_ms"] for group in rows.values() for r in group if r.get("rtt_ms") is not None]
    rtt = statistics.median(rtts) if rtts else 0.0
    out["rtt_ms"] = round(rtt, 1)
    out["sessions"] = sum(len(g) for g in rows.values())
    out["failed_sessions"] = sum(1 for g in rows.values() for r in g if "result" not in r)
    out["handshake_retries"] = sum(len(r.get("attempts", [])) - 1 for g in rows.values() for r in g)

    def turns(name):
        return [t for r in rows.get(name, []) for t in (r.get("result") or {}).get("turns", [])]

    latency = [t.get("first_audio_ms") for t in turns("latency")]
    early = withdrawn(rows.get("latency", []))
    bridged = sum((t.get("reply") or "").startswith(tuple(BRIDGES.values())) for t in turns("latency"))
    out["turn_latency"] = dict(
        n=len(latency), answered=sum(v is not None for v in latency), p50=med(latency), p95=p95(latency),
        p50_minus_rtt=med([v - rtt for v in latency if v is not None]),
        p95_minus_rtt=round(p95(latency) - rtt) if latency and p95(latency) is not None else None,
        false_starts=len(early), false_start_audible_p50=med(early), began_with_a_bridge=bridged,
    )
    pauses = turns("pause")
    retracted = withdrawn(rows.get("pause", []))
    out["pause"] = dict(
        n=len(pauses), took_over=sum(bool(t.get("took_over")) for t in pauses),
        p50_after_end=med([t.get("first_audio_ms") for t in pauses if not t.get("took_over")]),
        # A reply to the first half that was started and taken back, whether or not it overlapped the speaker.
        withdrawn=len(retracted), withdrawn_audible_p50=med(retracted),
    )
    for prefix, key in (("backchannel", "backchannel"), ("sidetalk", "sidetalk_during_reply")):
        group = [r["result"] for name, g in rows.items() if name.startswith(prefix) for r in g if r.get("result")]
        valid = [g for g in group if g.get("overlap_started_while_talking")]
        out[key] = dict(n=len(valid), kept_talking=sum(bool(g.get("continued_after_overlay")) for g in valid),
                        stopped=sum(bool(g.get("stopped")) for g in valid), new_replies=sum(g.get("new_runs", 0) > 0 for g in valid))
    group = []
    for name, sessions in rows.items():
        if name.startswith("interrupt"):
            for r in sessions:
                if r.get("result"):
                    result, keys = dict(r["result"]), INTERRUPT_KEYS.get(r["result"].get("said"))
                    if keys:  # judged again on the complete caption
                        result["addressed_new_request"] = mentions(completer(r)(result.get("new_reply", "")), keys)
                    group.append(result)
    valid = [g for g in group if g.get("overlap_started_while_talking")]
    stops = [g.get("last_sound_after_onset_ms") for g in valid if g.get("stopped")]
    # "Stop." asks for nothing: staying quiet afterwards is as good an answer as an acknowledgement.
    asking = [g for g in valid if not is_pure_stop(g.get("said", ""))]
    out["interruption"] = dict(
        n=len(valid), stopped=sum(bool(g.get("stopped")) for g in valid), stop_p50=med(stops), stop_p95=p95(stops),
        stop_p50_minus_rtt=med([v - rtt for v in stops if v is not None]),
        new_reply_p50=med([g.get("new_reply_ms_after_overlay_end") for g in valid]),
        requests=len(asking), replied=sum(g.get("new_runs", 0) > 0 for g in asking),
        addressed=sum(bool(g.get("addressed_new_request")) for g in valid if "addressed_new_request" in g),
        addressed_of=sum("addressed_new_request" in g for g in valid),
        bare_stops=len(valid) - len(asking), bare_stops_answered=sum(g.get("new_runs", 0) > 0 for g in valid if g not in asking),
    )
    idle = turns("idle_sidetalk")
    out["sidetalk_idle"] = dict(n=len(idle), answered=sum(bool(t.get("responded")) for t in idle))
    asr = turns("asr")
    errors = sum(distance(squash(t["said"]), squash(t.get("heard", ""))) for t in asr)
    chars = sum(len(squash(t["said"])) for t in asr)
    out["recognition"] = dict(n=len(asr), char_errors=errors, chars=chars, cer=round(100 * errors / chars, 2) if chars else None)
    reason = []
    for r in rows.get("reasoning", []):
        complete = completer(r)
        for turn in (r.get("result") or {}).get("turns", []):
            keys = REASON_KEYS.get(turn.get("said"), ())
            reply = complete(turn.get("reply", ""))
            reason.append({**turn, "correct": any(k.lower() in reply.lower() for k in keys) if keys else turn.get("correct")})
    out["reasoning"] = dict(n=len(reason), correct=sum(bool(t.get("correct")) for t in reason), p50=med([t.get("first_audio_ms") for t in reason]))
    tools = [r["result"] for r in rows.get("tools", []) if r.get("result")]
    out["tools"] = dict(
        n=len(tools),
        sync_called=sum(bool(t.get("sync", {}).get("called")) for t in tools),
        sync_call_p50=med([t.get("sync", {}).get("call_ms") for t in tools]),
        async_called=sum(bool(t.get("async", {}).get("called")) for t in tools),
        async_ack_p50=med([t.get("async", {}).get("ack_ms") for t in tools]),
        async_report_p50=med([t.get("async", {}).get("report_ms_after_result") for t in tools]),
    )
    announce = []
    for r in rows.get("announce", []):
        if r.get("result"):
            spoken = completer(r)(r["result"].get("speech_text", ""))  # the complete caption, compared again
            announce.append({**r["result"], "verbatim": "".join(spoken.split()) == scenarios._SPEECH})
    out["announce"] = dict(n=len(announce), speech_p50=med([a.get("speech_first_audio_ms") for a in announce]),
                           verbatim=sum(bool(a.get("verbatim")) for a in announce),
                           instructed_p50=med([a.get("instructed_first_audio_ms") for a in announce]))
    resume = [r["result"] for r in rows.get("resume", []) if r.get("result")]
    out["resume"] = dict(n=len(resume), replies=[(r.get("resumed_reply") or "")[:60] for r in resume])
    interp = [t for name in rows if name.startswith("interpret") for t in turns(name)]
    spoken = [t for t in interp if t.get("first_audio_ms_after_start") is not None]
    out["interpretation"] = dict(
        n=len(interp),
        translated=len(spoken),
        began_before_source_ended=sum(bool(t.get("began_before_source_ended")) for t in spoken),
        first_audio_after_start_p50=med([t["first_audio_ms_after_start"] for t in spoken]),
        first_audio_after_start_p50_minus_rtt=med([t["first_audio_ms_after_start"] - rtt for t in spoken]),
        finished_after_end_p50=med([t.get("finished_ms_after_end") for t in spoken]),
    )
    searches = rows.get("search", [])
    found = turns("search")
    out["search"] = dict(
        sessions=len(searches),
        questions=len(found),
        answered=sum(bool(t.get("reply")) for t in found),
        searches_counted=sum((r.get("usage") or {}).get("web_search_count", 0) for r in searches),
        first_audio_p50=med([t.get("first_audio_ms") for t in found]),
    )
    image = [r["result"] for r in rows.get("vision_image", []) if r.get("result")]
    video = [r["result"] for r in rows.get("vision_video", []) if r.get("result")]
    out["vision"] = dict(
        image_n=len(image),
        image_correct=sum(bool(i.get("red_square") and i.get("blue_circle")) for i in image),
        image_first_audio_p50=med([i.get("first_audio_ms") for i in image]),
        video_n=len(video),
        video_described=sum(bool(v.get("describe", {}).get("saw_blue_square")) for v in video),
        video_spoke_up=sum(bool(v.get("proactive", {}).get("spoke_up")) for v in video),
        video_alert_correct=sum(bool(v.get("proactive", {}).get("mentions_red_circle")) for v in video),
        video_alert_delay_p50=med([v.get("proactive", {}).get("delay_ms") for v in video]),
        video_counted=sum(bool(v.get("count", {}).get("counted_two")) for v in video),
    )
    return out


def merged(folders):
    """Scenario rows of several result folders as one set (for example core rounds plus feature runs)."""
    rows = {}
    for folder in folders:
        for name, group in load(folder).items():
            rows.setdefault(name, []).extend(group)
    return rows


if __name__ == "__main__":
    arguments = [a for a in sys.argv[1:] if not a.startswith("--json=")]
    target = next((a[7:] for a in sys.argv[1:] if a.startswith("--json=")), None)
    # Each argument is one system: one folder, or several folders joined with "+".
    reports = {Path(spec.split("+")[0]).name: summarize(merged(spec.split("+"))) for spec in arguments}
    keys = list(next(iter(reports.values())))
    for key in keys:
        print(f"\n{key}")
        for name, report in reports.items():
            print(f"  {name:14s} {json.dumps(report[key], ensure_ascii=False)}")
    if target:
        Path(target).write_text(json.dumps(reports, ensure_ascii=False, indent=1) + "\n", "utf-8")
