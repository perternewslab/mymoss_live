// Built from ../src/livePlayback.ts, shared playhead and cancellation semantics.
export const replyKey = (id) => JSON.stringify([id.run_id, id.turn_id]);
const ids = ({ run_id, turn_id }) => ({ run_id, turn_id });
/** Schedule 48 kHz output without interrupting capture. A chunk is acknowledged
 * at the device playhead, never when enqueued or when the network finishes. */
export class LivePlayback {
    ctx;
    send;
    clips = [];
    waiting = new Map();
    stopped = new Set();
    next;
    timer;
    constructor(ctx, send) {
        this.ctx = ctx;
        this.send = send;
    }
    get playing() { return this.clips.length > 0; }
    position() {
        const timestamp = this.ctx.getOutputTimestamp?.().contextTime;
        return timestamp ?? Math.max(0, this.ctx.currentTime - (this.ctx.outputLatency || 0));
    }
    flush(position = this.position()) {
        while (this.clips.length && this.clips[0].end <= position) {
            const { id, source } = this.clips.shift();
            source.disconnect();
            this.send({ action: 'playback.chunk.completed', ...id });
        }
        for (const [key, id] of this.waiting) {
            if (this.clips.some(c => replyKey(c.id) === key) || (this.next && replyKey(this.next) === key))
                continue;
            this.waiting.delete(key);
            this.send({ action: 'playback.completed', ...id });
        }
        if (!this.clips.length) {
            window.clearInterval(this.timer);
            this.timer = undefined;
        }
    }
    context(data) {
        this.next = { ...ids(data), chunk_id: data.chunk_id };
    }
    play(frame) {
        const id = this.next;
        this.next = undefined;
        if (!id || this.stopped.has(replyKey(id)))
            return;
        if (!frame.byteLength || frame.byteLength % 2)
            throw new Error('Invalid PCM frame');
        const input = new DataView(frame);
        const buffer = this.ctx.createBuffer(1, frame.byteLength / 2, 48000);
        const channel = buffer.getChannelData(0);
        for (let i = 0; i < channel.length; i++)
            channel[i] = input.getInt16(i * 2, true) / 32768;
        const source = this.ctx.createBufferSource();
        source.buffer = buffer;
        source.connect(this.ctx.destination);
        const start = Math.max(this.ctx.currentTime + 0.005, this.clips.at(-1)?.end ?? 0);
        source.start(start);
        this.clips.push({ id, source, start, end: start + buffer.duration });
        this.timer ??= window.setInterval(() => this.flush(), 12);
    }
    done(id) {
        if (this.stopped.has(replyKey(id)))
            return;
        this.waiting.set(replyKey(id), ids(id));
        this.flush();
    }
    stop(id) {
        const key = replyKey(id);
        if (this.stopped.has(key))
            return;
        this.stopped.add(key);
        this.waiting.delete(key);
        const position = this.position();
        this.flush(position);
        // Report only the unfinished head. Full chunks were acknowledged above.
        const current = this.clips.find(c => replyKey(c.id) === key);
        const played = current ? Math.max(0, Math.floor(1000 * (position - current.start))) : 0;
        this.clips = this.clips.filter(clip => {
            if (replyKey(clip.id) !== key)
                return true;
            clip.source.stop();
            clip.source.disconnect();
            return false;
        });
        this.send({ action: 'playback.stopped', ...ids(id), played_audio_ms: played });
    }
    close() {
        window.clearInterval(this.timer);
        for (const clip of this.clips) {
            clip.source.stop();
            clip.source.disconnect();
        }
        this.clips = [];
        this.waiting.clear();
        this.next = undefined;
    }
}
