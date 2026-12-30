"use strict";
/* Plays the set without gaps. Three sounds are lined up on the audio clock: the playing song,
   the prepared switch, and the next song from where the switch ends. The switch begins and ends
   with the same audio as the songs, so changing over inside JOIN seconds cannot be heard. */
const live = {
  ctx: null, out: null, song: null, plan: null, tracks: new Map(), JOIN: 0.012,

  async open() { // must be called from a click, browsers do not allow sound otherwise
    if (!this.ctx) { this.ctx = new AudioContext({ sampleRate: 44100 }); this.out = this.ctx.createGain(); this.out.connect(this.ctx.destination); }
    await this.ctx.resume();
  },
  duck(on) { if (this.ctx) this.out.gain.setTargetAtTime(on ? 0.12 : 1, this.time, 0.15); }, // quiet while a preview plays
  get time() { return this.ctx.currentTime; },
  get paused() { return !!this.ctx && this.ctx.state !== "running"; },
  grid(t) { return Math.round(t * 44100) / 44100; },
  track(name) {
    if (!this.tracks.has(name)) {
      const load = fetch(`/live/${encodeURIComponent(name)}.wav`).then(async r => { if (!r.ok) throw new Error("song_missing"); return this.ctx.decodeAudioData(await r.arrayBuffer()); });
      load.catch(() => this.tracks.delete(name)); this.tracks.set(name, load);
    }
    return this.tracks.get(name);
  },
  sound(buffer, when, offset, fade) {
    const source = this.ctx.createBufferSource(), gain = this.ctx.createGain(); source.buffer = buffer; source.connect(gain).connect(this.out);
    gain.gain.setValueAtTime(0, when); gain.gain.linearRampToValueAtTime(1, when + fade); source.start(when, this.grid(Math.max(0, offset))); // off the grid the browser would resample
    return { source, gain: gain.gain };
  },

  async start(name, from) {
    const buffer = await this.track(name), when = this.grid(this.time + 0.05); this.stop();
    this.song = { name, zero: when - this.grid(from), length: buffer.duration, ...this.sound(buffer, when, from, 0.03) };
  },
  /* Schedule a prepared switch. False if its beginning is already over. */
  lineUp(name, clip, track, info) {
    const start = this.grid(this.song.zero + info.leave), end = start + clip.duration, J = this.grid(this.JOIN);
    if (start < this.time + 0.1) return false;
    const sound = this.sound(clip, start, 0, J); sound.gain.setValueAtTime(1, end - J); sound.gain.linearRampToValueAtTime(0, end);
    this.song.gain.setValueAtTime(1, start); this.song.gain.linearRampToValueAtTime(0, start + J);
    this.plan = { name, start, enter: start + info.at, swap: start + info.gone, end, info, sound, next: this.sound(track, end - J, info.enter - J, J), length: track.duration };
    return true;
  },
  /* Take the switch back. False if it has already begun. */
  cancel() {
    const p = this.plan; if (!p) return true; if (this.time > p.start - 0.05) return false;
    p.sound.source.stop(); p.next.source.stop(); this.song.gain.cancelScheduledValues(p.start); this.plan = null; return true;
  },
  get switching() { return !!this.plan && this.time >= this.plan.start - 0.05; },
  /* Seconds into the playing song. Around a switch its speed changes, so follow the switch instead of the clock. */
  position() {
    const s = this.song, p = this.plan, t = this.time, part = (a, b, x, y) => x + (y - x) * Math.min(1, (t - a) / (b - a));
    if (s.arrive && t < s.arrive.end) return part(s.arrive.swap, s.arrive.end, s.arrive.from, s.arrive.enter);
    if (p && t > p.enter) return p.info.out + t - p.enter; // its music goes on under the next song
    return p && t > p.start ? part(p.start, p.enter, p.info.leave, p.info.out) : Math.max(0, t - s.zero);
  },
  /* Seconds into the next song while both play, otherwise null. */
  get entering() { const p = this.plan, t = this.time; return p && t > p.enter ? p.info.into + (p.info.enter - p.info.into) * Math.min(1, (t - p.enter) / (p.end - p.enter)) : null; },
  /* Call often. Returns "swapped" when the next song has taken over and "ended" when the music is over. */
  tick() {
    const s = this.song, p = this.plan; if (!s) return null;
    if (p && this.time >= p.swap) {
      s.source.stop(); this.plan = null;
      this.song = { name: p.name, zero: p.end - this.grid(p.info.enter), length: p.length, ...p.next, arrive: { swap: p.enter, end: p.end, from: p.info.into, enter: p.info.enter } };
      for (const name of this.tracks.keys()) if (name !== p.name) this.tracks.delete(name);
      return "swapped";
    }
    if (!p && this.time - s.zero >= s.length) { this.song = null; return "ended"; }
    return null;
  },
  stop() { for (const n of [this.song, this.plan?.sound, this.plan?.next]) try { n?.source.stop(); } catch { /* not started yet */ } this.song = this.plan = null; },
};
