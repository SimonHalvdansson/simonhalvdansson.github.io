// Original score and effects. Everything (including the noise buffers) is
// synthesized locally. Suspended until the first user gesture.
// Eight bars per loop. Each part uses chord steps, so the melody can
// answer the same rhythm with a different harmony on the second pass.
const MAJ = [0, 4, 7, 11, 14],
  MIN = [0, 3, 7, 10, 14],
  DOM = [0, 4, 7, 10, 14],
  SIX = [0, 4, 7, 9, 14]
const SUS = [0, 5, 7, 10, 14],
  ADD = [0, 3, 7, 10, 17]
const tracks = [
  // Harbour disco
  {
    bpm: 116,
    key: 55,
    changes: [
      [0, MAJ],
      [9, MIN],
      [5, MAJ],
      [7, DOM]
    ],
    bass: [0, 3, 6, 10, 14],
    chord: [2, 7, 10, 13],
    lead: [0, 4, 7, 10, 12],
    line: [2, 1, 0, 4, 2, 3, 1, 2, 0, 2],
    drum: [0, 4, 8, 12]
  },
  // Spring jazz
  {
    bpm: 108,
    key: 57,
    changes: [
      [0, MIN],
      [5, DOM],
      [3, MAJ],
      [-2, SIX]
    ],
    bass: [0, 3, 8, 11],
    chord: [0, 6, 11],
    lead: [2, 5, 9, 10, 14],
    line: [1, 2, 3, 2, 0, 4, 3, 1, 2, 0],
    drum: [0, 7, 10]
  },
  // Dusk on the jetty
  {
    bpm: 94,
    key: 53,
    changes: [
      [0, SIX],
      [4, MIN],
      [9, MIN],
      [5, MAJ]
    ],
    bass: [0, 6, 8],
    chord: [0, 9],
    lead: [0, 3, 6, 8, 11, 14],
    line: [0, 2, 1, 3, 2, 1, 1, 0, 2, 4, 3, 2],
    drum: [0, 6, 11]
  },
  // Northern lights
  {
    bpm: 106,
    key: 57,
    changes: [
      [0, ADD],
      [-4, MAJ],
      [3, MAJ],
      [-2, SIX]
    ],
    bass: [0, 8, 14],
    chord: [0],
    lead: [0, 6, 10, 13],
    line: [2, 4, 0, 2, 3, 4, 2, 1],
    drum: [0, 10]
  },
  // Rooftop shuffle
  {
    bpm: 122,
    key: 55,
    changes: [
      [0, MIN],
      [5, DOM],
      [-2, MAJ],
      [-3, DOM]
    ],
    bass: [0, 4, 7, 12, 15],
    chord: [2, 6, 8, 13],
    lead: [3, 4, 7, 10, 14],
    line: [1, 2, 3, 4, 3, 2, 2, 0, 1, 3],
    drum: [0, 6, 9, 14]
  },
  // Phase plane
  {
    bpm: 130,
    key: 54,
    changes: [
      [0, MIN],
      [-4, MAJ],
      [3, SIX],
      [-2, SUS]
    ],
    bass: [2, 6, 10, 14],
    chord: [0, 8],
    lead: [0, 2, 4, 6, 8, 10, 12, 14],
    line: [0, 2, 3, 2, 4, 3, 2, 1, 0, 1, 2, 0, 1, 3, 4, 2],
    drum: [0, 4, 8, 12]
  },
  // Schoolyard break
  {
    bpm: 114,
    key: 55,
    changes: [
      [0, SIX],
      [5, MAJ],
      [9, MIN],
      [7, SUS]
    ],
    bass: [0, 3, 7, 8, 11, 14],
    chord: [0, 5, 10],
    lead: [0, 3, 6, 8, 10, 13, 15],
    line: [2, 2, 0, 2, 4, 1, 3, 2, 1, 2, 1, 0, 1, 0],
    drum: [0, 3, 7, 10, 14]
  }
]
const hz = (n) => 440 * 2 ** ((n - 69) / 12)
export class Sound {
  constructor(settings) {
    this.cfg = settings
    this.id = 0
    this.step = 0
    this.next = 0
  }
  unlock() {
    if (!this.ctx) {
      const Device = window.AudioContext || window.webkitAudioContext
      if (!Device) return
      try {
        this.ctx = new Device()
      } catch {
        return
      }
      const a = this.ctx
      this.out = a.createGain()
      this.music = a.createGain()
      this.fx = a.createGain()
      const comp = a.createDynamicsCompressor(),
        ana = (this.ana = a.createAnalyser())
      comp.threshold.value = -13
      comp.ratio.value = 3
      comp.knee.value = 10
      ana.fftSize = 512
      ana.smoothingTimeConstant = 0.64
      this.bins = new Uint8Array(ana.frequencyBinCount)
      this.music.connect(this.out)
      this.fx.connect(this.out)
      this.out.connect(comp)
      comp.connect(ana)
      ana.connect(a.destination)
      const buf = (this.noise = a.createBuffer(1, a.sampleRate, a.sampleRate))
      const data = buf.getChannelData(0)
      for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1
      const delay = a.createDelay(),
        echo = a.createGain()
      echo.gain.value = 0.18
      delay.delayTime.value = 0.263
      this.music.connect(delay)
      delay.connect(echo)
      echo.connect(this.out)
      this.apply()
    }
    if (this.ctx.state === 'suspended') this.ctx.resume().catch(() => {})
  }
  apply() {
    if (!this.ctx) return
    const t = this.ctx.currentTime
    this.out.gain.setTargetAtTime(this.cfg.sound ? 0.63 : 0, t, 0.018)
    this.music.gain.setTargetAtTime(this.cfg.music ? 0.35 : 0, t, 0.06)
    this.fx.gain.setTargetAtTime(0.62, t, 0.012)
  }
  note(freq, end, dur, amp, type = 'sine', when = 0, bus = this.fx, attack = 0.005) {
    const a = this.ctx
    if (!a) return
    const t = a.currentTime + when,
      o = a.createOscillator(),
      g = a.createGain()
    o.type = type
    o.frequency.setValueAtTime(freq, t)
    o.frequency.exponentialRampToValueAtTime(end, t + dur * 0.81)
    g.gain.setValueAtTime(0.0001, t)
    g.gain.linearRampToValueAtTime(amp, t + attack)
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur)
    o.connect(g)
    g.connect(bus)
    o.start(t)
    o.stop(t + dur + 0.03)
  }
  puff(freq, dur, amp, when = 0, bus = this.fx) {
    const a = this.ctx
    if (!a) return
    const t = a.currentTime + when,
      o = a.createBufferSource(),
      g = a.createGain(),
      f = a.createBiquadFilter()
    o.buffer = this.noise
    f.type = 'bandpass'
    f.frequency.value = freq
    f.Q.value = 0.73
    g.gain.setValueAtTime(0.0001, t)
    g.gain.linearRampToValueAtTime(amp, t + 0.007)
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur)
    o.connect(f)
    f.connect(g)
    g.connect(bus)
    o.start(t, Math.random() * 0.4)
    o.stop(t + dur)
  }
  cue(type, value = true, level = 0) {
    if (!this.ctx || !this.cfg.sound) return
    const n = this.note.bind(this),
      p = this.puff.bind(this)
    switch (type) {
      case 'departure':
        p(2180, 0.433, 0.23)
        n(250, 560, 0.418, 0.139, 'triangle', 0, this.fx, 0.082)
        n(462, 921, 0.376, 0.069, 'sine', 0.091, this.fx, 0.064)
        break
      case 'arrival':
        p(1700, 0.239, 0.14)
        n(880, 880, 0.147, 0.114)
        n(1320, 1320, 0.349, 0.098, 'sine', 0.098)
        break
      case 'hover':
        n(477, 560, 0.054, 0.082)
        break
      case 'tap':
        n(490, 700, 0.09, 0.26)
        n(830, 1050, 0.095, 0.125, 'sine', 0.049)
        break
      case 'back':
        n(391, 210, 0.14, 0.23)
        break
      case 'count':
        n(555, 510, 0.18, 0.31)
        p(1300, 0.07, 0.13)
        break
      case 'go':
        n(830, 863, 0.34, 0.34)
        n(1245, 1293, 0.32, 0.084)
        break
      case 'serve':
        p(2600, 0.32, 0.12)
        n(560, 190, 0.24, 0.17)
        break
      case 'jump':
        n(244, 666, 0.208, 0.36)
        n(390, 820, 0.16, 0.061, 'triangle')
        break
      case 'dive':
        p(1380, 0.34, 0.44)
        n(290, 75, 0.21, 0.16)
        break
      case 'land':
        p(457, 0.085, 0.25)
        n(128, 63, 0.105, 0.18)
        break
      case 'hit':
      case 'smash': {
        const smash = type === 'smash',
          v = 1 + Math.min(12, level) * 0.027
        n(249 * v, 64, 0.228, 0.74)
        p(smash ? 2100 : 1150, 0.128, smash ? 0.98 : 0.53)
        n(454 * v, 123, 0.089, 0.23, 'triangle')
        if (smash) {
          p(358, 0.34, 0.67)
          n(138, 40, 0.39, 0.73)
        }
        break
      }
      case 'wall':
      case 'net':
        p(540, 0.16, 0.33)
        n(275, 111, 0.21, 0.25)
        break
      case 'overtime':
        n(219, 261, 0.46, 0.34, 'triangle')
        n(392, 522, 0.43, 0.28, 'sine', 0.24)
        break
      case 'point':
      case 'end': {
        const notes = value ? [62, 66, 69, 74] : [62, 60, 55]
        if (type === 'end') notes.push(...(value ? [78, 81, 86] : [50]))
        p(1170, 0.52, 0.45)
        notes.forEach((v, i) => {
          n(hz(v), hz(v), 0.43, 0.32, 'triangle', i * 0.085)
          n(hz(v + 12), hz(v + 12), 0.26, 0.137, 'sine', i * 0.085)
        })
      }
    }
  }
  update(venue, paused, inGame) {
    const a = this.ctx
    if (!a || a.state !== 'running') return null
    if (this.id !== venue) {
      this.id = venue
      this.step = 0
      this.next = a.currentTime + 0.08
    }
    if (paused || !this.cfg.sound || !this.cfg.music) this.next = a.currentTime
    else {
      if (this.next < a.currentTime - 0.05) this.next = a.currentTime + 0.012
      const { bpm, key, changes, bass, chord, lead, line, drum } = tracks[venue]
      const beat = 60 / (bpm * (inGame ? 1 : 0.88)),
        m = this.music
      while (this.next < a.currentTime + 0.095) {
        const k = this.step % 16,
          bar = Math.floor(this.step / 16),
          [offset, voicing] = changes[bar % 4],
          root = key + offset
        const shuffle = (venue === 4 ? 0.155 : venue === 1 ? 0.096 : 0) * (k % 2)
        const d = Math.max(0, this.next - a.currentTime) + shuffle * beat * 0.25
        const pitch = (v, gain, dur, type = 'sine', shift = 0, attack = 0.012, bend = 1) =>
          this.note(hz(v) * bend, hz(v), dur, gain, type, d + shift, m, attack)
        if (drum.includes(k) && (inGame || k % 8 === 0 || k === 10)) {
          this.note(136, 42, 0.231, 0.55, 'sine', d, m)
          this.puff(580, 0.069, 0.14, d, m)
        }
        if ((k === 4 || k === 12) && venue !== 3) {
          this.puff(1520, 0.173, 0.34, d, m)
          this.puff(2970, 0.19, 0.143, d + 0.022, m)
          this.note(196, 111, 0.135, 0.128, 'triangle', d, m)
        }
        if (k % 2 === 0 && (inGame || k % 4))
          this.puff(7550, k === 14 ? 0.18 : 0.085, k % 4 ? 0.121 : 0.049, d, m)
        if (bass.includes(k)) {
          const n = root - (k >= 14 ? 5 : 12)
          pitch(n, 0.31, beat * 1.09, venue === 4 || venue === 2 ? 'sine' : 'triangle', 0, 0.009, 1.055)
          pitch(n + 12, 0.088, beat * 0.55, 'triangle')
        }
        if (chord.includes(k)) {
          const smooth = venue === 3 || venue === 5 || venue === 2
          for (let j = 0; j < 4; j++) {
            const note = root + voicing[j]
            pitch(
              note,
              smooth ? 0.119 : 0.132,
              beat * (smooth ? 4.2 : venue === 1 ? 2.15 : 1.14),
              'sine',
              0.009 * j,
              smooth ? 0.073 : 0.014,
              0.999 + j * 0.001
            )
            if (smooth) pitch(note + 12, 0.038, beat * 3.6, 'triangle', 0.016 * j, 0.113, 1.004)
          }
        }
        const idx = lead.indexOf(k),
          answer = bar % 8 >= 4
        if (idx >= 0 && (bar % 4 !== 3 || k < 10) && (inGame || k % 4 !== 2)) {
          const part = (idx + bar * lead.length + (answer ? 2 : 0)) % line.length
          const degree = line[part],
            n = root + voicing[degree] + (degree === 4 && venue !== 5 ? 0 : 12)
          const type = [0, 6].includes(venue) ? 'triangle' : 'sine'
          const len = venue === 3 ? 2.86 : venue === 5 ? 0.96 : 1.64
          pitch(n, 0.139, beat * len, type, 0, 0.009, venue === 6 ? 1.055 : 1)
          if ([1, 2, 3, 4].includes(venue)) pitch(n + 12, 0.044, venue === 3 ? 0.51 : 0.232, 'sine', 0.007)
          if (venue === 3) pitch(n + 19, 0.022, 0.65, 'sine', 0.01)
          if (venue === 5) pitch(n + 12, 0.026, 0.58, 'triangle', 0.011, 0.024, 1.008)
        }
        this.next += beat * 0.25
        this.step++
      }
    }
    if (venue === 5) {
      this.ana.getByteFrequencyData(this.bins)
      return this.bins
    }
  }
}
