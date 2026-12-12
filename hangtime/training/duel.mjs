import { createGame, step, DT } from '../src/sim.js'
import { Bot } from '../src/bot.js'
export function duel(a, b, seed, opts = {}, rows) {
  const g = createGame({ server: seed % 2, countdown: 0, duration: opts.duration || 100 })
  const bots = [new Bot(0, a, seed * 2029 + 17, opts), new Bot(1, b, seed * 1831 + 13, opts)]
  const touches = []
  let hits = 0,
    aces = 0
  function log(event, i, ball) {
    if (event === 'hit' || event === 'smash') {
      const intent = bots[i].intent
      if (intent) touches.push({ ...intent, i })
      hits++
    }
    if (event === 'point') {
      if (ball.hits <= 1) aces++
      if (rows)
        for (let k = 0; k < touches.length; k++) {
          const { features, a, i: player } = touches[k]
          rows.push([...features, a, (player === i ? 1 : -1) * Math.pow(0.84, touches.length - k - 1)])
        }
      touches.length = 0
    }
  }
  for (let t = 0; !g.finished && t < (g.duration + 60) / DT; t++) {
    step(g, [bots[0].input(g), bots[1].input(g)], log)
  }
  return {
    wins: g.score[0] > g.score[1] ? 1 : 0,
    hits,
    aces,
    best: g.best,
    points: g.rallies,
    diff: g.score[0] - g.score[1]
  }
}
export function series(a, b, N = 20, start = 0, opts = {}) {
  const sum = {}
  for (let n = 0; n < N; n++) {
    const match = duel(a, b, n + 1 + start, opts)
    for (const [k, v] of Object.entries(match)) sum[k] = (sum[k] || 0) + v
  }
  return Object.fromEntries(Object.entries(sum).map(([k, v]) => [k, +(v / N).toFixed(2)]))
}
