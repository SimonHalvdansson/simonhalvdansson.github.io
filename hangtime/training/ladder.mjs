import { series } from './duel.mjs'
const N = Number(process.argv[2] || 200)
const records = []
for (let i = 0; i < 5; i++) {
  for (let j = Math.max(0, i - 2); j <= i; j++) {
    const stats = series(i, j, N, 783107 + 3000 * i + 600 * j)
    console.log(i, j, JSON.stringify(stats))
    if (i !== j) records.push([i, j, stats.wins])
  }
}
// Fit relative ratings on matches between adjacent levels and levels two apart.
// Fix the middle tier as anchor; count a win/loss pseudopair for extreme splits.
const e = [0, 0, 0, 0, 0]
for (let loop = 0; loop < 400; loop++) {
  for (let [i, j, w] of records) {
    let d = 30 * ((N * w + 1) / (N + 2) - 1 / (1 + 10 ** ((e[j] - e[i]) / 400)))
    e[i] += d
    e[j] -= d
  }
}
console.log(
  'Ratings',
  e.map((x) => Math.round((x + 1200 - e[2]) / 10) * 10)
)
