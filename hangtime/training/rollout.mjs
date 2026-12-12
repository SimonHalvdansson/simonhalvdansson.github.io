import { duel } from './duel.mjs'
import { rng } from '../src/sim.js'
import { readFileSync, writeFileSync } from 'node:fs'
const [n, epoch] = process.argv.slice(2).map(Number)
const r = rng(9281 + epoch)
const weights = epoch > 0 ? JSON.parse(readFileSync('training/candidate.json', 'utf8')) : null
const data = []
for (let k = 0; k < n; k++) {
  const a = Math.floor(r() * 5)
  const b = r() < 0.47 ? a : Math.floor(r() * 5)
  duel(a, b, 13001 + epoch * n + k, { explore: [0.52, 0.38, 0.34, 0.27, 0.22][epoch], weights }, data)
}
const f = new Float32Array(data.length * 18)
data.forEach((row, i) => f.set(row, i * 18))
writeFileSync('training/rollouts.bin', f)
console.log(n, 'matches', data.length, 'examples')
