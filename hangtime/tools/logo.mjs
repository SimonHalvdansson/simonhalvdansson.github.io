// Generate the flat fallback logo from the same curves as the 3D sign.
import fs from 'node:fs'
import { shield, flashes, title, star, markings } from '../src/crest.js'
const type = JSON.parse(fs.readFileSync(new URL('../src/letters.json', import.meta.url), 'utf8'))
const hex = (c) => '#' + c.toString(16).padStart(6, '0')
const path = (points) =>
  points
    .map((p, i) => (i === 0 ? 'M' : p.length === 2 ? 'L' : p.length === 4 ? 'Q' : 'C') + p.join(' '))
    .join('') + 'Z'
const text = (word, x, width, fill) => {
  let d = '',
    w = 0
  for (const ch of word) {
    const [step, strings] = type[ch]
    for (const data of strings) {
      let j = 0
      const next = () => [data[j++] + w, -data[j++]].join(' ')
      d += 'M' + next()
      while (j < data.length) {
        const op = data[j++]
        d += op + next() + (op === 'Q' ? ' ' + next() : '')
      }
      d += 'Z'
    }
    w += step - 20
  }
  return (
    '<path fill="' +
    hex(fill) +
    '" transform="translate(' +
    (x - width / 2) +
    ' 53) scale(' +
    width / w +
    ' .1514)" d="' +
    d +
    '"/>'
  )
}
const ball = `<circle r="78" fill="#081c41"/><circle r="69" fill="#fff9ef"/>
  <g stroke="#152846" stroke-width="2" stroke-linejoin="round"><path d="M-20-66Q9-26 0 0Q-11 34-52 46A69 69 0 0 1-67 14Q-11 0-20-66" fill="#0bbcb4"/><path d="M0 0Q-3-41-40-56A69 69 0 0 1 10-68Q29-37 19-12Q42 14 69 12A69 69 0 0 1 56 40Q15 36 0 0" fill="#ff801b"/><path d="M0 0Q40-31 67-13M-27 63 Q1 45 19 15M54 43Q38 51 28 62" fill="none"/></g>
  <circle r="69" fill="url(#shine)"/>`
const start = '<svg xmlns="http://www.w3.org/2000/svg" '
const gradient =
  '<defs><radialGradient id="shine" cx=".3" cy=".2" r=".8"><stop stop-color="#fff" stop-opacity=".39"/><stop offset=".55" stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#60211a" stop-opacity=".24"/></radialGradient></defs>'
const out =
  start +
  'width="1130" height="650" viewBox="0 0 565 325" role="img" aria-label="Hangtime">' +
  gradient +
  '<path d="' +
  path(shield) +
  '" fill="#081b42" stroke="#203a61" stroke-width="7"/>' +
  flashes.map(([color, points]) => '<path fill="' + hex(color) + '" d="' + path(points) + '"/>').join('') +
  markings
    .map(
      ([k, x, y, s]) =>
        '<path transform="translate(' +
        x +
        ' ' +
        y +
        ') scale(' +
        s +
        ')" fill="' +
        (k < 0 ? '#fff9ee' : '#ffcc19') +
        '" stroke="#081b42" stroke-linejoin="round" stroke-width="5" d="' +
        path(star) +
        '"/>'
    )
    .join('') +
  '<g transform="translate(363 85)">' +
  ball +
  '</g>' +
  '<g transform="translate(283 203.5) rotate(-5.33) skewX(-7)">' +
  title.map(([word, c, x, w]) => text(word, x, w, c)).join('') +
  '</g></svg>'
fs.writeFileSync(new URL('../assets/logo.svg', import.meta.url), out)
fs.writeFileSync(
  new URL('../assets/volley.svg', import.meta.url),
  start + 'viewBox="-80 -80 160 160">' + gradient + ball + '</svg>'
)
