import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync, existsSync, readdirSync } from 'node:fs'
const read = (file) => readFileSync(file, 'utf8')
test('static distribution can be mounted below a repository subpath', () => {
  const html = read('dist/index.html'),
    css = read('dist/game.css'),
    js = read('dist/game.js')
  assert.match(html, /<title>Hangtime/)
  assert.ok(existsSync('dist/.nojekyll'))
  const files = [...html.matchAll(/(?:href|src)="([^"]+)"/g), ...css.matchAll(/url\(["']?([^'")]+)["']?\)/g)]
  for (const [, name] of files) {
    assert.ok(name.startsWith('./'))
    assert.ok(existsSync('dist/' + name))
  }
  for (const id of ['stockholm', 'lund', 'tyreso', 'ntnu', 'bcg', 'harmonic', 'varmdo']) {
    const name = './assets/' + id + '.webp'
    assert.ok(js.includes(name) && existsSync('dist/' + name))
    assert.ok(html.includes(`rel="preload" as="image" href="${name}"`))
  }
  const expected = [
    'bcg',
    'ducks',
    'harmonic',
    'roster',
    'lund',
    'ntnu',
    'posts',
    'stockholm',
    'tyreso',
    'varmdo'
  ].map((k) => k + '.webp')
  assert.deepEqual(
    readdirSync('dist/assets').sort(),
    [...expected, 'logo.svg', 'volley.svg', 'rubik-italic.woff2', 'rubik-normal.woff2'].sort()
  )
  assert.ok(!html.includes('fox.webp'))
  for (const id of ['prevView', 'nextView', 'orbitHome', 'viewToggle', 'photo', 'flight'])
    assert.ok(html.includes('id="' + id + '"'))
  assert.ok(read('dist/NOTICES.txt').includes('Rubik'))
})
test('portable file embeds the artwork, fonts, scripts and notices', () => {
  const html = read('portable/Hangtime.html')
  assert.ok(!/<script[^>]+src=|<link[^>]+stylesheet|\.\/assets\//i.test(html))
  assert.match(html, /<script>/)
  assert.match(html, /id="notices"/)
  assert.ok((html.match(/data:image\/webp;base64,/g) || []).length >= 9)
  assert.equal((html.match(/data:font\/woff2;base64,/g) || []).length, 2)
})
