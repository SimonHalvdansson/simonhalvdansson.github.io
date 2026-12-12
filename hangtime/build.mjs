import { build } from 'esbuild'
import { copyFileSync, mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs'
import path from 'node:path'

const out = process.argv[2] || 'dist'
const standalone = process.argv[3] || 'portable/Hangtime.html'
const utf = (file) => readFileSync(file, 'utf8')
const read = (file) => utf(path.join(out, file))
const write = (file, body) => writeFileSync(path.join(out, file), body)
const bundle = {
  entryPoints: ['src/main.js'],
  bundle: true,
  minify: true,
  format: 'iife',
  target: ['es2020'],
  legalComments: 'inline',
  assetNames: 'assets/[name]'
}
mkdirSync(path.join(out, 'assets'), { recursive: true })
await build({ ...bundle, loader: { '.webp': 'file' }, outfile: path.join(out, 'game.js') })
for (const [source, file] of [
  ['index.html', 'index.html'],
  ['src/style.css', 'game.css'],
  ['assets/logo.svg', 'assets/logo.svg'],
  ['assets/volley.svg', 'assets/volley.svg'],
  ['assets/roster.webp', 'assets/roster.webp'],
  ...['italic', 'normal'].map((s) => [
    'node_modules/@fontsource-variable/rubik/files/rubik-latin-wght-' + s + '.woff2',
    'assets/rubik-' + s + '.woff2'
  ])
])
  copyFileSync(source, path.join(out, file))
write('.nojekyll', '')
let notice = 'Hangtime • Third-party notices\n'
for (const name of [
  'three',
  'lucide',
  'peerjs',
  '@fontsource-variable/rubik',
  'peerjs-js-binarypack',
  'webrtc-adapter',
  'sdp',
  'eventemitter3',
  '@msgpack/msgpack'
]) {
  const license = ['LICENSE', 'LICENSE.md', 'LICENSE.txt']
    .map((f) => 'node_modules/' + name + '/' + f)
    .find(existsSync)
  if (!license) throw Error('Missing license for ' + name)
  notice += '\n' + name + '\n' + utf(license) + '\n'
}
write('NOTICES.txt', notice)

// File URLs cannot load a module graph in some browsers. Keep the portable
// version as a self-contained classic script and inline the remaining assets.
const js = (await build({ ...bundle, loader: { '.webp': 'dataurl' }, write: false })).outputFiles[0].text
const inline = (s) =>
  s.replace(/\.\/assets\/([\w-]+\.(webp|svg|woff2))/g, (_, name, ext) => {
    const bytes = readFileSync(path.join(out, 'assets', name))
    return (
      'data:' +
      (ext === 'woff2' ? 'font/woff2' : ext === 'svg' ? 'image/svg+xml' : 'image/webp') +
      ';base64,' +
      bytes.toString('base64')
    )
  })
const html = inline(
  read('index.html')
    .replace(/<link\s+rel="preload"[^>]*>/g, '')
    .replace(/<link\s+rel="stylesheet"[^>]*>/, () => '<style>' + read('game.css') + '</style>')
).replace(/<script\s+[^>]*src="\.\/game.js"[^>]*><\/script>/, () => {
  return (
    '<script>' +
    js.replace(/<\/script/gi, '<\\/script') +
    '</script>\n' +
    '<template id="notices">' +
    notice.replaceAll('&', '&amp;').replaceAll('<', '&lt;') +
    '</template>'
  )
})
if (!html.includes('<script>') || !html.includes('<style>')) throw Error('Could not inline the application')
mkdirSync(path.dirname(standalone), { recursive: true })
writeFileSync(standalone, html)
console.log('Built ' + out + '/index.html and ' + standalone)
