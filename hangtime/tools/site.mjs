// This Pages repository serves hangtime/ directly. Source artwork and HTML
// already live here. Copy the tested browser bundle and the two licensed fonts.
import { copyFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
for (const file of ['game.js', 'game.css', 'NOTICES.txt', '.nojekyll']) {
  copyFileSync(join('dist', file), file)
}
for (const name of readdirSync('dist/assets')) {
  if (name.endsWith('.woff2')) copyFileSync(join('dist', 'assets', name), join('assets', name))
}
console.log('Pages files updated in the game directory.')
