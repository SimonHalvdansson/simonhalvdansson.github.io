// The build writes relative files for a static host and
// embeds data URLs in the optional single-file version.
import stockholm from '../assets/stockholm.webp'
import lund from '../assets/lund.webp'
import tyreso from '../assets/tyreso.webp'
import ntnu from '../assets/ntnu.webp'
import bcg from '../assets/bcg.webp'
import harmonic from '../assets/harmonic.webp'
import varmdo from '../assets/varmdo.webp'
import ducks from '../assets/ducks.webp'
import posts from '../assets/posts.webp'

function decode(src, priority) {
  const image = new Image()
  image.alt = ''
  image.fetchPriority = priority
  image.src = src
  image.decode().catch(() => {})
  return image
}

// Decode the small previews during boot. Reuse the same elements in the
// picker and friend room, even in the single-file build.
const thumbnails = { stockholm, lund, tyreso, ntnu, bcg, harmonic, varmdo }
export const previews = Object.fromEntries(
  Object.entries(thumbnails).map(([id, src]) => [id, decode(src, 'low')])
)

// The larger textures only start loading when headed to their court.
let billboard, screens
export function courtArt(id) {
  if (id === 'bcg') return (billboard ||= decode(ducks, 'auto'))
  if (id === 'harmonic') return (screens ||= decode(posts, 'auto'))
}
