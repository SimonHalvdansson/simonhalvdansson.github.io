import { views } from './viewpoints.js'
import { courts } from './court.js'

// Use names instead of indexes, so reordering the tour does not break links.
const slug = (name) =>
  name
    .toLowerCase()
    .replace(/^lth · /, '')
    .replaceAll('ø', 'o')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')
const stops = views.map((list) => list.map(([name]) => slug(name)))
export function tourHash(id, exploring, stop) {
  const key = courts[id].id
  if (!exploring) return '#rally=' + key
  const place = stops[id][stop - 1]
  return '#explore=' + key + (place ? '/' + place : '')
}
export function readTour(hash) {
  const p = new URLSearchParams(hash.replace(/^#/, ''))
  if (p.has('join')) return null
  const exploring = p.has('explore')
  const value = p.get(exploring ? 'explore' : 'rally')
  if (!value) return null
  const [key, name] = value.split('/')
  const id = courts.findIndex((v) => v.id === key)
  if (id < 0) return null
  const stop = exploring && name ? stops[id].indexOf(name) + 1 : 0
  return { id, exploring, stop }
}
