import { previews } from './art.js'
import { roster, jerseys, asHex, skin } from './roster.js'
import {
  Bot,
  Shirt,
  Shuffle,
  UsersRound,
  Target,
  ChevronLeft,
  ChevronRight,
  MapPin,
  Settings,
  Gamepad2,
  Volume2,
  VolumeX,
  Pause,
  RotateCcw,
  Play,
  Copy,
  Link,
  X,
  Trophy,
  Orbit,
  Camera,
  Check,
  createElement
} from 'lucide'
import { courts } from './court.js'
import { levels } from './bot.js'
const icons = {
  Bot,
  Shirt,
  Shuffle,
  UsersRound,
  Target,
  ChevronLeft,
  ChevronRight,
  MapPin,
  Settings,
  Gamepad2,
  Volume2,
  VolumeX,
  Pause,
  RotateCcw,
  Play,
  Copy,
  Link,
  X,
  Trophy,
  Orbit,
  Camera,
  Check
}
export const $ = (q) => document.querySelector(q)
export const icon = (name) => '<span data-ico="' + name + '"></span>'
// Chunkier versions of the lobby symbols stay legible at phone sizes.
const lobbySymbols = {
  Bot: '<g fill="currentColor" stroke="none"><circle cx="12" cy="3.1" r="2.05"/><path d="M11 4h2v4h-2zM0 13q0-2 2.4-2v7Q0 18 0 16zm24 0q0-2-2.4-2v7q2.4 0 2.4-2z"/><path fill-rule="evenodd" d="M7 7h10a3.5 3.5 0 0 1 3.5 3.5v7A3.5 3.5 0 0 1 17 21H7a3.5 3.5 0 0 1-3.5-3.5v-7A3.5 3.5 0 0 1 7 7zm-.2 6.5a1.95 1.95 0 1 0 3.9 0 1.95 1.95 0 0 0-3.9 0zm6.5 0a1.95 1.95 0 1 0 3.9 0 1.95 1.95 0 0 0-3.9 0z"/></g>',
  UsersRound:
    '<g fill="currentColor" stroke="none"><circle cx="6" cy="7.1" r="4.15"/><circle cx="17.9" cy="7.1" r="4.15"/><path d="M.1 19a5.75 6.25 0 0 1 11.5 0v2H.1zm12.4 0a5.7 6.25 0 0 1 11.4 0v2H12.5z"/></g>',
  Target:
    '<circle cx="11.5" cy="12.5" r="9.4"/><circle cx="11.5" cy="12.5" r="4.8" stroke-width="2"/><path d="M11.5 12.5l9-9" stroke-width="2.1"/><path fill="currentColor" stroke="none" d="M17 7V3l3-3v4h4l-3 3z"/>'
}
export function decorate(el) {
  for (const target of el.querySelectorAll('span[data-ico]')) {
    const svg = createElement(icons[target.dataset.ico])
    if (lobbySymbols[target.dataset.ico]) svg.innerHTML = lobbySymbols[target.dataset.ico]
    if (target.dataset.ico === 'Gamepad2') svg.prepend(svg.lastElementChild)
    svg.setAttribute('aria-hidden', 'true')
    target.replaceChildren(svg)
  }
}
export const button = (action, text, cls = '', symbol = '', main = false) =>
  `<button class="cta ${cls}" data-action="${action}" ${main ? 'data-primary' : ''}>${symbol ? icon(symbol) : ''}${text}</button>`
export const textBtn = (action, text) => `<button class="text" data-action="${action}">${text}</button>`
export const stepper = (id, label, value, cls = '') =>
  `<div class="row ${cls}"><button data-action="${id}-" aria-label="Previous ${label}">${icon('ChevronLeft')}</button><strong>${value}</strong><button data-action="${id}+" aria-label="Next ${label}">${icon('ChevronRight')}</button></div>`
const setting = (id, title, state) =>
  `<div class="setting"><span>${title}</span><button data-action="${id}" class="${state === true ? 'active' : ''}" aria-label="${title}" ${typeof state === 'boolean' ? 'aria-pressed="' + state + '"' : ''}>${typeof state === 'boolean' ? (state ? 'On' : 'Off') : state}</button></div>`
export function dialog(title, ico, html, layout = '', close = true) {
  const d = $('#dialog'),
    last = $('#heading')?.textContent.trim() === title ? document.activeElement?.dataset.action : null
  const mobile = matchMedia('(max-aspect-ratio:94/100)').matches
  d.hidden = false
  $('#lobby').inert = true
  $('#play').inert = true
  $('#lobby').className = 'open ' + layout
  const updating = $('#heading')?.textContent.trim() === title
  d.className = layout + (updating ? ' updating' : '')
  d.innerHTML = `<div class="sheet ${layout.includes('wide') ? 'wide' : layout.includes('help') ? 'help' : ''}">
    <div class="inside"><h1 id="heading">${ico ? icon(ico) : ''}${title}</h1>${html}</div>
    ${close ? '<button class="round close" aria-label="Close" data-action="back">' + icon('X') + '</button>' : ''}</div>`
  decorate(d)
  let target =
    [...d.querySelectorAll('button')].find((b) => b.dataset.action === last) ||
    d.querySelector('[data-primary]') ||
    d.querySelector('button')
  if (
    target &&
    (document.body.classList.contains('pad') || (!mobile && !document.body.classList.contains('touch')))
  )
    target.focus({ preventScroll: true })
}
export function dismiss() {
  $('#dialog').hidden = true
  $('#dialog').replaceChildren()
  $('#lobby').inert = false
  $('#play').inert = false
  $('#lobby').className = ''
  document.activeElement?.blur()
}
export function showCourt(i) {
  const c = courts[i]
  $('#location').textContent = c.label
  $('#picker').title = c.spot + ' · Choose a court'
  $('#dots').innerHTML = courts
    .map(
      (v, j) =>
        `<button data-action="court${j}" aria-label="${v.label}" title="${v.spot}" aria-pressed="${i === j}" class="${i === j ? 'chosen' : ''}"></button>`
    )
    .join('')
}
export function picker(i, room) {
  const cards = courts
    .map(
      (v, j) =>
        `<button data-action="court${j}" title="${v.spot}" class="card ${j === i ? 'chosen' : ''}" ${j === i ? 'data-primary' : ''}><b>${v.label}</b></button>`
    )
    .join('')
  dialog(
    'Choose a court',
    'MapPin',
    '<div class="locations">' +
      cards +
      '</div><p id="spot">' +
      courts[i].spot +
      '</p>' +
      (room
        ? ''
        : '<div class="tourOptions">' +
          button('tour', 'Watch rally', '', 'Play') +
          button('explore', 'Explore', 'yellow', 'Orbit') +
          '</div>'),
    'left wide'
  )
  for (const [j, el] of document.querySelectorAll('.locations .card').entries()) {
    el.prepend(previews[courts[j].id])
    const fn = () => ($('#spot').textContent = courts[j].spot)
    el.addEventListener('pointerenter', fn)
    el.addEventListener('focus', fn)
  }
}
export function solo(p) {
  const n = p.level
  const elo = [720, 950, 1200, 1390, 1780][n]
  const description = [
    'Learning to return the ball',
    'Comfortable trading shots',
    'Mixes setups and attacks',
    'Chases corners and spikes',
    'Quick reads and sharp dives'
  ][n]
  // Preserve focus, the mounted sheet, and the last rendered frame of the
  // portrait when changing bot or clock. Only the values are different.
  const selected = $('#opponentName')
  if (selected) {
    selected.textContent = levels[n].name
    $('#opponentRating').textContent = elo + ' bot Elo'
    $('#opponentHint').textContent = description
    $('#roundLength').textContent = p.duration + ' sec'
    return
  }
  dialog(
    'Play solo',
    'Bot',
    stepper(
      'bot',
      'opponent',
      '<span class="botname"><span id="opponentName">' +
        levels[n].name +
        '</span><em id="opponentRating">' +
        elo +
        ' bot Elo</em></span><canvas width="152" height="152" aria-hidden="true" id="portrait"></canvas>',
      'blue'
    ) +
      '<p class="sub" id="opponentHint">' +
      description +
      '</p>' +
      stepper('duration', 'match length', '<span id="roundLength">' + p.duration + ' sec</span>') +
      button('start', 'Start match', 'yellow', '', true),
    'left small'
  )
}
export function settings(p) {
  dialog(
    'Settings',
    'Settings',
    setting('sound', 'Sound', p.sound) +
      setting('music', 'Music', p.music) +
      setting('motion', 'Motion', p.motion) +
      setting('rumble', 'Controller vibration', p.rumble) +
      setting('touchUI', 'Touch controls', p.touchUI ? 'On' : 'Auto') +
      setting('quality', 'Graphics', ['Low', 'Auto', 'High'][p.quality]) +
      button('back', 'Done', 'yellow', 'Check', true)
  )
}
export function help(tab) {
  const split = ['Keyboard', 'Xbox', 'Touch']
    .map(
      (str, i) =>
        `<button class="${i === tab ? 'on' : ''}" data-action="tab${i}" aria-pressed="${i === tab}">${str}</button>`
    )
    .join('')
  const bindings = [
    ['WASD / ↑ ← ↓ →', 'Space', 'Shift / X', 'Drag or Q / E', 'C', 'Esc', 'R'],
    ['Left stick / D-pad', 'A', 'X / B', 'Right stick', 'Press right stick', 'Menu', 'Y'],
    ['Left thumb', 'Jump', 'Dive', 'Drag on right', 'Double-tap right', 'Ⅱ', '↻']
  ][tab]
  dialog(
    'Controls',
    'Gamepad2',
    `<div class="split">${split}</div>
    <div class="controls">${['Move & aim', 'Jump', 'Dive', 'Turn camera', 'Reset camera', 'Pause', 'Re-serve in practice'].map((title, i) => '<span>' + title + '</span><b><kbd>' + bindings[i] + '</kbd></b>').join('')}</div>
    <p class="rules">Land the ball on the other side. Score more points before time runs out. A tie goes to sudden death.</p>
    <p class="rules">Follow the ring. Face your target at contact. Get directly under the ball for height, then jump and dive near the net to spike. Each hit makes it fall faster.</p>
    ${button('back', 'Got it', 'yellow', '', true)}`,
    'help'
  )
}
export function dress(p) {
  const style = skin(p)
  $('#wardrobe').title = 'Change character · ' + style.name + ' #' + style.number
  $('#wardrobe').style.setProperty('--uniform', asHex(style.shirt.base))
  if (!$('#faces')) return
  $('#fullName').textContent = style.name
  $('#playerRole').textContent = style.kind
  $('#shirtName').textContent = style.shirt.name
  const num = $('#jerseyNumber')
  if (document.activeElement !== num || Number(num.value) !== p.number) num.value = String(p.number)
  for (const el of document.querySelectorAll('#faces button,#swatches button')) {
    const [category, id] = el.dataset.action.split(':')
    const selected = category === 'kit' ? id === p.kit : id === p.character
    el.setAttribute('aria-pressed', String(selected))
    if (category === 'pick') el.toggleAttribute('data-primary', selected)
  }
}
export function character(p) {
  const heads = roster
    .map(
      (a) =>
        '<button type="button" data-action="pick:' +
        a.id +
        '" title="' +
        a.name +
        ' · ' +
        a.kind +
        '" aria-label="' +
        a.name +
        ', ' +
        a.kind +
        '" style="--x:' +
        (a.index % 5) * 25 +
        '%;--y:' +
        (Math.floor(a.index / 5) * 100) / 3 +
        '%;--ground:' +
        asHex(a.ground) +
        '" ' +
        (p.character === a.id ? 'data-primary' : '') +
        '><span></span></button>'
    )
    .join('')
  const clothes = jerseys
    .map(
      (j) =>
        '<button type="button" data-action="kit:' +
        j.id +
        '" aria-label="' +
        j.name +
        ' jersey" title="' +
        j.name +
        '" style="--kit:' +
        asHex(j.base) +
        ';--patch:' +
        asHex(j.ink) +
        '">' +
        icon('Check') +
        '</button>'
    )
    .join('')
  dialog(
    'Character',
    'Shirt',
    '<div class="identity" aria-live="polite"><strong id="fullName"></strong><span id="playerRole"></span>' +
      '<button data-action="shuffle" title="Surprise me" aria-label="Random character">' +
      icon('Shuffle') +
      '</button></div>' +
      '<div id="faces" role="group" aria-label="Players">' +
      heads +
      '</div>' +
      '<div class="kitLine"><span>Jersey <strong id="shirtName"></strong></span>' +
      stepper(
        'number',
        'jersey number',
        '<span class="numeral">#<input aria-label="Jersey number" type="text" inputmode="numeric" autocomplete="off" maxlength="2" id="jerseyNumber"/></span>'
      ) +
      '</div>' +
      '<div id="swatches" role="group" aria-label="Jersey color">' +
      clothes +
      '</div>' +
      button('back', 'Done', 'yellow', 'Check'),
    'left locker'
  )
  const number = $('#jerseyNumber')
  number.addEventListener('focus', () => number.select())
  number.addEventListener('blur', () => {
    number.value = String(p.number)
  })
  number.addEventListener('keydown', (e) => {
    if (e.code === 'Enter' || e.code === 'NumpadEnter') number.blur()
  })
  dress(p)
}
function versus(link) {
  const player = (p, id, label) => {
    const s = skin(p)
    return (
      '<div class="rival">' +
      '<canvas aria-hidden="true" width="152" height="152" id="' +
      id +
      '" style="--uniform:' +
      asHex(s.shirt.base) +
      '"></canvas>' +
      '<small>' +
      label +
      '</small><b>' +
      s.name +
      '</b><span>' +
      s.shirt.name +
      ' #' +
      s.number +
      '</span></div>'
    )
  }
  return (
    '<div class="pair">' +
    player(link.self, 'selfFace', 'You') +
    '<b>VS</b>' +
    player(link.friend, 'friendFace', 'Friend') +
    '</div>'
  )
}
export function friend(code, p) {
  const join = button('join', 'Join', code ? 'yellow' : '', '', !!code)
  const host = button('host', 'Create room', code ? '' : 'yellow', '', !code)
  dialog(
    'Play a friend',
    'UsersRound',
    '<button id="quickChange" data-action="character" aria-label="Change character">' +
      icon('Shirt') +
      skin(p).name +
      ' · ' +
      skin(p).shirt.name +
      ' #' +
      p.number +
      icon('ChevronRight') +
      '</button>' +
      '<label for="room">Room code</label><input id="room" spellcheck="false" autocapitalize="characters" autocorrect="off" maxlength="14" placeholder="Enter code" autocomplete="off">' +
      '<div class="inline">' +
      host +
      join +
      '</div>' +
      textBtn('direct', 'Direct invite') +
      '<p class="sub">Codes use PeerJS for introductions. WebRTC connects the two browsers.</p>',
    'left'
  )
  $('#room').value = code
  $('#room').addEventListener('paste', (e) => {
    const text = e.clipboardData?.getData('text/plain') || ''
    const match = text.match(/(?:[#?&]join=)([a-z0-9]{7})/i)
    if (match) {
      e.preventDefault()
      $('#room').value = match[1].toUpperCase()
    }
  })
}
export function room(link, state, p, reason = '') {
  const code = link?.code
  if (state === 'error') {
    dialog(
      'Connection closed',
      'UsersRound',
      '<p id="reason"></p>' + button('friend', 'Try again', 'yellow', '', true) + textBtn('home', 'Main menu')
    )
    $('#reason').textContent = reason
  } else if (state === 'connected') {
    dialog(
      'Friend joined',
      'UsersRound',
      versus(link) +
        `<button class="roomCourt" data-action="courts" title="${courts[p.court].spot}" aria-label="${courts[p.court].label} · Change court">
          ${courts[p.court].label}<span>Change</span></button>` +
        stepper('duration', 'match length', p.duration + ' sec') +
        button('online', 'Start match', 'yellow', '', true),
      'left'
    )
    $('.roomCourt').prepend(previews[courts[p.court].id])
  } else if (state === 'ticket') {
    dialog(
      'Direct invite',
      'Link',
      '<p>' +
        (link.host
          ? 'Send this invite to your friend. Paste their reply below.'
          : 'Send this reply back to your host. Keep this window open.') +
        '</p>' +
        button('ticket', link.host ? 'Copy invite' : 'Copy reply', 'yellow', 'Copy', true) +
        '<textarea rows="2" readonly id="ticket" aria-label="Your message"></textarea>' +
        (link.host
          ? '<textarea rows="2" placeholder="Paste reply" aria-label="Friend reply" id="reply"></textarea>' +
            button('apply', 'Connect')
          : '<p>Waiting for host…</p>')
    )
    $('#ticket').value = link.ticket
  } else if (state === 'waiting') {
    dialog(
      'Connected',
      'Check',
      versus(link) +
        (link.court == null
          ? ''
          : `<div class="roomCourt" aria-live="polite">${courts[link.court].label}</div>`) +
        '<p>Waiting for your friend to start the match…</p>' +
        button('home', 'Leave room'),
      'left'
    )
    if (link.court != null) $('.roomCourt').prepend(previews[courts[link.court].id])
  } else if (link.host && (state === 'offline' || state === 'ready' || state === 'opening')) {
    dialog(
      'Your room',
      'UsersRound',
      `<button class="code" title="Copy room code" data-action="copy">${code}</button>` +
        '<p id="roomstatus">' +
        (state === 'offline'
          ? 'Room service unavailable. This code works between tabs here. Use a direct invite for another device.'
          : state === 'ready'
            ? 'Waiting for your friend…'
            : 'Contacting room service…') +
        '</p>' +
        (location.protocol === 'file:'
          ? button('copy', 'Copy code', 'yellow', 'Copy', true)
          : '<div class="inline">' +
            button('copy', 'Code', '', 'Copy') +
            button('share', 'Link', 'yellow', 'Link', true) +
            '</div>') +
        '<p class="sub">Keep this screen open. Share only with your friend.</p>' +
        textBtn('direct', 'Direct invite'),
      'left'
    )
  } else dialog('Connecting', 'UsersRound', '<p>Setting up WebRTC…</p>' + button('back', 'Cancel'), 'left')
}
export function direct() {
  dialog(
    'Direct invite',
    'Link',
    '<p>Exchange two messages instead of a room code. These may include network addresses. Only share them with your friend.</p>' +
      button('offer', 'Make invite', 'yellow', '', true) +
      '<textarea rows="3" placeholder="Or paste an invite here" aria-label="Host invite" id="reply"></textarea>' +
      button('answer', 'Make reply')
  )
}
export function results(g, i, net, mine, theirs, series, opponentName) {
  const vict = g.score[i] > g.score[1 - i]
  const mode = net ? (mine ? 'Waiting…' : theirs ? 'Accept rematch' : 'Rematch') : 'Rematch'
  dialog(
    vict ? 'You win!' : 'Good game!',
    vict ? 'Trophy' : 'Target',
    `<div class="final"><small>YOU</small><b>${g.score[i]} – ${g.score[1 - i]}</b><small>${opponentName}</small></div>
    <div class="statline"><div><strong>${g.best}</strong><span>Best rally</span></div><div><strong>${g.stats[i].hits}</strong><span>Touches</span></div><div><strong>${g.stats[i].dives}</strong><span>Dive hits</span></div></div>
    <p>Series · ${series[i]} – ${series[1 - i]}</p>` +
      (mine
        ? '<p>Your friend can accept the rematch.</p>'
        : button('again', mode, 'yellow', 'RotateCcw', true)) +
      (!net ? textBtn('solo', 'Change opponent') : '') +
      textBtn('home', net ? 'Leave room' : 'Main menu'),
    '',
    false
  )
}
let toastTime
export function notify(str) {
  $('#toast').textContent = str
  clearTimeout(toastTime)
  toastTime = setTimeout(() => ($('#toast').textContent = ''), 2600)
}
export function paused(mode, remote) {
  dialog(
    remote ? 'Friend paused' : 'Paused',
    'Pause',
    (remote
      ? '<p>Waiting for your friend to resume…</p>'
      : button('resume', 'Resume', 'yellow', 'Play', true)) +
      (mode !== 'online' ? button('again', 'Restart', '', 'RotateCcw') : '') +
      textBtn('help', 'Controls') +
      textBtn('settings', 'Settings') +
      textBtn('home', mode === 'online' ? 'Leave room' : 'Main menu'),
    '',
    false
  )
}
export function toggleSound(p) {
  const el = $('#sound')
  el.innerHTML = icon(p.sound ? 'Volume2' : 'VolumeX')
  el.setAttribute('aria-label', p.sound ? 'Mute sound' : 'Enable sound')
  decorate(el)
}
export function bootError(error) {
  $('#boot').hidden = false
  $('#boot span').textContent = error
}
