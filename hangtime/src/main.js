import { Prediction } from './prediction.js'
import { step, createGame, DT, empty, move, flight, serve, clamp } from './sim.js'
import { Bot, levels } from './bot.js'
import { courts } from './court.js'
import { courtArt } from './art.js'
import { Stage } from './scene.js'
import { Sound } from './audio.js'
import { Travel } from './journey.js'
import { readTour, tourHash } from './tour-link.js'
import { Explorer } from './explore.js'
import { Input } from './input.js'
import { command, valid, validEffect } from './protocol.js'
import { Link, clean } from './link.js'
import * as ui from './interface.js'
import { roster, jerseys, appearance, validLook, preset, opponent, teams, skin } from './roster.js'
const { $ } = ui,
  durations = [60, 100, 180],
  INTRO_TIME = 3.2
const storeKey = 'hangtime.v1'
const prefs = {
  ...preset('rufus'),
  court: 0,
  duration: 100,
  level: 1,
  motion: !matchMedia('(prefers-reduced-motion: reduce)').matches,
  quality: 1,
  sound: true,
  music: true,
  rumble: true,
  touchUI: false
}
try {
  const old = JSON.parse(localStorage.getItem(storeKey) || localStorage.getItem('bump1') || '{}')
  for (const k of Object.keys(prefs)) if (typeof old[k] === typeof prefs[k]) prefs[k] = old[k]
} catch {}
Object.assign(prefs, appearance(prefs))
if (!courts[prefs.court]) prefs.court = 0
if (![0, 1, 2].includes(prefs.quality)) prefs.quality = 1
if (!durations.includes(prefs.duration)) prefs.duration = 100
if (![0, 1, 2, 3, 4].includes(prefs.level)) prefs.level = 1
const save = () => {
  try {
    localStorage.setItem(storeKey, JSON.stringify(prefs))
  } catch {}
}
let wardrobeReturn = ''
let stage,
  controls,
  trip = null,
  travelKit = null,
  tourIndex = 0,
  demoBots,
  prediction = null
const audio = new Sound(prefs)
let g = null,
  bot = null,
  mode = '',
  local = 0,
  menu = '',
  link = null,
  tab = 0,
  linkState = '',
  reason = '',
  roomInput = ''
let paused = false,
  myPause = false,
  remotePaused = false,
  acc = 0,
  fly = 0,
  round = 0,
  series = [0, 0],
  myVote = false,
  theirVote = false
let lastCount = -1,
  word = '',
  until = 0,
  lastFrame = 0,
  lastTx = 0,
  lastRx = 0,
  slow = 0,
  measured = 0
const playing = () => !!g && mode !== 'tour' && !paused && !g.finished
const opponentName = () => (link ? 'RIVAL' : levels[prefs.level].name)
const rnd = () => crypto.getRandomValues(new Uint32Array(1))[0]
function show(key) {
  if (menu !== key) $('#toast').textContent = ''
  menu = key
  switch (key) {
    case '':
      ui.dismiss()
      break
    case 'character':
      ui.character(prefs)
      break
    case 'solo':
      ui.solo(prefs)
      stage.preview($('#portrait'), opponent(prefs.level, prefs))
      break
    case 'friend':
      ui.friend(roomInput, prefs)
      break
    case 'room':
      // Preview the host's choice without changing the guest's saved court.
      if (linkState === 'waiting' && link.court != null) stage.load(link.court)
      ui.room(link, linkState, prefs, reason)
      if (link?.friend && $('#friendFace')) {
        stage.preview($('#selfFace'), link.self)
        stage.preview($('#friendFace'), link.friend)
      }
      break
    case 'direct':
      ui.direct()
      break
    case 'courts':
      ui.picker(prefs.court, !!link)
      break
    case 'settings':
      ui.settings(prefs)
      break
    case 'help':
      ui.help(tab)
      break
    case 'pause':
      ui.paused(mode, remotePaused && !myPause)
      break
    case 'end':
      ui.results(g, local, mode === 'online', myVote, theirVote, series, opponentName())
      break
  }
}
let lastTour = ''
function setTourAddress(hash) {
  if (lastTour === hash) return
  lastTour = hash
  try {
    history.replaceState(null, '', location.pathname + location.search + hash)
  } catch {}
}
function home() {
  setTourAddress('')
  link?.stop()
  link = null
  mode = ''
  g = null
  paused = false
  myPause = remotePaused = false
  local = 0
  demoBots = null
  prediction = null
  stage.explorer.set(false, true)
  $('#tour').hidden = true
  controls.clear()
  stage.load(prefs.court)
  stage.reset()
  document.body.classList.remove('match')
  $('#lobby').hidden = false
  $('#play').hidden = true
  $('#intro').hidden = true
  $('#tips').textContent = ''
  $('#ping').hidden = true
  roomInput = ''
  show('')
  ui.showCourt(prefs.court)
}
function close() {
  if (trip) {
    endFlight()
    return
  }
  if (!menu) return
  if (menu === 'character') {
    show(wardrobeReturn)
    if (document.body.classList.contains('pad') || document.body.classList.contains('keys'))
      $(wardrobeReturn ? '#quickChange' : '#wardrobe')?.focus()
    wardrobeReturn = ''
    return
  }
  if (menu === 'tour') {
    travelTo(prefs.court, () => {
      home()
      show('courts')
    })
    return
  }
  if (menu === 'end') {
    home()
    return
  }
  if (menu === 'pause') {
    if (myPause) pause(false)
    return
  }
  if (menu === 'courts' && link) {
    show('room')
    return
  }
  if (menu === 'room') {
    link?.stop()
    link = null
    stage.load(prefs.court)
    show('friend')
    return
  }
  if (menu === 'direct') {
    show('friend')
    return
  }
  if (paused) show('pause')
  else show('')
}
function travelTo(i, arrive) {
  if (trip || link) return
  if (stage.id === i || !prefs.motion) {
    arrive()
    return
  }
  courtArt(courts[i].id)
  travelKit ||= new Travel()
  trip = travelKit
  trip.start(stage.id, i)
  trip.arrive = arrive
  trip.resume = document.activeElement
  controls.clear()
  stage.explorer.locked = true
  $('#flight').hidden = false
  $('#destination strong').textContent = courts[i].label
  $('#destination').classList.remove('arrived')
  document.body.classList.add('flying')
  $('#lobby').inert = true
  $('#tour').inert = true
  audio.cue('departure')
}
function land() {
  if (!trip.arrive) return
  const arrive = trip.arrive
  trip.arrive = null
  arrive()
}
function endFlight() {
  if (!trip) return
  document.body.classList.remove('flying')
  $('#flight').hidden = true
  $('#lobby').inert = !$('#dialog').hidden
  $('#tour').inert = false
  stage.explorer.locked = false
  land()
  const resume = trip.resume
  travelKit.resume = null
  trip = null
  audio.cue('arrival')
  if (document.body.classList.contains('pad')) {
    const list = controls.choices()
    if (list.includes(resume)) resume.focus()
    else controls.first()?.focus()
  }
}
function flightFrame(dt) {
  const view = trip.advance(dt)
  $('#destination').classList.toggle('arrived', view.caption)
  if (view.landed) land()
  if (view.done) endFlight()
}
function choose(i) {
  if (g || trip || (link && !(link.host && link.friend && menu === 'courts'))) return
  const next = (i + courts.length) % courts.length
  const select = () => {
    prefs.court = next
    save()
    stage.load(next)
    ui.showCourt(next)
  }
  if (link) {
    select()
    link.send('court', { court: next })
    show('room')
    return
  }
  if (menu === 'courts') close()
  travelTo(next, select)
}
function tourHint() {
  const pad = document.body.classList.contains('pad')
  const touch = document.body.classList.contains('touch') || matchMedia('(pointer:coarse)').matches
  return stage.explorer.active
    ? pad
      ? 'Sticks to move · LT / RT zoom · D-pad views · X reset'
      : touch
        ? 'Drag to orbit · Pinch to zoom'
        : 'Drag to orbit · Scroll to zoom · WASD to pan · [ ] views'
    : tourIndex + 1 + ' / ' + courts.length + '   ·   ' + stage.players.map((p) => p.style.name).join(' vs ')
}
function openTour(i, reset = false, explore = stage.explorer.active) {
  tourIndex = (i + courts.length) % courts.length
  const venue = courts[tourIndex]
  if (mode !== 'tour') {
    controls.clear()
    show('')
    mode = menu = 'tour'
    $('#lobby').hidden = true
    $('#tour').hidden = false
    if (document.body.classList.contains('pad')) $('#keep').focus()
  }
  $('#tourTitle').textContent = venue.label
  $('#tourPlace').textContent = venue.spot
  if (!reset) {
    stage.explorer.set(explore)
    stage.explorer.reset(tourIndex)
    stage.explorer.blend = Number(explore)
  }
  update('#viewName', stage.explorer.stopName)
  stage.load(tourIndex)
  stage.reset()
  stage.lineup(
    tourIndex === 1 ? [preset('hilbert'), preset('isak')] : [prefs, opponent((tourIndex + 3) % 5, prefs)]
  )
  $('#tourHint').textContent = tourHint()
  g = createGame({ duration: 100, countdown: 0 })
  demoBots = [new Bot(0, 3, 73451 + tourIndex), new Bot(1, 3, 16247 + tourIndex)]
  g.ball.delay = 0.57
  acc = 0
  fly = prefs.motion && !reset && !explore ? INTRO_TIME : 0
}
function tourFrame(dt) {
  stage.explorer.update(dt, controls, prefs.motion)
  setTourAddress(tourHash(tourIndex, stage.explorer.active, stage.explorer.stop))
  update('#tourHint', tourHint())
  update('#viewName', stage.explorer.custom ? 'Free camera' : stage.explorer.stopName)
  const bar = $('#landmarks'),
    busy = String(!!stage.explorer.route)
  if (bar.getAttribute('aria-busy') !== busy) bar.setAttribute('aria-busy', busy)
  if (fly > 0) fly = Math.max(0, fly - dt)
  else acc += dt
  stage.turn = prefs.motion ? 0.21 * Math.sin(0.4 * g.tick * DT) : 0
  while (acc >= DT) {
    acc -= DT
    step(g, [demoBots[0].input(g), demoBots[1].input(g)], (e, i, b) => {
      stage.effect(e, i, b, g)
      if (['hit', 'smash', 'point', 'net', 'wall'].includes(e)) audio.cue(e, i === 0, g.ball.hits)
    })
    if (g.finished) {
      openTour(tourIndex, true)
      break
    }
  }
}
function start(next, again = false, remote) {
  if (!again) {
    round = 0
    series = [0, 0]
  }
  myVote = theirVote = false
  local = next === 'online' && !link.host ? 1 : 0
  mode = next
  myPause = remotePaused = paused = false
  const practice = mode === 'practice'
  const venue = remote?.court ?? prefs.court
  const duration = remote?.duration ?? prefs.duration
  round++
  g = createGame({
    duration,
    server: practice ? 0 : (round - 1) % 2,
    practice,
    countdown: again ? 1.7 : 2.55
  })
  bot = next !== 'online' ? new Bot(1, practice ? 1 : prefs.level, rnd()) : null
  if (link) {
    link.ack = 0
    prediction = local ? new Prediction() : null
    link.input = empty()
    lastRx = lastTx = 0
    if (!local) link.send('start', { court: venue, duration, again })
  }
  stage.load(venue)
  stage.reset()
  stage.cpu = !!bot
  stage.lineup(
    link ? teams(local, link.self, link.friend) : [prefs, opponent(practice ? 1 : prefs.level, prefs)]
  )
  controls.clear()
  controls.turn = controls.aim = stage.turn = 0
  show('')
  $('#lobby').hidden = true
  $('#play').hidden = false
  document.body.classList.add('match')
  $('#opponent').textContent = opponentName()
  $('#score').hidden = practice
  $('#training').hidden = !practice
  $('#ping').hidden = !link
  $('#introtext strong').textContent = courts[venue].label
  $('#introtext small').textContent = courts[venue].spot
  $('#skip').hidden = !!link && !!local
  $('#tips').textContent = ''
  $('#call').className = ''
  $('#call').textContent = ''
  word = ''
  lastCount = -1
  until = 0
  acc = 0
  fly = again || (!prefs.motion && !link) || practice ? 0 : INTRO_TIME
  $('#intro').hidden = fly === 0
  $('#hud').hidden = $('#touch').hidden = fly > 0
  refresh()
}
function skip() {
  if (trip) {
    endFlight()
    return true
  }
  if (fly <= 0) return false
  if (!link || local === 0) {
    fly = 0
    $('#intro').hidden = true
    link?.send('skip')
  }
  return true
}
function reset() {
  if (g?.practice && playing()) {
    serve(g, 0, 0.46)
    g.point = 0
    stage.reset({ keepCamera: true })
    bot = new Bot(1, 1, rnd())
    audio.cue('tap')
  }
}
function pause(value = true, fromPeer = false) {
  if (!g || g.finished || value === (fromPeer ? remotePaused : myPause)) return
  if (fromPeer) remotePaused = value
  else myPause = value
  paused = myPause || remotePaused
  acc = 0
  controls.clear()
  if (!fromPeer) link?.send('pause', { value })
  if (link) {
    link.input = empty()
    prediction?.clear()
    if (!local && value) snapshot()
  }
  show(paused ? 'pause' : '')
}
function finish() {
  if (menu === 'end') return
  const win = g.score[0] > g.score[1] ? 0 : 1
  series[win]++
  paused = false
  refresh()
  $('#call').className = ''
  controls.clear()
  audio.cue('end', win === local)
  show('end')
}
function announce(text, duration = 750, gold = false) {
  word = text
  until = performance.now() + duration
  const el = $('#call')
  el.textContent = text
  el.className = 'show' + (gold ? ' gold' : '')
}
function effect(type, i, b) {
  if (!g) return
  if (!link || !local)
    link?.send('fx', { event: type, id: i, pos: b ? { x: b.x, y: b.y, z: b.z } : undefined })
  stage.effect(type, i, b, g)
  if (type !== 'end' && (i === local || !['land', 'jump', 'dive'].includes(type)))
    audio.cue(type, i === local, g.ball.hits)
  if (type === 'point') {
    if (!g.practice) announce(i === local ? '+1 POINT' : opponentName() + ' +1', 890, i === local)
    else if (i === 0) announce('Nice shot!', 730, true)
  }
  if (type === 'overtime') announce('SUDDEN DEATH', 1380, true)
  if ((type === 'hit' || type === 'smash') && i === local) {
    if (prefs.rumble && document.body.classList.contains('pad')) {
      const pad = Array.from(navigator.getGamepads?.() || []).find((x) => x?.vibrationActuator)
      try {
        pad?.vibrationActuator
          ?.playEffect('dual-rumble', {
            duration: 65,
            strongMagnitude: type === 'smash' ? 0.66 : 0.16,
            weakMagnitude: 0.32
          })
          ?.catch(() => {})
      } catch {}
    }
  }
}
function refresh() {
  if (!g) return
  if (fly > 0) {
    update('#mine', 0)
    update('#theirs', 0)
    update('#time', Math.floor(g.time / 60) + ':' + String(g.time % 60).padStart(2, '0'))
    return
  }
  if (!$('#intro').hidden) $('#intro').hidden = true
  if ($('#hud').hidden) $('#hud').hidden = $('#touch').hidden = false
  const count = Math.ceil(g.countdown)
  if (lastCount !== count) {
    if (count > 0) {
      announce(String(count), 970, true)
      audio.cue('count')
    } else {
      announce('GO!', 480, true)
      audio.cue('go')
    }
    lastCount = count
  }
  if (word && performance.now() > until) {
    $('#call').className = ''
    $('#call').textContent = ''
    word = ''
  }
  if (g.practice) {
    update('#touches', g.ball.hits + ' touch' + (g.ball.hits === 1 ? '' : 'es'))
    const touch =
      prefs.touchUI || document.body.classList.contains('touch') || matchMedia('(pointer:coarse)').matches
    const pad = document.body.classList.contains('pad')
    let tips = [
      pad
        ? 'Left stick to move · A to jump · X to dive'
        : touch
          ? 'Drag on the left to move. Tap Jump to rise.'
          : 'WASD to move · Space to jump · Shift to dive',
      'Follow the ring. Face the direction you want to hit.',
      'Get under the ball for height. Dive near the net to spike.',
      pad
        ? 'Y to re-serve · Menu to pause'
        : touch
          ? 'Tap ↻ to re-serve at any time.'
          : 'R to re-serve · Esc to pause'
    ]
    update('#tips', tips[Math.floor((g.tick * DT) / 5)] || '')
  } else {
    update('#mine', g.score[local])
    update('#theirs', g.score[1 - local])
    const secs = Math.ceil(g.time)
    update('#time', g.ot ? 'OT' : Math.floor(secs / 60) + ':' + String(secs % 60).padStart(2, '0'))
    $('#time').style.color = secs <= 10 ? '#ffce00' : ''
  }
  if (link) update('#ping', (link.rtt || '<1') + ' ms')
}
function update(q, val) {
  const e = $(q)
  if (e.textContent !== String(val)) e.textContent = String(val)
}
function connect(kind, code = '', ticket = '') {
  link?.stop()
  linkState = 'opening'
  reason = ''
  const host = kind === 'host' || kind === 'offer'
  const session = new Link(
    host,
    code,
    (state, why) => {
      if (link !== session) return
      if (state === 'error') {
        home()
        linkState = 'error'
        reason = why
        show('room')
        return
      }
      if (state === 'connected') {
        // Start becomes available after the remote player is known. The
        // reliable, ordered channel also carries the start and rematch.
        state = 'sync'
        session.send('character', host ? { ...session.self, court: prefs.court } : session.self)
        session.later(() => {
          if (!session.friend)
            session.fail('Character sync timed out. Check that you both have the latest game.')
        }, 12000)
      }
      linkState = state
      show('room')
    },
    receive
  )
  link = session
  session.self = appearance(prefs)
  if (kind === 'offer' || kind === 'answer') {
    linkState = 'connecting'
    show('room')
    link.direct(ticket)
  } else {
    show('room')
    link.start()
  }
}
function receive(m) {
  if (!link?.online) return
  const hostCourt = !link.host && Number.isInteger(m.court) && !!courts[m.court]
  if (m.type === 'character' && !g && !link.friend) {
    if (!validLook(m))
      return link.fail('Could not load your friend’s player. Check that both games are up to date.')
    link.friend = appearance(m)
    if (hostCourt) link.court = m.court
    linkState = link.host ? 'connected' : 'waiting'
    show('room')
    return
  }
  if (!link.friend) return
  if (m.type === 'court' && !g && hostCourt && link.court !== m.court) {
    link.court = m.court
    show('room')
    return
  }
  if (m.type === 'start' && hostCourt && durations.includes(m.duration) && (!g || (g.finished && myVote))) {
    start('online', !!g, m)
    return
  }
  if (!g || mode !== 'online') return
  if (m.type === 'pause' && typeof m.value === 'boolean') {
    pause(m.value, true)
  } else if (m.type === 'vote' && g.finished) {
    theirVote = true
    show('end')
    if (!local && myVote) start('online', true)
  } else if (!local && m.type === 'input' && !paused && !g.finished) {
    if (!Number.isSafeInteger(m.serial) || m.serial <= link.ack || m.serial > 1e7) return
    link.ack = m.serial
    const u = command(m)
    u.jump ||= link.input.jump
    u.dive ||= link.input.dive
    link.input = u
  } else if (local) {
    if (m.type === 'frame' && !g.finished && valid(m.state)) {
      const snap = m.state
      if (snap.tick < lastRx || snap.duration !== g.duration) return
      lastRx = snap.tick
      if (!paused) prediction.correct(snap, g, m.ack, link.rtt)
      snap.practice = false
      g = snap
      fly = clamp(Number(m.fly) || 0, 0, INTRO_TIME)
      if (g.finished) finish()
    } else if (m.type === 'skip') fly = 0
    else if (m.type === 'fx' && validEffect(m)) {
      effect(m.event, m.id, m.pos)
    }
  }
}
async function share(key) {
  if (!link) return
  const text =
    key === 'copy'
      ? link.code
      : key === 'ticket'
        ? link.ticket
        : location.href.split('#')[0] + '#join=' + link.code
  try {
    await navigator.clipboard.writeText(text)
    ui.notify(key === 'share' ? 'Invite link copied' : key === 'copy' ? 'Room code copied' : 'Message copied')
  } catch {
    const el = document.createElement('textarea')
    el.readOnly = true
    el.value = text
    $('#dialog .inside').append(el)
    el.focus()
    el.select()
    ui.notify('Select and copy the message')
  }
}
function act(k) {
  if (!k) return
  if (trip) {
    if (k === 'land' || k === 'back') endFlight()
    return
  }
  audio.unlock()
  if (k !== 'sound') audio.cue(k === 'back' ? 'back' : 'tap')
  if (
    menu === 'character' &&
    (k.startsWith('pick:') || k.startsWith('kit:') || k.startsWith('number') || k === 'shuffle')
  ) {
    if (k === 'shuffle') {
      const other = (skin(prefs).index + 1 + (rnd() % (roster.length - 1))) % roster.length
      Object.assign(prefs, preset(roster[other].id))
    } else if (k.startsWith('pick:')) {
      const id = k.slice(5)
      if (id !== prefs.character) Object.assign(prefs, preset(id))
    } else if (k.startsWith('kit:')) {
      const id = k.slice(4)
      if (jerseys.some((j) => j.id === id)) prefs.kit = id
    } else prefs.number = (prefs.number + (k.endsWith('+') ? 1 : 99)) % 100
    ui.dress(prefs)
    save()
    return
  }
  if (/^court[0-6]$/.test(k)) return choose(+k[5])
  if (/^tab[0-2]$/.test(k)) {
    tab = +k[3]
    return show('help')
  }
  if (['music', 'rumble', 'sound', 'motion', 'quality', 'touchUI'].includes(k)) {
    prefs[k] = k === 'quality' ? (prefs.quality + 1) % 3 : !prefs[k]
    save()
    document.body.classList.toggle('still', !prefs.motion)
    document.body.classList.toggle('showpad', prefs.touchUI)
    stage.size()
    audio.apply()
    ui.toggleSound(prefs)
    if (k === 'sound') audio.cue('tap')
    if (menu === 'settings') show(menu)
    return
  }
  switch (k) {
    case 'prevView':
    case 'nextView':
    case 'orbitHome':
      if (stage.explorer.active)
        stage.explorer.jump(k === 'orbitHome' ? -stage.explorer.stop : k === 'prevView' ? -1 : 1)
      break
    case 'photo':
      stage.explorer.hide(true)
      break
    case 'view':
      controls.clear()
      stage.explorer.set(!stage.explorer.active)
      break
    case 'explore':
    case 'tour':
      openTour(prefs.court, false, k === 'explore')
      break
    case 'tournext':
    case 'tourprev': {
      const next = (tourIndex + (k === 'tournext' ? 1 : -1) + courts.length) % courts.length
      const explore = stage.explorer.active
      travelTo(next, () => {
        openTour(next, false, explore)
        fly = 0
      })
      break
    }
    case 'keep':
      prefs.court = tourIndex
      save()
      home()
      break
    case 'prev':
      choose(prefs.court - 1)
      break
    case 'next':
      choose(prefs.court + 1)
      break
    case 'back':
      close()
      break
    case 'home':
      home()
      break
    case 'solo':
      if (g) home()
      show('solo')
      break
    case 'friend':
      if (link) {
        link.stop()
        link = null
      }
      show('friend')
      break
    case 'character':
      if (link || g) return
      wardrobeReturn = menu === 'friend' ? 'friend' : ''
      if (wardrobeReturn) roomInput = $('#room').value
      show('character')
      break
    case 'settings':
    case 'courts':
      show(k)
      break
    case 'help':
      tab = document.body.classList.contains('pad')
        ? 1
        : prefs.touchUI || document.body.classList.contains('touch') || matchMedia('(pointer:coarse)').matches
          ? 2
          : 0
      show(k)
      break
    case 'bot+':
    case 'bot-':
      prefs.level = (prefs.level + (k.endsWith('+') ? 1 : 4)) % 5
      save()
      show('solo')
      break
    case 'duration+':
    case 'duration-':
      prefs.duration = durations[(durations.indexOf(prefs.duration) + (k.endsWith('+') ? 1 : 2)) % 3]
      save()
      show(menu)
      break
    case 'start':
      start('solo')
      break
    case 'practice':
      start('practice')
      break
    case 'pause':
      pause()
      break
    case 'skip':
      skip()
      break
    case 'reset':
      reset()
      break
    case 'resume':
      pause(false)
      break
    case 'again':
      if (!link) start(mode, true)
      else {
        myVote = true
        link.send('vote')
        if (theirVote && !local) start('online', true)
        else show('end')
      }
      break
    case 'host':
      connect('host')
      break
    case 'join': {
      const code = clean($('#room').value)
      if (code.length !== 7) {
        ui.notify('Enter a seven-character code')
        $('#room').focus()
        return
      }
      connect('join', code)
      break
    }
    case 'share':
    case 'copy':
    case 'ticket':
      share(k)
      break
    case 'online':
      if (link?.online && link.host && link.friend) start('online')
      break
    case 'direct':
      link?.stop()
      link = null
      show('direct')
      break
    case 'offer':
      connect('offer')
      break
    case 'answer':
    case 'apply': {
      const text = $('#reply').value.trim()
      if (!text) {
        ui.notify('Paste the entire message first')
        return
      }
      if (k === 'answer') connect('answer', '', text)
      else link.direct(text)
      break
    }
  }
}
function snapshot() {
  link.send('frame', { state: g, fly, ack: link.ack })
}
function advance(dt, now) {
  let tx = false
  if (fly > 0) {
    fly = Math.max(0, fly - dt)
    if (!fly) $('#intro').hidden = true
  } else {
    acc += dt
    while (acc >= DT && !g.finished) {
      acc -= DT
      const u = controls.take(local)
      if (local) {
        const serial = prediction.push(u)
        if (now - lastTx >= 31 || u.jump || u.dive || u.x !== link.input.x || u.z !== link.input.z) {
          link.send('input', { ...u, serial })
          lastTx = now
          link.input = { ...u, jump: false, dive: false }
        }
        if (!g.countdown && g.tick - lastRx < 24) {
          move(g.players[1], 1, u)
          const p = g.players[0]
          move(p, 0, { x: p.vx / 6.2, z: p.vz / 6.2 })
          flight(g.ball)
          g.tick++
        }
      } else {
        const input = bot ? bot.input(g) : link.input
        step(g, [u, input], effect)
        if (link) {
          input.jump = false
          input.dive = false
        }
      }
    }
  }
  if (link && !local && (now - lastTx >= 31 || g.finished)) {
    snapshot()
    lastTx = now
  }
  if (g.finished) finish()
  refresh()
}
function frame(now) {
  const delta = lastFrame ? Math.min(0.12, (now - lastFrame) / 1000) : 0
  lastFrame = now
  controls.poll(now)
  if (trip) flightFrame(delta)
  else if (mode === 'tour') tourFrame(delta)
  else if (playing()) {
    stage.turn = controls.view(delta)
    advance(delta, now)
  }
  const bins = audio.update(stage.id, paused, !!g)
  stage.tour = mode === 'tour'
  stage.draw(paused ? 0 : delta, g, local, fly / INTRO_TIME, bins, trip)
  if (prefs.quality === 1 && delta > 0 && g && !paused && !trip) {
    measured++
    if (delta > 0.029) slow++
    if (measured >= 120) {
      if (slow > 52 && stage.autoRes > 0.75) {
        stage.autoRes = Math.max(0.75, stage.autoRes * 0.8)
        stage.size()
      }
      measured = 0
      slow = 0
    }
  }
  requestAnimationFrame(frame)
}
async function boot() {
  ui.decorate(document)
  ui.toggleSound(prefs)
  ui.showCourt(prefs.court)
  ui.dress(prefs)
  document.body.classList.toggle('still', !prefs.motion)
  document.body.classList.toggle('showpad', prefs.touchUI)
  await Promise.allSettled([
    document.fonts.load('italic 800 36px Rubik'),
    document.fonts.load('normal 750 36px Rubik'),
    $('#logo').decode()
  ])
  stage = new Stage($('#world'), prefs, readTour(location.hash)?.id)
  stage.explorer = new Explorer($('#world'))
  controls = new Input({
    explorer: stage.explorer,
    playing,
    pause: () => pause(),
    back: close,
    unlock: () => audio.unlock(),
    skip,
    reset
  })
  document.addEventListener('input', (e) => {
    if (menu !== 'character' || e.target.id !== 'jerseyNumber') return
    const v = e.target.value.replace(/[^0-9]/g, '').slice(0, 2)
    if (v !== e.target.value) e.target.value = v
    if (!v) return
    prefs.number = Number(v)
    ui.dress(prefs)
    save()
  })
  document.addEventListener('pointerdown', () => document.body.classList.remove('keys'), { passive: true })
  document.addEventListener('click', (e) => act(e.target.closest('[data-action]')?.dataset.action))
  document.addEventListener('keydown', (e) => {
    if (e.code === 'Tab' || e.code.startsWith('Arrow')) document.body.classList.add('keys')
    if (e.code === 'Enter' && e.target.id === 'room') act('join')
    if (e.code === 'Tab' && menu) {
      const focus = controls.choices()
      if (focus.length) {
        e.preventDefault()
        focus[
          (focus.indexOf(document.activeElement) + (e.shiftKey ? -1 : 1) + focus.length) % focus.length
        ].focus()
      }
    }
  })
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      controls.clear()
      if (playing() && (!link || link.route !== 'Local WebRTC')) pause()
      audio.ctx?.suspend().catch(() => {})
    } else {
      lastFrame = 0
      audio.ctx?.resume().catch(() => {})
    }
  })
  $('#world').addEventListener('webglcontextlost', (e) => {
    e.preventDefault()
    if (playing()) pause()
    ui.bootError('Restoring 3D graphics…')
  })
  $('#world').addEventListener('webglcontextrestored', () => {
    $('#boot').hidden = true
    stage.map.invalidate()
    stage.size()
  })
  $('#boot').hidden = true
  // Reposition the dialog within the actually visible part of the page
  // when iOS or Android brings up the virtual keyboard.
  function fitKeyboard() {
    const v = window.visualViewport,
      el = $('#dialog')
    if (!v) return
    const active = v.height < innerHeight * 0.83
    el.style.top = active ? v.offsetTop + 'px' : ''
    el.style.height = active ? v.height + 'px' : ''
  }
  window.visualViewport?.addEventListener('resize', fitKeyboard)
  window.visualViewport?.addEventListener('scroll', fitKeyboard)
  function followLink() {
    if (link || (g && mode !== 'tour')) return
    const invite = new URLSearchParams(location.hash.slice(1)).get('join')
    const view = readTour(location.hash)
    if (!invite && !view) return
    if (trip) endFlight()
    if (invite) {
      if (mode === 'tour') home()
      roomInput = clean(invite)
      show('friend')
      try {
        history.replaceState(null, '', location.pathname + location.search)
      } catch {}
      return
    }
    // Previewing someone else's venue never changes the saved court.
    lastTour = ''
    controls.clear()
    openTour(view.id, false, view.exploring)
    if (view.stop) {
      stage.explorer.jump(view.stop)
      stage.explorer.update(0, controls, false)
    }
  }
  followLink()
  window.addEventListener('hashchange', followLink)
  frame(performance.now())
  function warmTravel() {
    if (!travelKit && prefs.motion && !g && !link && !menu && !document.hidden) {
      travelKit = new Travel()
      travelKit.warm(stage.renderer)
    }
  }
  if (window.requestIdleCallback) requestIdleCallback(warmTravel)
  else setTimeout(warmTravel, 650)
}
boot().catch((e) => {
  console.error(e)
  ui.bootError('Could not open the court. Enable WebGL 2 and reload in a current browser.')
})
