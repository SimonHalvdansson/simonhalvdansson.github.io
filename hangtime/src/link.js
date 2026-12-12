// Code rendezvous via PeerJS. A BroadcastChannel is used ONLY for discovery
// between two tabs of the same origin; even then gameplay travels over WebRTC.
// If rendezvous is down, a two-message SDP exchange needs no signaling service.
import { Peer } from 'peerjs'
import { clamp, empty } from './sim.js'
const alphabet = 'BCDFGHJKLMNPQRSTVWXYZ23456789'
const tag = 'hangtime-v1-'
export const clean = (s) =>
  String(s)
    .toUpperCase()
    .replace(/[^A-Z0-9]/g, '')
    .slice(0, 7)
function randomCode() {
  return Array.from(crypto.getRandomValues(new Uint8Array(7)), (v) => alphabet[v % alphabet.length]).join('')
}
const encode = (d) => btoa(JSON.stringify(d))
const decode = (s) => {
  if (s.length > 28000) throw Error()
  let d = JSON.parse(atob(s.trim()))
  if (!['offer', 'answer'].includes(d.type) || typeof d.sdp !== 'string') throw Error()
  return d
}
export class Link {
  constructor(host, code, status, receive) {
    this.host = host
    this.code = host ? randomCode() : clean(code)
    this.status = status
    this.receive = receive
    this.input = empty()
    this.timers = new Set()
    this.rtt = 0
    this.online = false
    this.closed = false
    this.last = performance.now()
  }
  later(fn, t) {
    const key = setTimeout(() => {
      this.timers.delete(key)
      if (!this.closed) fn()
    }, t)
    this.timers.add(key)
  }
  start() {
    if (!window.RTCPeerConnection) {
      this.fail('This browser does not support WebRTC.')
      return
    }
    const hostId = tag + this.code
    if ('BroadcastChannel' in window) {
      this.bc = new BroadcastChannel(hostId)
      this.bc.onmessage = (e) =>
        this.local(e.data).catch(() => {
          if (!this.online) this.cloud()
        })
      if (!this.host) this.bc.postMessage({ say: 'knock' })
    }
    this.later(
      () => {
        if (!this.pc && !this.online) this.cloud()
      },
      this.host ? 50 : 350
    )
    this.later(() => {
      if (this.host && !this.online && !this.published && !this.pc && !this.conn) this.status('offline')
      if (!this.host && !this.online) this.fail('Could not join. Check the code or try a direct invite.')
    }, 16000)
  }
  cloud() {
    if (this.peer || this.closed || this.online) return
    const id = tag + this.code
    const peer = (this.peer = new Peer(this.host ? id : undefined, { debug: 0, secure: true }))
    peer.on('open', () => {
      if (this.closed || this.online || this.pc) return
      if (this.host) {
        this.published = true
        this.status('ready')
      } else this.wirePeer(peer.connect(id, { reliable: true, serialization: 'json' }))
    })
    peer.on('error', (e) => {
      if (this.closed || this.online || this.pc) return
      if (e.type === 'unavailable-id') this.fail('That room code is taken. Please create a new room.')
      else if (this.host) this.status('offline')
      else if (e.type === 'peer-unavailable') this.fail('Room not found. Ask your friend to check the code.')
      else this.fail('Signaling unavailable. Try a direct invite.')
    })
    peer.on('connection', (c) => {
      if (!this.host || this.online || this.conn || this.pc) {
        c.on('open', () => {
          c.send({ type: 'busy' })
          this.later(() => c.close(), 150)
        })
        return
      }
      this.wirePeer(c)
    })
    peer.on('disconnected', () => {
      if (this.online || this.closed) return
      if (this.host) {
        this.status('offline')
        this.later(() => {
          if (!peer.destroyed && peer.disconnected && !this.online) peer.reconnect()
        }, 2800)
      }
    })
  }
  wirePeer(c) {
    this.conn = c
    this.later(() => {
      if (this.conn === c && !this.online)
        this.fail('Could not reach your friend. Check both networks and try again.')
    }, 18000)
    c.on('open', () => {
      if (this.closed || this.online) {
        c.close()
        return
      }
      this.open('PeerJS')
    })
    c.on('data', (data) => this.handle(data))
    c.on('error', () => this.fail('Unable to establish WebRTC. Try a different network.'))
    c.on('close', () => this.fail('Your friend disconnected.'))
  }
  async local(m) {
    if (this.closed || this.online || this.conn || !this.bc) return
    if (this.host && m.say === 'knock' && !this.pc) {
      this.bc.postMessage({ say: 'found' })
      this.makePC(false)
      this.timeout()
      this.bc.postMessage({ say: 'offer', desc: await this.description() })
    } else if (!this.host && m.say === 'found' && !this.pc) this.makePC(false)
    else if (!this.host && m.say === 'offer' && this.pc) {
      await this.pc.setRemoteDescription(m.desc)
      this.bc.postMessage({ say: 'answer', desc: await this.description() })
    } else if (this.host && m.say === 'answer' && this.pc) await this.pc.setRemoteDescription(m.desc)
  }
  makePC(useStun) {
    const pc = (this.pc = new RTCPeerConnection({
      iceServers: useStun ? [{ urls: 'stun:stun.l.google.com:19302' }] : []
    }))
    const wire = (ch) => {
      this.ch = ch
      ch.onopen = () => this.open(useStun ? 'Direct' : 'Local WebRTC')
      ch.onclose = () => this.fail('Your friend disconnected.')
      ch.onmessage = (e) => {
        if (typeof e.data !== 'string' || e.data.length > 24000) return
        try {
          this.handle(JSON.parse(e.data))
        } catch {}
      }
    }
    if (this.host) wire(pc.createDataChannel('hangtime'))
    else pc.ondatachannel = (e) => wire(e.channel)
    pc.onconnectionstatechange = () => {
      if (pc.connectionState === 'failed')
        this.fail('No route to your friend. Try a room code or another network.')
    }
  }
  async description() {
    const pc = this.pc
    await pc.setLocalDescription()
    if (pc.iceGatheringState !== 'complete')
      await new Promise((resolve) => {
        pc.onicegatheringstatechange = () => {
          if (pc.iceGatheringState === 'complete') resolve()
        }
        this.later(resolve, 4000)
      })
    return pc.localDescription.toJSON()
  }
  async direct(text) {
    try {
      if (!this.pc) this.makePC(true)
      if (text) {
        const d = decode(text)
        if (d.type !== (this.host ? 'answer' : 'offer')) throw Error()
        await this.pc.setRemoteDescription(d)
        if (this.host) {
          this.status('connecting')
          this.timeout()
          return
        }
      }
      this.ticket = encode(await this.description())
      if (!this.closed && !this.online) this.status('ticket')
    } catch {
      this.fail('That invite could not be read. Copy the entire message and try again.')
    }
  }
  timeout() {
    this.later(() => {
      if (!this.online) this.fail('Connection timed out. Try another network or use a room code.')
    }, 20000)
  }
  open(route) {
    if (this.closed || this.online) return
    this.online = true
    this.route = route
    this.bc?.close()
    if (route !== 'PeerJS') this.peer?.destroy()
    this.last = performance.now()
    this.status('connected')
    this.interval = setInterval(() => {
      if (performance.now() - this.last > 13500)
        return this.fail('Connection lost. Your friend may have left.')
      this.send('ping', { sent: performance.now() })
    }, 1500)
    this.send('ping', { sent: performance.now() })
  }
  handle(m) {
    if (this.closed || !m || typeof m !== 'object') return
    this.last = performance.now()
    if (m.type === 'busy') this.fail('That room is already full.')
    else if (m.type === 'ping' && Number.isFinite(m.sent)) this.send('pong', { sent: m.sent })
    else if (m.type === 'pong' && Number.isFinite(m.sent))
      this.rtt = clamp(Math.round(performance.now() - m.sent), 0, 999)
    else if (m.type === 'leave') this.fail('Your friend left the room.')
    else if (this.online) this.receive(m)
  }
  send(type, data = {}) {
    if (!this.online || this.closed) return
    try {
      const channel = this.ch || this.conn?.dataChannel
      if (type === 'frame' && !data.state.finished && channel?.bufferedAmount > 32768) return
      const message = { ...data, type }
      if (this.ch?.readyState === 'open') this.ch.send(JSON.stringify(message))
      else if (this.conn?.open) this.conn.send(message)
    } catch {
      queueMicrotask(() => this.fail('Connection lost.'))
    }
  }
  fail(msg) {
    if (this.closed) return
    this.stop(false)
    this.status('error', msg)
  }
  stop(notify = true) {
    if (this.closed) return
    if (notify) this.send('leave')
    this.closed = true
    this.online = false
    for (const t of this.timers) clearTimeout(t)
    clearInterval(this.interval)
    this.bc?.close()
    this.ch?.close()
    this.pc?.close()
    this.conn?.close()
    this.peer?.destroy()
  }
}
