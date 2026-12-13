import { LivePlayback } from './playback.js'
import { shareVideo } from './video.js'
import { draw } from './visual.js'

const $ = id => document.getElementById(id)
const show = (id, value) => { $(id).hidden = !value }
const txt = (id, text) => { $(id).textContent = text }
const notice = msg => { txt('notice', msg); show('notice', !!msg) }
const micLabel = $('voice').querySelector('span')
const permissionHint = '登录链接已失效。请在服务器上运行 deploy/gpu.sh open 获取新的链接。'
// Two ways to reach this page. Behind the SSH tunnel (127.0.0.1) the link carries a one-time code.
// Through the HTTPS entrance, on a phone, the visitor has a standing access code kept in this browser.
const entrance = !['127.0.0.1', 'localhost'].includes(location.hostname)
const recall = () => { try { return localStorage.getItem('live-code') || '' } catch { return '' } }
const remember = value => {
  try { value ? localStorage.setItem('live-code', value) : localStorage.removeItem('live-code') } catch { /* private mode */ }
}
let code = decodeURIComponent(location.hash.slice(1))
history.replaceState(null, '', location.pathname)
if (entrance) {
  if (code.startsWith('k=')) remember(code.slice(2))
  code = recall()
}
const apple = /iPhone|iPad|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1)
let room, mic, video, inputImage, run, hearing, pending, translating = false, heardAt = 0, heardSilence = 0, defaultVoice = 'xiaoya'
let facing = 'environment', wake, cameraCodecs = []
const prefs = { role: $('role').value, pace: 'normal', language: 'auto', speed:'1', speaker:'xiaoya' }
const LANGS = {zh:'中文', en:'English', ja:'日本語', ko:'한국어', de:'Deutsch', fr:'Français', es:'Español', ru:'Русский',
  it:'Italiano', pt:'Português', tr:'Türkçe', el:'Ελληνικά', id:'Bahasa Indonesia', ms:'Bahasa Melayu'}
for (const [code, name] of Object.entries(LANGS)) {
  $('language').add(new Option(name, code))
  $('srcLang').add(new Option(name, code))
  $('tgtLang').add(new Option(name, code))
}
$('srcLang').value = 'zh'
$('tgtLang').value = 'en'
const captions = new Map()
const active = () => !!room?.ready
const send = obj => {
  const ws = room?.ws
  if (ws?.readyState !== WebSocket.OPEN) return false
  ws.send(obj instanceof Uint8Array ? obj : JSON.stringify(obj))
  return true
}
function applyVoices(voices) {
  if (!voices.length) return
  const speaker = $('speaker')
  speaker.replaceChildren(...voices.map(v => new Option(v.description ? `${v.name} · ${v.description}` : v.name, v.id)))
  defaultVoice = voices[0].id
  if (!voices.some(v => v.id === prefs.speaker)) prefs.speaker = defaultVoice
  speaker.value = prefs.speaker
}
function configure() {
  if (prefs.speaker !== (room.speaker || defaultVoice)) {
    send({action:'change_voice', voice_name:prefs.speaker})
  }
  send({action: 'session.update', session: {
    persona: { name: '小芽', prompt: prefs.role },
    reply_language: prefs.language, scenario: {preset: prefs.pace}
  }})
  // A phone on a mobile network receives sound in bursts: let the service send a little further ahead.
  send({action:'media.output.configure', speed:Number(prefs.speed), ...(entrance ? {delivery_lead_ms:700} : {})})
}
function render() {
  const ready = active(), connecting = room && !ready
  document.body.classList.toggle('online', ready)
  txt('network', ready ? (room.rtt ? `已连接 · 网络 ${room.rtt} ms` : '已连接') : connecting ? '连接中' : '未连接')
  txt('title', connecting ? '正在连接小芽…' : hearing ? '我在听…' : run ?
    (room?.player?.playing ? '小芽正在说话' : '正在思考…') :
    mic ? '我在听，直接说吧' : translating ? '双向实时口译' : ready ? '随时可以继续' : '想聊点什么？')
  txt('subtitle', connecting ? '正在建立连接。' :
    translating ? '直接说话，译文会边说边出。' : mic ? '需要补充时，直接开口打断就好。' :
    ready ? '麦克风已关闭，可以用文字交流。' : '开口聊天，或从一条文字开始。')
  micLabel.textContent = mic ? '关闭麦克风' : '开始语音'
  $('voice').setAttribute('aria-pressed', !!mic)
  $('voice').disabled = !!connecting
  show('end', !!room)
  show('media', !translating)
  show('watch', !!video)
  show('flip', video?.source === 'camera')
  show('share', !!navigator.mediaDevices?.getDisplayMedia)
  $('watch').setAttribute('aria-pressed', !!room?.watch)
  $('watch').lastElementChild.textContent = room?.watch ? '提醒已开启' : '画面提醒'
  show('translateHint', translating)
  show('interrupt', !!run && !translating)
  show('retention', !run || translating)
  if (!ready) show('latency', false)
  show('empty', !$('log').childElementCount)
  show('log', !!$('log').childElementCount)
  show('compose', !translating)
  show('starters', !translating)
  show('explain', !translating)
  $('talk').setAttribute('aria-pressed', !translating)
  $('translate').setAttribute('aria-pressed', translating)
  $('settings').disabled = translating
  for (const [btn, source] of [['webcam','camera'],['share','screen']]) {
    $(btn).setAttribute('aria-pressed', video?.source === source)
    const unsupported = (ready && !room.codec) || !window.VideoEncoder
    $(btn).disabled = !!connecting || unsupported
    $(btn).title = unsupported ? '服务未启用视频解码，可继续使用语音和图片。' : ''
  }
  $('send').disabled = !!(connecting || pending || run || hearing || !($('message').value.trim() || inputImage))
  $('message').readOnly = !!pending
  $('upload').disabled = !!video || !!pending
  show('attachment', !!inputImage)
}
function line(id, mine, text, img, interrupted = false) {
  let el = captions.get(id)
  if (!el) {
    if (!text && !img) return
    el = document.createElement('article')
    if (mine) el.className = 'mine'
    el.append(document.createElement('small'), document.createElement('div'))
    captions.set(id, el)
    $('log').append(el)
  }
  el.firstChild.textContent = (mine ? '我' : translating ? '译文' : '小芽') + (interrupted ? ' · 已打断' : '')
  el.lastChild.textContent = text
  if (img) {
    const picture = document.createElement('img')
    picture.src = img
    picture.alt = '已发送的图片'
    el.lastChild.prepend(picture)
  }
  el.hidden = !text && !img
  render()
  $('log').scrollTop = $('log').scrollHeight
}
function receive(s, data) {
  if (data instanceof ArrayBuffer) return s.player.play(data)
  const { action, data: d = {} } = JSON.parse(data)
  if (action === 'error' || d.error) {
    if (!s.ready && s.negotiating && d.error?.code === 'unsupported_control') {
      s.negotiating = false
      send({action:'media.configure'})
      return
    }
    pending = null
    const msg = d.error?.code === 'unavailable' ? '语音或模型服务不可用，请检查服务状态。' :
      '请求未完成，请检查输入或重新连接。' + (d.error?.code || '')
    if (!s.ready && !['media.configured','session.updated'].includes(action)) return close(msg)
    if (action === 'media.configured') s.attached()
    notice(msg)
  } else if (action === 'voice_changed') {
    s.speaker = d.name || d.voice_name || prefs.speaker
  } else if (action === 'session_attached') {
    s.negotiating = !translating
    if (!translating) configure()
    send({action:'media.mode', binary_protocol:'tagged-v1'})
    send(translating || !cameraCodecs.length ? {action:'media.configure'} : {
      action:'media.configure', video:{stream:{codecs:cameraCodecs}, interval_ms:1000}
    })
  } else if (action === 'media.configured') {
    s.codec = d.video?.stream
    s.attached()
  } else if (action === 'pong') {
    if (typeof d.client_timestamp === 'number') s.rtt = Math.max(1, Math.round(performance.now() - d.client_timestamp))
  } else if (action === 'visual.watch.updated') s.watch = d.enabled
  else if (action === 'visual.watch.matched' || action === 'visual.watch.failed') {
    s.watch = false
    notice(d.condition ? '画面提醒已触发 · ' + d.condition : '暂时无法识别画面，提醒已关闭。')
  } else if (action === 'session.closed') return close('通话已结束。')
  else if (action === 'conversation.item.created' && pending && d.item?.id === pending.id) {
    line(pending.id, true, pending.text, pending.image)
    send({action:'response.create',response:{instructions:'请直接回应用户刚刚发来的内容。'}})
    pending = null
    $('message').value = ''
    $('message').style.height = ''
    clearImage()
  } else if (action === 'input.speech.started') hearing = true
  else if (action === 'input.speech.stopped') { hearing = false; heardAt = performance.now(); heardSilence = 0 }
  // The service confirms a turn only after some silence. That wait is part of what the user experiences.
  else if (action === 'input.completed') heardSilence = d.decision?.silence_ms || 0
  else if (action.startsWith('input.transcript.')) line('i'+d.turn, true, d.text)
  else if (action === 'response.created' || action === 'response.audio.started') run = d.run_id
  else if (action.startsWith('output.transcript.')) line('o'+d.run_id, false, d.text)
  else if (action === 'response.audio.context') {
    if (heardAt && !translating) {
      // From the end of the user's speech (as the service saw it) to the first audio arriving here, plus the
      // network round trip that the service cannot see: the last words travelling there, the first sound back.
      const service = Math.round(performance.now() - heardAt + heardSilence)
      txt('latency', `响应 ${service + (s.rtt || 0)} ms`)
      show('latency', true)
      heardAt = 0
    }
    return s.player.context(d)
  }
  else if (action === 'response.audio.done') s.player.done(d)
  else if (action === 'response.audio.stop') s.player.stop(d)
  else if (action === 'response.ended' || action === 'response.interrupted') {
    if (d.status === 'failed') notice('小芽暂时无法回复，请检查模型服务。')
    // A reply withdrawn because the user had not finished speaking leaves no trace in the captions.
    if (action === 'response.interrupted' && d.reason === 'continued') line('o'+d.run_id, false, '')
    else if (action === 'response.interrupted') line('o'+d.run_id, false, d.text || '已停止', null, true)
    if (run === d.run_id) run = null
  }
  render()
}

async function connect() {
  if (room) return room.promise
  notice('')
  show('trust', false)
  clearLog()
  const s = room = { ctx: new AudioContext({latencyHint:'interactive'}) }
  render()
  s.promise = new Promise((resolve,reject) => {
    s.reject = reject
    s.attached = () => {
      if (s.ready || s !== room) return
      clearTimeout(s.timer)
      s.ready = true
      s.start = performance.now()
      const ping = () => send({action:'ping', timestamp:performance.now()})
      s.pinger = setInterval(ping, 3000)
      ping()
      keepAwake(true)
      resolve(s)
      render()
    }
  })
  s.timer = setTimeout(() => close('接通超时，请检查服务状态。'), 40000)
  s.ctx.resume().then(async () => {
    const res = await fetch('/local/ticket', {
      method:'POST', headers:{'X-Local-Live':'1','Content-Type':'application/json'},
      body:JSON.stringify({code})
    })
    if (room !== s) return
    if (!res.ok) {
      if (!entrance) return close(permissionHint)
      close('')
      return askCode(res.status === 403 ? '访问码不对，或者已经更换。请重新输入。' : '服务器暂时没有响应，请稍后再试。')
    }
    const {ticket, voices} = await res.json()
    if (room !== s) return
    if (!entrance) code = ''
    if (Array.isArray(voices)) applyVoices(voices)
    const path = translating ? `/interpret?source=${$('srcLang').value}&target=${$('tgtLang').value}&bidirectional=1&` : '?'
    const scheme = location.protocol === 'https:' ? 'wss://' : 'ws://'
    const ws = s.ws = new WebSocket(scheme+location.host+'/v1/realtime'+path+'model=moss-live-1.1',
      ['live-v1','bearer.'+ticket])
    s.player = new LivePlayback(s.ctx, item => { if (room === s) send(item) })
    ws.binaryType = 'arraybuffer'
    ws.onopen = () => { s.opened = true; if (room === s) send({action:'attach_session'}) }
    ws.onmessage = e => {
      if (room !== s) return
      try { receive(s, e.data) } catch { close('收到无效的媒体数据，已断开。') }
    }
    ws.onclose = ws.onerror = () => {
      if (room !== s) return
      // The page loaded but the socket never opened: on iOS that is an untrusted certificate, not a dead server.
      const untrusted = entrance && apple && !s.opened
      close(untrusted ? '' : '连接已断开，请检查服务状态。')
      show('trust', untrusted)
    }
  }).catch(() => { if (s === room) close('无法连接服务，请重新打开。') })
  return s.promise
}

function stopMic() {
  if (!mic) return
  send({action:'mic_state',enabled:false})
  mic.tracks.forEach(t => t.stop())
  mic.node.port.close()
  mic.node.disconnect()
  mic.source.disconnect()
  mic = null
  hearing = false
  render()
}
async function startMic() {
  if (mic) return stopMic()
  if (!navigator.mediaDevices?.getUserMedia) {
    return notice('浏览器只在 https:// 开头的页面上开放麦克风。请用带 https 的地址重新打开这个页面。')
  }
  if (entrance && !code) return askCode()
  const s = await connect().catch(() => null)
  if (!s || s.opening) return
  s.opening = true
  let stream
  try {
    if (!s.loaded) await s.ctx.audioWorklet.addModule('capture.js')
    s.loaded = true
    if (room !== s || document.hidden) return
    stream = await navigator.mediaDevices.getUserMedia({
      audio:{channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:true},video:false
    })
    if (room !== s || document.hidden) return stream.getTracks().forEach(t => t.stop())
    // Phones suspend audio output for a moment when the microphone opens.
    if (s.ctx.state !== 'running') await s.ctx.resume().catch(() => {})
    const node = new AudioWorkletNode(s.ctx,'live-capture',{channelCount:1,channelCountMode:'explicit'})
    const source = s.ctx.createMediaStreamSource(stream)
    mic = {tracks:stream.getTracks(),node,source}
    mic.tracks[0].onended = stopMic
    node.port.onmessage = e => {
      if (s !== room || mic?.node !== node) return
      if (s.ws.bufferedAmount > 3e6) return close('网络发送积压过多，已关闭音视频。')
      const frame = new Uint8Array(e.data.byteLength+1)
      frame.set(new Uint8Array(e.data), 1)
      send(frame)
    }
    send({action:'mic_state',enabled:true})
    source.connect(node).connect(s.ctx.destination)
    notice('')
    render()
  } catch {
    stream?.getTracks().forEach(t => t.stop())
    stopMic()
    if (room === s) notice('无法打开麦克风，请检查设备和浏览器权限。')
  } finally { s.opening = false }
}
function close(msg='') {
  const s = room
  if (s) {
    stopMic()
    video?.stop()
    const closing = send({action:'session.close',forget:true})
    room = null
    if (closing) {
      // Let the relay flush playback and acknowledge session.close before tearing down WS.
      s.ws.onmessage = () => {}
      setTimeout(() => s.ws.close(),5000)
    } else s.ws?.close()
    s.player?.close()
    clearTimeout(s.timer)
    clearInterval(s.pinger)
    keepAwake(false)
    void s.ctx.close()
    s.reject()
  }
  run = pending = hearing = null
  notice(msg)
  render()
}
function clearLog() {
  captions.clear()
  $('log').replaceChildren()
  txt('time','00:00')
}
function clearImage() {
  $('attachment').querySelector('img').removeAttribute('src')
  inputImage = null
  render()
}
function reset(mode=translating) {
  close()
  translating = mode
  clearLog()
  $('message').value = ''
  clearImage()
}
// Keep the screen on during a call: a phone that locks itself ends the conversation.
async function keepAwake(on) {
  try {
    if (on && !wake && navigator.wakeLock) {
      wake = await navigator.wakeLock.request('screen')
      wake.onrelease = () => { wake = null }
    } else if (!on && wake) {
      const lock = wake
      wake = null
      await lock.release()
    }
  } catch { /* not available, or the page is hidden */ }
}
function askCode(msg='') {
  txt('gateHint', msg || '访问码只保存在这部设备的浏览器里。')
  $('gateHint').classList.toggle('bad', !!msg)
  $('passcode').value = ''
  if (!$('gate').open) $('gate').showModal()
}
// Checking a code costs one unused ticket and brings the voice list along.
async function verify(value) {
  const res = await fetch('/local/ticket', {
    method:'POST', headers:{'X-Local-Live':'1','Content-Type':'application/json'}, body:JSON.stringify({code:value})
  }).catch(() => null)
  if (!res?.ok) return res ? res.status : 0
  const {voices} = await res.json()
  if (Array.isArray(voices)) applyVoices(voices)
  return 200
}
$('gate').addEventListener('cancel', e => e.preventDefault())
$('gate').querySelector('form').onsubmit = async e => {
  e.preventDefault()
  const value = $('passcode').value.trim()
  if (!value) return
  const status = await verify(value)
  if (status !== 200) return askCode(status === 403 ? '访问码不对，请再试一次。' : '服务器暂时没有响应，请稍后再试。')
  code = value
  remember(value)
  $('gate').close()
  notice('')
}
if (entrance) {
  if (!code) askCode()
  else verify(code).then(status => {
    if (status === 403) { code = ''; remember(''); askCode('访问码已经更换，请重新输入。') }
  })
}
if (window.VideoEncoder) {
  // Chrome encodes VP8. Safari may only offer H.264; the service decodes both.
  const probe = async extra => {
    try { return (await VideoEncoder.isConfigSupported({width:640, height:480, framerate:4, bitrate:500000, ...extra})).supported }
    catch { return false }
  }
  Promise.all([probe({codec:'vp8'}), probe({codec:'avc1.42E01F', avc:{format:'annexb'}})]).then(([vp8, h264]) => {
    cameraCodecs = [vp8 && 'vp8', h264 && 'h264'].filter(Boolean)
  })
}
document.addEventListener('pointerdown', () => {
  if (room && room.ctx.state !== 'running' && room.ctx.state !== 'closed') room.ctx.resume().catch(() => {})
}, true)
$('voice').onclick = startMic
$('end').onclick = () => close()
$('interrupt').onclick = () => { if (run) send({action:'response.cancel', run_id:run}) }
$('reset').onclick = () => reset()
$('talk').onclick = () => { if (translating) reset(false) }
$('translate').onclick = () => { if (!translating) reset(true) }
for (const id of ['srcLang', 'tgtLang']) $(id).onchange = () => {
  if ($('srcLang').value === $('tgtLang').value) $(id === 'srcLang' ? 'tgtLang' : 'srcLang').value = $(id).value === 'zh' ? 'en' : 'zh'
  if (translating && room) reset(true)
}
$('settings').onclick = () => {
  for (const k of Object.keys(prefs)) $(k).value = prefs[k]
  $('options').returnValue = 'cancel'
  $('options').showModal()
}
$('options').onclose = () => {
  if ($('options').returnValue !== 'save') return
  for (const k of Object.keys(prefs)) prefs[k] = $(k).value
  if (active()) configure()
}
$('watch').onclick = () => {
  $('reminder').returnValue = 'cancel'
  $('reminder').showModal()
}
$('reminder').onclose = () => {
  const action = $('reminder').returnValue
  if (!video || action === 'cancel') return
  const condition = action === 'save' ? $('condition').value.trim() : ''
  $('condition').value = condition
  send({action:'visual.watch', condition})
}
$('starters').onclick = e => {
  if (e.target.tagName !== 'BUTTON') return
  $('message').value = e.target.textContent
  $('message').focus()
  render()
}
$('compose').onsubmit = async e => {
  e.preventDefault()
  if ($('send').disabled) return
  if (entrance && !code) return askCode()
  const s = await connect().catch(() => null)
  if (room !== s || !s || pending) return
  const text = $('message').value.trim() || '这张图片里有什么？'
  const id = crypto.randomUUID()
  pending = {id,text,image:inputImage}
  const content = inputImage ? [{type:'input_text',text}, {type:'input_image',image_url:inputImage}] : text
  send({action:'conversation.item.create',item:{type:'message',id,role:'user',content}})
  render()
}
$('message').onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault()
    $('compose').requestSubmit()
  }
}
$('message').oninput = e => {
  e.target.style.height = 'auto'
  e.target.style.height = e.target.scrollHeight+'px'
  render()
}
$('remove').onclick = clearImage
$('upload').onclick = () => $('file').click()
$('file').onchange = async e => {
  const file = e.target.files[0]
  if (!file) return
  e.target.value = ''
  try {
    if (file.size > 12*1024*1024 || !/^image\/(jpeg|png|webp)$/.test(file.type)) throw Error()
    const image = await createImageBitmap(file)
    const scale = Math.min(1, 1280 / Math.max(image.width, image.height))
    const canvas = document.createElement('canvas')
    canvas.width = Math.round(image.width*scale)
    canvas.height = Math.round(image.height*scale)
    canvas.getContext('2d').drawImage(image,0,0,canvas.width,canvas.height)
    image.close()
    inputImage = canvas.toDataURL('image/jpeg',0.88)
    $('attachment').querySelector('img').src = inputImage
    notice('')
    render()
  } catch { notice('请选择 12 MB 以内的 JPG、PNG 或 WebP 图片。') }
}

let sharing = false
for (const [btn, source] of [['webcam','camera'],['share','screen']]) {
  $(btn).onclick = async () => {
    if (sharing) return
    if (video?.source === source) return video.stop()
    if (inputImage) return notice('请先发送或移除待发送的图片。')
    video?.stop()
    sharing = true
    const promise = connect()
    const current = room
    try {
      video = await shareVideo(source, $('preview'), promise, send, () => current === room && !document.hidden,
        msg => { video = null; notice(msg); render() }, facing)
      notice('')
    } catch (err) { notice(err.message || '无法开启画面。') }
    finally { sharing = false; render() }
  }
}
$('flip').onclick = () => {
  if (sharing || video?.source !== 'camera') return
  facing = facing === 'environment' ? 'user' : 'environment'
  video.stop()
  $('webcam').click()
}
window.addEventListener('pagehide', () => close())
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && room?.ready) keepAwake(true)
  if (document.hidden && (mic || video)) {
    stopMic()
    video?.stop()
    notice('切换页面后已关闭音视频采集。')
  }
})
setInterval(() => {
  if (!room?.ready) return
  const sec = Math.floor((performance.now()-room.start)/1000)
  txt('time', [Math.floor(sec/60), sec%60].map(n=>String(n).padStart(2,'0')).join(':'))
  if (run && room.player.playing) txt('title','小芽正在说话')
},250)
draw($('wave'), () => video ? -1 : run ? 2 : hearing ? 1.5 : mic ? 1 : 0)
render()
