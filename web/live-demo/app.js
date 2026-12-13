import { LivePlayback } from './playback.js'
import { shareVideo } from './video.js'
import { draw } from './visual.js'

const $ = id => document.getElementById(id)
const show = (id, value) => { $(id).hidden = !value }
const txt = (id, text) => { $(id).textContent = text }
const notice = msg => { txt('notice', msg); show('notice', !!msg) }
const micLabel = $('voice').querySelector('span')
const permissionHint = '登录链接已失效。请在服务器上运行 deploy/gpu.sh open 获取新的链接。'
let code = location.hash.slice(1)
history.replaceState(null, '', location.pathname)
let room, mic, video, inputImage, run, hearing, pending, translating = false, heardAt = 0, heardSilence = 0, defaultVoice = 'xiaoya'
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
  send({action:'media.output.configure', speed:Number(prefs.speed)})
}
function render() {
  const ready = active(), connecting = room && !ready
  document.body.classList.toggle('online', ready)
  txt('network', ready ? '已连接' : connecting ? '连接中' : '未连接')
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
  txt('watch', room?.watch ? '提醒已开启' : '画面提醒')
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
    const unsupported = ready && !room.codec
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
    send(translating ? {action:'media.configure'} : {
      action:'media.configure', video:{stream:{codecs:['vp8']}, interval_ms:1000}
    })
  } else if (action === 'media.configured') {
    s.codec = d.video?.stream
    s.attached()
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
      // From the end of the user's speech (as the service saw it) to the first audio arriving here.
      txt('latency', `响应 ${Math.round(performance.now() - heardAt + heardSilence)} ms`)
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
    if (!res.ok) return close(permissionHint)
    const {ticket, voices} = await res.json()
    if (room !== s) return
    code = ''
    if (Array.isArray(voices)) applyVoices(voices)
    const path = translating ? `/interpret?source=${$('srcLang').value}&target=${$('tgtLang').value}&bidirectional=1&` : '?'
    const ws = s.ws = new WebSocket('ws://'+location.host+'/v1/realtime'+path+'model=moss-live-1.1',
      ['live-v1','bearer.'+ticket])
    s.player = new LivePlayback(s.ctx, item => { if (room === s) send(item) })
    ws.binaryType = 'arraybuffer'
    ws.onopen = () => { if (room === s) send({action:'attach_session'}) }
    ws.onmessage = e => {
      if (room !== s) return
      try { receive(s, e.data) } catch { close('收到无效的媒体数据，已断开。') }
    }
    ws.onclose = ws.onerror = () => {
      if (room === s) close('连接已断开，请检查服务状态。')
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
  const s = await connect().catch(() => null)
  if (!s || s.opening) return
  s.opening = true
  let stream
  try {
    if (!s.loaded) await s.ctx.audioWorklet.addModule('capture.js')
    s.loaded = true
    if (room !== s || document.hidden) return
    stream = await navigator.mediaDevices.getUserMedia({
      audio:{channelCount:1,echoCancellation:true,noiseSuppression:true},video:false
    })
    if (room !== s || document.hidden) return stream.getTracks().forEach(t => t.stop())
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
        msg => { video = null; notice(msg); render() })
      notice('')
    } catch (err) { notice(err.message || '无法开启画面。') }
    finally { sharing = false; render() }
  }
}
window.addEventListener('pagehide', () => close())
document.addEventListener('visibilitychange', () => {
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
