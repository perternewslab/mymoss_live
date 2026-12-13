// VP8 elementary frames, one tagged-v1 packet per frame. No camera access at page load.
export async function shareVideo(source, preview, connected, send, current, stopped) {
  const screen = source === 'screen'
  let stream, encoder, timer, announced = false, closed = false
  const stop = (msg='') => {
    if (closed) return
    closed = true
    if (announced) {
      send({action:'visual.watch',condition:''})
      send({action:'video.state',source,enabled:false})
    }
    clearInterval(timer)
    if (encoder?.state === 'configured') encoder.close()
    stream?.getTracks().forEach(t => t.stop())
    preview.srcObject = null
    preview.hidden = true
    stopped(msg)
  }
  try {
    if (!window.VideoEncoder || !navigator.mediaDevices ||
        (screen && !navigator.mediaDevices.getDisplayMedia)) {
      throw Error('浏览器不支持共享画面。请试试电脑版 Edge 或 Chrome。')
    }
    const request = screen ? navigator.mediaDevices.getDisplayMedia({video:true, audio:false}) :
      navigator.mediaDevices.getUserMedia({video:{width:960,height:720},audio:false})
    const [room,media] = await Promise.allSettled([connected,request])
    stream = media.value
    if (!stream || !current() || !room.value?.codec || room.value.codec.codec !== 'vp8') {
      throw Error('画面未开启，请检查浏览器权限和本地视觉模型。')
    }
    preview.srcObject = stream
    await preview.play()
    if (!current() || !preview.videoWidth) throw Error('画面已关闭。')
    const info = room.value.codec
    const scale = Math.min(1, Math.min(960,info.max_long_side) / Math.max(preview.videoWidth,preview.videoHeight))
    const canvas = document.createElement('canvas')
    canvas.width = Math.floor(scale*preview.videoWidth/2)*2
    canvas.height = Math.floor(scale*preview.videoHeight/2)*2
    const ctx = canvas.getContext('2d')
    encoder = new VideoEncoder({
      output(chunk) {
        if (closed || !current()) return
        const buf = new Uint8Array(10+chunk.byteLength)
        buf[0] = screen ? 6 : 5
        new DataView(buf.buffer).setBigUint64(1,BigInt(Math.round(chunk.timestamp*0.016)),true)
        buf[9] = chunk.type === 'key' ? 1 : 0
        chunk.copyTo(buf.subarray(10))
        send(buf)
      },
      error: () => stop('视频编码失败，画面已关闭。')
    })
    const fps = Math.min(4, info.fps || 4)
    encoder.configure({codec:'vp8',width:canvas.width,height:canvas.height,framerate:fps,
      bitrate:Math.min(info.bitrate_kbps || 800,800)*1000,latencyMode:'realtime'})
    stream.getVideoTracks()[0].onended = () => stop()
    send({action:'video.state', source, enabled:true})
    announced = true
    preview.hidden = false
    let n = 0
    const tick = () => {
      if (closed || !current()) return stop()
      if (encoder.encodeQueueSize > 1 || room.value.ws.bufferedAmount > 500000) return
      ctx.drawImage(preview,0,0,canvas.width,canvas.height)
      const frame = new VideoFrame(canvas,{timestamp:Math.round((performance.now()-room.value.start)*1000)})
      try { encoder.encode(frame, {keyFrame:n++ % fps === 0}) }
      finally { frame.close() }
    }
    timer = setInterval(tick,1000/fps)
    tick()
    return {source, stop}
  } catch (err) {
    stop()
    throw err
  }
}
