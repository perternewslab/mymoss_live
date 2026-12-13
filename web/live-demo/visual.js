// Fine, phase-shifted contours form a breathing seed. No image or network assets.
export function draw(canvas, level) {
  const ctx = canvas.getContext('2d')
  const motion = matchMedia('(prefers-reduced-motion: reduce)')
  let scale = 0, last = -1000
  function render(now) {
    requestAnimationFrame(render)
    if (now - last < (motion.matches ? 400 : 40)) return
    last = now
    const w = canvas.clientWidth, h = canvas.clientHeight
    const dpr = Math.min(window.devicePixelRatio,2)
    if (canvas.width !== w*dpr || canvas.height !== h*dpr) {
      canvas.width = w*dpr
      canvas.height = h*dpr
    }
    ctx.setTransform(dpr,0,0,dpr,w*dpr/2,h*dpr/2)
    ctx.clearRect(-w/2,-h/2,w,h)
    if (level() < 0) return
    scale += (level()-scale)*0.2
    const r = Math.min(w*.34,h*.37)
    const t = motion.matches ? 0 : now*0.00055
    const gradient = ctx.createLinearGradient(-r,-r*.45,r,r*.6)
    gradient.addColorStop(0,'#98c74b')
    gradient.addColorStop(0.4,'#11a376')
    gradient.addColorStop(0.78,'#006863')
    gradient.addColorStop(1,'#517cb7')
    ctx.strokeStyle = gradient
    ctx.lineWidth = Math.max(.55,r*.007)
    for (let i=0;i<92;i++) {
      const a = i/92*Math.PI*2
      ctx.beginPath()
      ctx.globalAlpha = .58+.11*Math.sin(a)
      for (let j=0;j<=130;j++) {
        const b = j/130*Math.PI*2
        const size = r*(.66+.26*Math.sin(a+b*2+t)+.09*Math.sin(t*2-a+b*3)+
          (.1*scale)*Math.sin(3*b+t*6)*Math.cos(2*a+t))
        const x = size*Math.cos(b)-r*.16*Math.cos(a+t*.4)
        const y = size*Math.sin(b)+r*.14*Math.sin(a+t*.4)
        ctx.lineTo(x,y)
      }
      ctx.stroke()
    }
  }
  requestAnimationFrame(render)
}
