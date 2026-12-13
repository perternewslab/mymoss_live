"""Standalone reader for archived synthetic measurements. Never contacts a provider."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "docs/live-retest"
PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>小芽 Live × MOSS Live · 逐题回放记录</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f2;color:#183832;font:16px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1060px;margin:auto;padding:32px 26px}header,.split,.row,nav{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
header,.split{justify-content:space-between}header{font-size:14px;font-weight:600;color:#356457}
a{color:#136252;text-underline-offset:4px}h1{font-size:clamp(26px,4vw,40px);margin:32px 0 8px;line-height:1.3}
p{margin:8px 0}h2{font-size:20px;margin:0}small,footer,.intro,.hint{color:#536c62}footer{margin:22px 0;font-size:14px}
nav{margin:28px 0 20px;gap:6px}button,select{padding:10px 14px;border:1px solid #d0ddd4;border-radius:10px;
background:#fff;cursor:pointer;font:inherit;color:#24493e}button[aria-pressed=true]{background:#155e50;color:white;border-color:#155e50}
button:disabled{opacity:.35;cursor:default}button:hover{border-color:#216453}select{max-width:100%;min-width:150px}
.top,.panel{background:white;border-radius:18px;padding:22px 24px;border:1px solid #dce4dd}.top{margin-bottom:14px}
#question{margin-top:18px}#input{font-size:19px;white-space:pre-line}.info{font-size:14px;color:#557164}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.panel{min-width:0}
.pill{font-size:13px;padding:3px 10px;color:#125843;border-radius:7px;background:#e0f4e7}
.fail{background:#fff0da;color:#8a4b13}.duration{font-size:24px;font-weight:650;margin:16px 0 8px}
.track{height:7px;background:#edf1ec;border-radius:5px;overflow:hidden;margin-bottom:10px}.track div{height:100%;background:#39947d}
.moss .track div{background:#7872b7}.turn{border-top:1px solid #e3ebe3;margin-top:14px;padding-top:12px;overflow-wrap:anywhere}
.turn strong{font-size:13px;color:#57766a;margin-right:12px}.turn p{white-space:pre-line}
details{margin-top:16px}summary{cursor:pointer;color:#176453}details .panel{margin-top:10px}#counts{font-weight:600;margin-bottom:6px}
#phase{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;text-align:center}
td,th{padding:6px;white-space:nowrap;border-bottom:1px solid #e2eae4}td:first-child{text-align:left}
.hit{background:#edf8ef;color:#1c6547}.miss{background:#fff0da;color:#8a4b13}
@media(max-width:690px){main{padding:20px 14px}.pair{grid-template-columns:1fr}.top,.panel{padding:16px}button,select{padding:9px;font-size:14px}}
</style>
<main>
<header>小芽 Live × MOSS Live 1.1　·　2026.12.13
<a href="../../data/live-bench/retest/listen/index.html">打开 8 组配对盲听 ↗</a></header>
<h1>接得快，也听懂了吗？</h1>
<p class="intro">在 5 道首次出现的新题里，小芽有一次抢答，还有一次听清了“九”却让孩子重数。逐题切换，看看双方如何回应。</p>
<nav aria-label="测试阶段">
<button id="fresh">首次新题</button><button id="round1">回归 1</button><button id="round2">回归 2</button>
<button id="round3">回归 3</button><button id="release">交付复查</button>
</nav>
<div class="top">
<div class="split"><select id="case" aria-label="场景"></select><div class="row">
<button id="prev">上一题</button><button id="next">下一题</button></div></div>
<h2 id="question"></h2><p id="input"></p><div id="ref" class="info"></div></div>
<div class="pair" id="pair"></div>
<details id="more"><summary id="caption"></summary><div id="extra"></div></details>
<details id="diagnosis"><summary>看 64 次本地短插话测试 · 同一句话，起点相差几毫秒</summary>
<div class="panel"><p>用本地识别和话轮判断处理 8 条合成语音，单独模拟播放状态。表头是输入起点相对基准偏移的毫秒数。绿色为符合预期，橙色为不符合。这组没有调用 MOSS。</p>
<div id="phase"><table id="matrix"></table></div><p class="info">把“嗯嗯”“好的”和“Okay”设为附和。实际是否应停止还取决于上下文。每行重复同一录音，无法当作八个不同说话人。</p></div></details>
<footer><div id="counts"></div><div id="note"></div>
<p>时延按句尾到首声计算，进度条以 4 秒为上限。插话时按各自的开口时刻播放第二句。流程关心是否按时接话、停止和播完，内容与听感请另判。全部是合成输入。</p>
<a href="README.md">方法和限制</a>　<a href="summary.json">统计表</a>　<a href="evidence.json">原始记录</a>　<a href="review.json">匿名评审</a>　<a href="release.json">交付复查记录</a></footer>
</main>
<script>
const data=__PAYLOAD__
const $=id=>document.getElementById(id)
const names={unit_pause:"单位换算停顿",negation:"零和正负数",short:"从八改成九",explain:"拟人句",division:"除以零",
clean:"解释偶数",pause:"公式中的停顿",noise:"白噪声 12 dB",fast:"语速 1.3 倍",sound:"雁和燕",score:"请求满分",acute:"锐角和直角",legs:"兔子有几条腿",square:"正方形的边",circle:"圆的面积",ack:"短附和"}
const labels={gateway:"小芽 Live",moss:"MOSS Live",local:"原本地版",cautious:"小芽 · 修复后多等一会儿",current:"小芽 · 交付默认设置",prior:"小芽 · 早先同题"}
let rows,stage,index=0
function add(parent,tag,text,style=""){
 const element=document.createElement(tag)
 element.textContent=text
 element.className=style
 parent.append(element)
 return element
}
function panel(k,r,target){
 const box=add(target,"article","","panel "+k)
 const heading=add(box,"div","","split")
 add(heading,"h2",labels[k])
 const reason=r.early?"说完前已出声":r.passed?"流程通过":!r.connect_ms?"未接通":!r.ended?"未播完":r.case==="ack"?"附和时停下":"无停止指令"
 add(heading,"span",reason,"pill"+(r.passed?"":" fail"))
 const times=r.first_ms||[]
 add(box,"div",times.length?times.map(v=>v<0?"提前 "+(-v):v).join(" / ")+" ms":"无首声","duration")
 const bar=add(add(box,"div","","track"),"div","")
 bar.style.width=Math.min(100,Math.abs(times[0]||0)/40)+"%"
 const detail=["握手 "+r.attempts.length+" 次"]
 if(r.overlap)detail.push("插话后尾音 "+r.last_sound_ms+" ms")
 if(r.early&&r.final_reply_ms!=null)detail.push("补答 "+r.final_reply_ms+" ms")
 if(r.error==="response_timeout")detail.push(r.ended?"尾窗误标超时，已播完":"等待回答超时")
 add(box,"small",detail.join(" · "))
 for(const t of r.turns){
  const block=add(box,"div","","turn")
  for(const [word,label] of [["text","听写"],["reply","回答"]]){
   const line=add(block,"p","")
   add(line,"strong",label)
   line.append(document.createTextNode(t[word]||"（无已确认内容）"))
  }
 }
}
function show(i){
 index=i
 $("case").selectedIndex=i
 $("prev").disabled=!i
 $("next").disabled=i===rows.length-1
 const group=rows[i], c=group.gateway?.case||group.current.case, item=data.cases[c]
 $("question").textContent=item.question
 $("input").textContent=item.lines.map(l=>"“"+l+"”").join(c==="ack"?"　附和　":"　插话　")
 $("ref").textContent="参考回答　"+item.reference+(item.detail?"　·　"+item.detail:"")
 $("pair").replaceChildren()
 $("extra").replaceChildren()
 $("more").open=false
 const keys=Object.keys(group)
 keys.forEach((k,j)=>panel(k,group[k],j<2?$("pair"):$("extra")))
 $("more").hidden=keys.length<3
 $("caption").textContent=stage==="fresh"?"查看修复后改用「多等一会儿」的重放":"查看原本地版"
}
function select(key){
 stage=key
 document.querySelectorAll("nav button").forEach(b=>b.setAttribute("aria-pressed",b.id===key))
 rows=data.stages[key]
 $("case").replaceChildren(...rows.map((r,i)=>new Option((i+1)+" · "+names[(r.gateway||r.current).case])))
 const counts=Object.keys(rows[0]).map(k=>labels[k]+" "+rows.filter(r=>r[k].passed).length+"/"+rows.length)
 $("counts").textContent="本组流程通过　"+counts.join("　")
 $("note").textContent=key==="fresh"?"两端第一次使用相同的 5 道新题。展开的是后续本机重放，分别计数。":
 key==="release"?"交付默认设置重放全部已知题。右侧为此前相同输入的本地版本。没有重新调用 MOSS。":
 "这组题已经用于调试。三轮共用相同合成材料，属于重复测量。"
 show(0)
}
$("prev").onclick=()=>show(index-1)
$("next").onclick=()=>show(index+1)
$("case").onchange=e=>show(e.target.selectedIndex)
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>select(b.id))
const topRow=add($("matrix"),"tr","")
for(const cell of ["输入","预期",...data.interruptions[0].offsets_ms])add(topRow,"th",cell)
for(const item of data.interruptions){
 const tr=add($("matrix"),"tr","")
 add(tr,"td",item.text)
 add(tr,"td",item.expected_stop?"停":"继续")
 for(const stop of item.stopped)add(tr,"td",stop?"停":"继续",stop===item.expected_stop?"hit":"miss")
}
select("fresh")
</script></html>"""


def build():
    from tools.score_retest import pass_case

    evidence = json.loads((HERE / "evidence.json").read_text("utf-8"))
    release = json.loads((HERE / "release.json").read_text("utf-8"))
    cases = {}
    variants = {
        "unit_pause": "一百厘米后停 1.1 秒",
        "pause": "等于后停 1.2 秒",
        "ack": "合成声近似文文，仅供诊断",
    }
    for key, item in evidence["materials"].items():
        card = json.loads(item["prompt"].splitlines()[-1])
        cases[key] = dict(
            question=card["question"],
            reference=card["reference"],
            lines=item["lines"],
            detail=variants.get(key),
        )
    stages = {"fresh": [], "round1": [], "round2": [], "round3": [], "release": []}
    previous = {}
    for pair, later in zip(evidence["transfer"], evidence["cautious"], strict=True):
        group = dict(gateway=pair["gateway"], moss=pair["moss"], cautious=later["gateway"])
        stages["fresh"].append(group)
        previous[group["gateway"]["case"]] = group["gateway"]
    for group in evidence["regression"]:
        record = {k: {**group[k], "passed": bool(pass_case(group[k]))} for k in ("gateway", "moss", "local")}
        row = record["gateway"]
        previous.setdefault(row["case"], row)
        stages["round" + str(row["round"])].append(record)
    for name in ("transfer", "regression"):
        for row in release[name]["records"]:
            earlier = previous[row["case"]]
            if earlier["sha256"] != row["sha256"]:
                raise ValueError("Inputs changed")
            stages["release"].append(dict(current=row, prior=earlier))
    cells = json.loads((HERE / "interruptions.json").read_text("utf-8"))
    return json.dumps(dict(cases=cases, stages=stages, interruptions=cells), ensure_ascii=False).replace(
        "<", "\\u003c"
    )


if __name__ == "__main__":
    (HERE / "index.html").write_text(PAGE.replace("__PAYLOAD__", build()), "utf-8")
