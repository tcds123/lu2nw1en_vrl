"""Build the offline report and side-by-side review from the archived answers."""
from audit import *
from html import escape
def inline(t):
    parts=t.split('\x60')
    for i,z in enumerate(parts):
        z=escape(z)
        if i%2:
            parts[i]='<code>'+z+'</code>'
        else:
            z=re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',z)
            parts[i]=re.sub(r'\[([^]]+)\]\(([a-zA-Z0-9_.-]+)\)',r'<a href="\2">\1</a>',z)
    return ''.join(parts)
def md(t):
    body=[];nav=[];block=None;h=0
    for line in t.splitlines()+['']:
        if line.startswith('\x60'*3):
            if block=='pre':body.append('</pre>');block=None
            else:body.append('<pre>');block='pre'
            continue
        if block=='pre':body.append(escape(line));continue
        if block=='ul' and not line.startswith('- '):body.append('</ul>');block=None
        if block=='table' and not line.startswith('|'):body.append('</tbody></table></div>');block=None
        if not line:continue
        if line.startswith('|'):
            if line.startswith('|---'):continue
            head=block!='table'
            if head:body.append('<div class="scroll"><table><thead>');block='table'
            tag='th' if head else 'td'
            body.append('<tr>'+''.join('<'+tag+'>'+inline(val.strip())+'</'+tag+'>' for val in line.strip('|').split('|'))+'</tr>')
            if head:body.append('</thead><tbody>')
        elif line.startswith('- '):
            if block!='ul':body.append('<ul>');block='ul'
            body.append('<li>'+inline(line[2:])+'</li>')
        elif line.startswith('## '):
            h+=1;name=line[3:]
            body.append(f'<h2 id="s{h}">{inline(name)}</h2>')
            nav.append(f'<a href="#s{h}">{inline(name.split("，")[0])}</a>')
        elif line.startswith('### '):body.append('<h3>'+inline(line[4:])+'</h3>')
        elif line.startswith('# '):body.append('<h1>'+inline(line[2:])+'</h1>')
        elif line.startswith('> '):body.append('<blockquote>'+inline(line[2:])+'</blockquote>')
        elif line.startswith('**截图'):body.append('<p class="lead">'+inline(line)+'</p>'+card)
        else:body.append('<p>'+inline(line)+'</p>')
    return '\n'.join(body),''.join(nav)
card="""<section class="card">
<div class="card-title">同题比较 · 原协议 · 2,764 道</div>
<div class="cols"><div><span>SkillOpt 独过</span><b>343</b></div><div><span>AR1 独过</span><b>182</b></div><div><span>净胜题数</span><b>+161</b></div><div><span>百分点</span><b>+5.82</b></div></div>
<div class="scale" aria-label="161 题净优势中，多救回 111 题，少回退 50 题"><span>多救回 111</span><span>少回退 50</span></div>
<div class="muted">以 S0 的成绩为参照。另有 1,545 道都通过，694 道都失败。</div>
<a class="jump" href="#inspect">逐题查看代码与判分 ↓</a></section>"""
css="""
*{box-sizing:border-box}html{scroll-padding-top:24px}body{margin:0;background:#f5f6f4;color:#1b303a;font:16px/1.85 -apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif}
a{color:#05665f;text-underline-offset:3px}main{max-width:1340px;margin:auto;padding:36px 30px 96px;display:grid;grid-template-columns:220px minmax(0,1fr);gap:34px}
aside{position:sticky;top:28px;align-self:start;max-height:94vh;overflow:auto}aside a{display:block;text-decoration:none;font-size:14px;line-height:1.5;padding:9px 7px;border-bottom:1px solid #dae0e1}aside a:hover{background:#e4edeb}
article{min-width:0;background:white;border:1px solid #e1e6e6;padding:clamp(18px,3vw,48px);border-radius:15px}
.eyebrow,.card-title{letter-spacing:.08em;font-size:12px;font-weight:700;color:#4a6269}.eyebrow{padding:7px}
h1{font-size:clamp(27px,3vw,39px);line-height:1.35;margin:0 0 12px}h1+p,.muted{font-size:13px;color:#5a6d75}
h2{font-size:25px;line-height:1.4;padding-top:28px;border-top:1px solid #d6dfdf;margin:42px 0 22px}
h3{font-size:19px;line-height:1.5;margin:32px 0 12px}p,li{overflow-wrap:anywhere}li{margin:10px 0}ul{padding-left:1.4em}.lead{font-size:18px}
.card,blockquote{margin:18px 0;background:#eef6f3;padding:22px;border-radius:10px}blockquote{border-left:4px solid #277e74}
.cols{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:12px 0}
.cols span{font-size:14px}.cols b{display:block;font-size:32px;line-height:1.3;color:#005950;font-variant-numeric:tabular-nums}
.scale{display:flex;background:#19675f;color:white;font-size:14px;text-align:center;font-weight:600;overflow:hidden;border-radius:5px;margin-bottom:7px}
.scale span{flex:111;padding:4px 0}.scale span+span{flex:50;background:#33506a}
.jump{display:inline-block;margin-top:10px;font-weight:600}
.scroll{overflow:auto;margin:18px 0}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.6;font-variant-numeric:tabular-nums}
th,td{vertical-align:top;padding:10px;border-bottom:1px solid #dde4e6;min-width:56px;overflow-wrap:break-word}th{background:#254456;color:#fff;text-align:left;white-space:nowrap}
tr:nth-child(even){background:#f4f7f7}td:first-child{min-width:92px}tbody tr:hover{background:#f0f5e8}
code,pre{font:13px/1.55 ui-monospace,Menlo,Consolas,monospace}code{background:#edf2f3;color:#134355;border-radius:4px;padding:2px 4px;overflow-wrap:anywhere}
pre{background:#eff3f5;white-space:pre-wrap;overflow-wrap:anywhere;padding:12px;border-radius:7px;overflow:auto;max-height:480px;margin:7px 0}
#inspect{grid-column:1/-1;min-width:0;padding:clamp(15px,3vw,40px);background:white;border:1px solid #dce3e4;border-radius:14px}#inspect h2{margin:0;padding-top:0;border:none}
#compare{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
#compare pre.code{background:#18313e;color:#ecf5fa;white-space:pre;max-height:660px}#compare h3{margin:12px 0 0}
.controls{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin:12px 0}select,input,button{font:inherit;font-size:14px;border:1px solid #a7babd;color:#123;background:white;border-radius:5px;padding:6px 10px}
button{cursor:pointer}button:hover{background:#e2f3ef}#qid{width:105px}#list{max-width:100%;width:310px}
.pill{font-weight:700;font-size:14px;padding:4px 9px;border-radius:4px;background:#deefe8;color:#03634f}.fail{background:#fae9e3;color:#923d20}
details{margin:14px 0}summary{cursor:pointer;color:#03645d}#info{font-weight:600;margin-top:24px}
@media(max-width:970px){main{display:block;padding:12px}aside{position:static;max-height:none;margin-bottom:16px}aside a{display:inline-block;margin-right:10px}#inspect{margin-top:20px}.cols{grid-template-columns:repeat(2,minmax(0,1fr))}#compare{grid-template-columns:1fr}}
@media print{main{display:block;padding:0}body,article{background:white;font-size:10pt}aside,#inspect,.jump{display:none}article{padding:0;border:0}.scroll{overflow:visible}table{font-size:8pt}th,td{white-space:normal;color:black;padding:4px}tr,.card,blockquote{break-inside:avoid}h2,h3{break-after:avoid}code{font-size:8pt}}
"""
inspector="""
<section id="inspect"><h2>逐题对照</h2>
<p>可查看 525 道原协议胜负不同的题、41 道 C0 新增分歧和 6627。下方展示保存的回复按原协议提取的代码，失败原因来自第一条错误记录。C0 分数单独显示。所有内容来自本地文件。</p>
<div class="controls">
<select id="which" aria-label="筛选分歧"><option value="all">全部 567 题</option><option value="so">原协议 SkillOpt 独过</option><option value="ar">原协议 AR1 独过</option><option value="extra">仅 C0 出现分歧</option><option value="miss">缺失有效判定</option></select>
<input id="qid" aria-label="按题号搜索" placeholder="输入题号" inputmode="numeric">
<select id="list" aria-label="选择题号"></select><button id="prev">上一题</button><button id="next">下一题</button></div>
<div id="choose" class="controls">代表题</div><div id="info"></div>
<details><summary>题面原文</summary><pre id="question"></pre></details><div id="compare"></div>
<noscript>要使用本地题目切换功能，请在浏览器中启用 JavaScript。正文和 CSV 无需 JavaScript。</noscript>
<p><a href="#s1">回到结论 ↑</a></p></section>"""
js="""
const rows=JSON.parse(document.getElementById('data').textContent);
const get=id=>document.getElementById(id);
const list=get('list');
const labels={so:'SkillOpt 独过',ar:'AR1 独过',extra:'C0 分歧',miss:'SkillOpt 提取为空'};
const names=['SkillOpt','A0fix-AR1'];
function node(tag,txt,cls=''){const p=document.createElement(tag);p.textContent=txt;p.className=cls;return p}
function score(x){return x===1?'通过':x===0?'未过':'剔除'}
function show(){
  const r=rows.find(d=>d.id===list.value);
  get('question').textContent=r?r.question:'';
  get('info').textContent=r?'#'+r.id+' · '+r.group+' · '+r.kind+' · S0 '+score(r.s0)+' · P '+score(r.p):'没有匹配的题号';
  get('compare').replaceChildren();
  if(!r)return;
  r.arms.forEach((z,i)=>{
    const pane=node('div','');
    pane.append(node('h3',names[i]),node('span','原协议 '+score(z.orig)+'　C0 '+score(z.c0),'pill'+(z.orig===1?'':' fail')));
    pane.append(node('div','结束原因 '+(z.finish||'缺失')+'　通过用例占比 '+(100*z.soft).toFixed(1)+'%　代码前文字 '+(z.pre<0?'无围栏':z.pre+' 字符'),'muted'));
    pane.append(node('pre',z.why||'原协议无错误记录'));
    pane.append(node('pre',z.code||'提取结果为空','code'));
    const details=node('details','');details.append(node('summary','完整模型回复'),node('pre',z.text));pane.append(details);
    get('compare').append(pane)
  })
}
function fill(id){
  const value=get('qid').value.trim(),key=get('which').value;
  const filtered=rows.filter(r=>(key==='all'||r.category===key)&&r.id.includes(value));
  list.replaceChildren(...filtered.map(r=>new Option('#'+r.id+' · '+labels[r.category],r.id)));
  if(id&&filtered.some(r=>r.id===id))list.value=id;
  else if(filtered.some(r=>r.id===value))list.value=value;
  show()
}
get('qid').oninput=()=>fill();get('which').onchange=()=>{get('qid').value='';fill()};list.onchange=show;
function move(n){if(list.length){list.selectedIndex=(list.selectedIndex+list.length+n)%list.length;show()}}
get('prev').onclick=()=>move(-1);get('next').onclick=()=>move(1);
for(const id of ['4245','1221','3727','2625','2346','3920','332','2270','4751','6627']){
  const btn=node('button',id);btn.onclick=()=>{get('qid').value='';get('which').value='all';fill(id)};get('choose').append(btn)
}
fill('4245');
"""
def build():
    R=[read(a),read(b)]
    rows=[]
    for k in sorted(D,key=int):
        u,v=(r[k] for r in R)
        if u['hard']==v['hard'] and u['c0']==v['c0']:continue
        cat='miss' if u['hard']<0 else 'so' if u['hard']>v['hard'] else 'ar' if u['hard']<v['hard'] else 'extra'
        group=next(h for h in ('1965','241','559') if k in G[h])
        row=dict(id=k,group=('Test' if group=='1965' else 'Mini')+group,kind=meta[k]['kind'],category=cat,question=D[k]['question'],s0=int(meta[k]['orig_s0']),p=int(meta[k]['orig_p']),arms=[])
        for t in [u,v]:
            row['arms'].append(dict(orig=t['hard'],c0=t['c0'],soft=t['soft'],finish=t['finish'],why=t['why'],pre=t['pre'],code=t['code'],text=t['content']))
        rows.append(row)
    assert Counter(r['category'] for r in rows)==dict(so=343,ar=182,extra=41,miss=1)
    content,nav=md((out/'REPORT.md').read_text())
    encoded=json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    result=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>SkillOpt 与 AR1 · GLM-5.2 实验复核</title><style>{css}</style></head><body>
<main><aside><div class="eyebrow">APPS-PLUS　/　离线复核</div>{nav}<a href="#inspect"><b>逐题对照 · 567 题</b></a><a href="REPORT.md">Markdown 原文</a></aside>
<article>{content}</article>{inspector}</main><script id="data" type="application/json">{encoded}</script><script>{js}</script></body></html>"""
    (out/'REPORT.html').write_text(result)
if __name__=='__main__':build()
