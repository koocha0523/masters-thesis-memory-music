"""matplotlib の SVG を、Figma で直しやすい形に整える（字は1つの字の部品、点は1つずつの形、層の名前は日本語）。"""
import re, sys, copy
from pathlib import Path
import xml.etree.ElementTree as E
S="{http://www.w3.org/2000/svg}"; X="{http://www.w3.org/1999/xlink}"
E.register_namespace("","http://www.w3.org/2000/svg"); E.register_namespace("xlink","http://www.w3.org/1999/xlink")
名=[("figure","図"),("axes","面"),("matplotlib.axis_1","横軸"),("matplotlib.axis_2","縦軸"),("xtick","横の目盛り"),("ytick","縦の目盛り"),("text","字"),("PathCollection","点"),("PolyCollection","塗り"),("LineCollection","線"),("QuadMesh","マス"),("line2d","線"),("patch","形"),("legend","凡例"),("AxesImage","地図"),("image","地図")]
def 整える(p, q):
    t=E.parse(p); r=t.getroot()
    for m in r.findall(S+"metadata"): r.remove(m)
    defs={}
    for d in r.iter(S+"defs"):
        for c in d:
            if c.get("id") and c.tag!=S+"clipPath": defs[c.get("id")]=c
    def 広げる(n):
        for i,c in enumerate(list(n)):
            if c.tag==S+"use":
                o=defs[c.get(X+"href",c.get("href"))[1:]]; k=copy.deepcopy(o); k.attrib.pop("id",None)
                st=";".join(x for x in (o.get("style"),c.get("style")) if x)
                if st: k.set("style",st)
                k.set("transform",f"translate({c.get('x','0')} {c.get('y','0')})"+(" "+k.get("transform") if k.get("transform") else ""))
                n[i]=k
            else: 広げる(c)
    広げる(r)
    for pa in r.iter():
        for d in list(pa):
            if d.tag==S+"defs" and not d.findall(S+"clipPath"): pa.remove(d)
            elif d.tag==S+"defs":
                for c in list(d):
                    if c.tag!=S+"clipPath": d.remove(c)
            elif d.tag==S+"style": pa.remove(d)
    n=0
    for e in r.iter():
        st=e.attrib.pop("style",None)
        if st:
            for kv in st.split(";"):
                if ":" not in kv: continue
                k,v=[s.strip() for s in kv.split(":",1)]
                if k=="font-family": v="Noto Sans JP"
                if k=="font":
                    m=re.match(r"(?:(\d+|bold|normal)\s+)?([\d.]+)px",v); e.set("font-size",m[2]); e.set("font-family","Noto Sans JP")
                    if m[1]: e.set("font-weight",{"bold":"700","normal":"400"}.get(m[1],m[1]))
                    continue
                if k=="font-size": v=v.replace("px","")
                e.set(k,v)
        if e.tag==S+"text":
            n+=1; e.set("xml:space","preserve") if False else None
            tr=e.get("transform","")
            m=re.match(r"rotate\((-?[\d.]+)",tr)
            if m and abs(float(m[1]))<1e-6: e.attrib.pop("transform")
        i=e.get("id")
        if i and e.tag==S+"g":
            for a,b in 名:
                if i.startswith(a): e.set("id",b+(i[len(a):].replace("_"," ") or "")); break
    # 切り抜きは、はみ出す形だけに残す。中身が1つだけの組はほどく
    枠={}
    for c in r.iter(S+"clipPath"):
        b=c.find(S+"rect")
        if b is not None: 枠[c.get("id")]=[float(b.get(k)) for k in("x","y","width","height")]
    for e in r.iter():
        cp=e.get("clip-path")
        if not cp: continue
        x,y,w,h=枠.get(cp[5:-1],(0,0,0,0)); d=e.get("d")
        if d is None: continue
        v=[float(a) for a in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?",d)]; m=re.match(r"translate\((-?[\d.]+) (-?[\d.]+)\)",e.get("transform","")); tx,ty=(float(m[1]),float(m[2])) if m else (0,0)
        X_=[a+tx for a in v[::2]]; Y_=[a+ty for a in v[1::2]]
        if min(X_)>=x-.6 and max(X_)<=x+w+.6 and min(Y_)>=y-.6 and max(Y_)<=y+h+.6: del e.attrib["clip-path"]
    def ほどく(n):
        for i,c in enumerate(list(n)):
            ほどく(c)
            if c.tag==S+"g" and not (set(c.attrib)-{"id"}):
                k=list(c)
                if len(k)==0: n.remove(c)
                elif len(k)==1:
                    o=k[0]
                    if c.get("id") and (o.tag!=S+"text" or c.get("id").startswith("ふち")): o.set("id",c.get("id"))
                    n[list(n).index(c)]=o
    ほどく(r)
    for g in r.iter(S+"g"):                       # 1つずつの点の組は、「点」の組に直に入れる
        if (g.get("id")or"").startswith(("点","線")) :
            for k in list(g):
                if k.tag==S+"g" and not (set(k.attrib)-{"id"}):
                    j=list(g).index(k); g.remove(k)
                    for z in reversed(list(k)): g.insert(j,z)
    vb=r.get("viewBox").split(); r.set("width",vb[2]); r.set("height",vb[3])
    t.write(q,encoding="utf-8",xml_declaration=True); return n
if __name__=="__main__":
    d=Path(sys.argv[1]); o=d/"整"; o.mkdir(exist_ok=True)
    for f in sorted(d.glob("*.svg")): print(f.name, 整える(f,o/f.name), (o/f.name).stat().st_size//1024,"KB")
