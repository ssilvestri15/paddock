"""Writes www/main-min.js, the gateway's app bundle: the backup module (export, import, decoder) among twenty
others. www/srp-min.js is written by hand; its constants are fakerouter's N, K_MULT and H_NG."""
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fakerouter as fr

HERE = os.path.dirname(os.path.abspath(__file__))
rnd = random.Random(7)
shim = r'''/*! main-min.js | tch gui bundle */
(function(w,D){function Q(s){if(!(this instanceof Q))return new Q(s);this.e="string"==typeof s?Array.prototype.slice.call(D.querySelectorAll(s)):[s]}Q.prototype={each:function(f){this.e.forEach(f);return this},prop:function(k,v){return this.each(function(e){e[k]=v})},val:function(){return this.e[0]?this.e[0].value:""},text:function(t){return this.each(function(e){e.textContent=t})},addClass:function(c){return this.each(function(e){e.classList.add(c)})},removeClass:function(c){return this.each(function(e){e.classList.remove(c)})},on:function(n,f){return this.each(function(e){e.addEventListener(n,f)})}};w.$=Q})(window,document);
var tch=tch||{};tch.hexstr=function(s){return Array.prototype.map.call(s,function(c){return("0"+c.charCodeAt(0).toString(16)).slice(-2)}).join("")};tch.sha=function(t){return crypto.subtle.digest("SHA-256",new TextEncoder().encode(t)).then(function(b){return new Uint8Array(b)})};tch.sha1hex=function(t){return t};tch.modal=function(u,c){return fetch(u,{credentials:"same-origin"}).then(function(r){if(403===r.status)throw new Error("unauth");return r.text()}).then(c)};
'''
names = ["wireless", "dsl", "voice", "lan", "firewall", "nat", "ddns", "qos", "usb", "iptv", "parental", "diagnostics",
         "wan", "time", "mobile", "eco", "upnp", "dhcp", "ipv6", "telephony"]
mods = []
for n in names:
    vs = ",".join("%s%d:%s" % (rnd.choice("abcdefghpqrstuvz"), i, rnd.choice(['""', "0", "!1", "[]", "null", str(rnd.randint(1, 4096))]))
                  for i in range(rnd.randint(6, 14)))
    fns = []
    for j in range(rnd.randint(3, 7)):
        op = rnd.choice(['return this.v&&this.v.length>%d' % j,
                         'var e=$("#%s-%d");e.addClass("hide");return e' % (n, j),
                         'return tch.modal("/modals/%s-modal.lp",function(h){document.getElementById("modal-body").innerHTML=h})' % n,
                         'for(var i=0;i<%d;i++)this.q.push(i*%d);return this.q' % (rnd.randint(2, 9), rnd.randint(2, 9)),
                         'return(this.c||0)+%d' % rnd.randint(1, 99)])
        fns.append("f%d:function(){%s}" % (j, op))
    mods.append('tch.%s={u:"/modals/%s-modal.lp",%s,%s};' % (n, n, vs, ",".join(fns)))
backup = ('tch.backup={u:"/modals/backup.lp",exp:function(){location.href=this.u+"?action=export&ts="+Date.now()},'
          'imp:function(f){var d=new FormData;d.append("file",f);d.append("action","import");return fetch(this.u,{method:"POST",body:d,credentials:"same-origin"})},'
          'dec:function(v,sn){return tch.sha("tch-backup:"+sn).then(function(k){var r=atob(v),o="";for(var i=0;i<r.length;i++)o+=String.fromCharCode(r.charCodeAt(i)^k[i%k.length]);return o})},'
          'show:function(x){var p=new DOMParser().parseFromString(x,"text/xml"),c=p.querySelector("config"),sn=c.getAttribute("serial");'
          'return Promise.all(Array.prototype.map.call(p.querySelectorAll("param[enc=tchb1]"),function(e){return tch.backup.dec(e.textContent,sn).then(function(t){return[e.getAttribute("name"),t]})}))}};')
mods.insert(len(mods) * 2 // 3, backup)
with open(os.path.join(HERE, "www", "main-min.js"), "w", encoding="utf-8") as f:
    f.write(shim + "".join(mods) + "\n")
