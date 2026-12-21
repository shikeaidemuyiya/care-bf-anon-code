import re, json, pathlib, urllib.request, urllib.parse
root = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill")
raw = root/"data"/"raw"; raw.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
def fetch(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=timeout).read()
base = "https://www.cs.huji.ac.il/labs/parallel/workload/"
logs = ["l_sdsc_sp2","l_hpc2n","l_kth","l_lanl_cm5","l_das2","l_grid5000","l_bw","l_bluewaters","l_sdsc_blue"]
found = {}
for lg in logs:
    try:
        h = fetch(base+lg+"/index.html", 25).decode("utf-8","ignore")
        links = re.findall(r'href="([^"]+\.swf(?:\.gz)?)"', h)
        links = sorted(set(urllib.parse.urljoin(base+lg+"/", l) for l in links))
        found[lg] = links
        print(lg, "->", [l.split("/")[-1] for l in links])
    except Exception as ex:
        print(lg, "INDEX_FAIL", str(ex)[:60])
for lg, links in found.items():
    for u in links:
        name = u.split("/")[-1]
        if not name.endswith(".swf.gz") or "cln" not in name: continue
        dst = raw/name
        if dst.exists() and dst.stat().st_size > 1000: continue
        try:
            data = fetch(u, 120); dst.write_bytes(data); print("DL", name, len(data))
        except Exception as ex:
            print("DL_FAIL", name, str(ex)[:60])
