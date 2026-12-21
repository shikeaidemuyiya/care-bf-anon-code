import re, pathlib, urllib.request, urllib.parse
root = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill"); raw = root/"data"/"raw"
UA = {"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
def fetch(url, timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
base = "https://www.cs.huji.ac.il/labs/parallel/workload/"
direct = {
 "SDSC-SP2-1998-4.2-cln.swf.gz": base+"l_sdsc_sp2/SDSC-SP2-1998-4.2-cln.swf.gz",
 "HPC2N-2002-2.2-cln.swf.gz": base+"l_hpc2n/HPC2N-2002-2.2-cln.swf.gz",
}
for name,u in direct.items():
    dst = raw/name
    if dst.exists() and dst.stat().st_size>1000: print("HAVE", name, dst.stat().st_size); continue
    try:
        d = fetch(u, 120); dst.write_bytes(d); print("DL", name, len(d))
    except Exception as ex: print("FAIL", name, str(ex)[:70])
for lg in ["l_lanl_cm5","l_das2","l_sdsc_blue","l_kth"]:
    try:
        h = fetch(base+lg+"/index.html", 30).decode("utf-8","ignore")
        hrefs = re.findall(r'href="([^"]+)"', h)
        print("== ", lg, "n_hrefs", len(hrefs))
        print([x for x in hrefs if 'swf' in x.lower() or 'gz' in x.lower()][:12])
    except Exception as ex:
        print(lg, "FAIL", str(ex)[:60])
