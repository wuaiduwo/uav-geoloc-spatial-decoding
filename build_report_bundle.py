from pathlib import Path
import hashlib, json, zipfile

ROOT=Path(__file__).resolve().parent
S4=ROOT/'supplementary/S4_GroundWidth'
REPORT=ROOT/'PAPER_A_three_recommendations_report_2026-12-04.md'
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

files=[]
for p in sorted(S4.rglob('*')):
    if p.is_file() and p.name not in {'evidence_manifest.json','evidence_manifest.sha256'}:
        files.append({'path':p.relative_to(S4).as_posix(),'bytes':p.stat().st_size,'sha256':digest(p)})
manifest={'schema':'paper-a-followup-evidence-v1','generated':'2026-12-04',
          'report':{'path':REPORT.name,'bytes':REPORT.stat().st_size,'sha256':digest(REPORT)},
          'supplementary_root':'supplementary/S4_GroundWidth','files':files,
          'privacy':'prediction CSVs use normalized query and tile IDs; no local/server absolute paths'}
mp=S4/'analysis/evidence_manifest.json'
mp.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
mh=digest(mp)
(S4/'analysis/evidence_manifest.sha256').write_text(mh+'  evidence_manifest.json\n',encoding='ascii')

bundle=ROOT.parent/'PaperA_three_recommendations_evidence_2026-12-04.zip'
if bundle.exists(): raise FileExistsError(bundle)
with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    z.write(REPORT,REPORT.name)
    for p in sorted(S4.rglob('*')):
        if p.is_file(): z.write(p,'supplementary/S4_GroundWidth/'+p.relative_to(S4).as_posix())
with zipfile.ZipFile(bundle) as z:
    assert z.testzip() is None
    names=z.namelist()
    assert not any('internal_raw' in n for n in names)
    expected={REPORT.name:digest(REPORT)}
    expected.update({'supplementary/S4_GroundWidth/'+x['path']:x['sha256'] for x in files})
    expected['supplementary/S4_GroundWidth/analysis/evidence_manifest.json']=mh
    for name,want in expected.items():
        h=hashlib.sha256()
        with z.open(name) as f:
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        assert h.hexdigest()==want,name
    for name in names:
        if name.lower().endswith(('.csv','.json','.md','.py')):
            data=z.read(name)
            assert b'/media/zeh/' not in data and b'/home/zeh/' not in data and b'E:\\qhj\\' not in data,name
sha=digest(bundle)
(Path(str(bundle)+'.sha256')).write_text(sha+'  '+bundle.name+'\n',encoding='ascii')
print(json.dumps({'bundle':str(bundle),'bytes':bundle.stat().st_size,'sha256':sha,
                  's4_files':len(files),'zip_entries':len(names),'zip_integrity':'PASS',
                  'file_hashes':'PASS','server_paths_included':False},indent=2))
