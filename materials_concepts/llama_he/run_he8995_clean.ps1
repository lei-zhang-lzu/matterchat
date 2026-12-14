# Rebuild the concept graph and retrain from the post-QA cleaner.
# Uses the original 8995 tagged papers only. The later 113 unlabeled rows stay in
# high-entropy.works.csv but are not part of this graph.
param(
  [string]$TagsCsv = "data/llama_he/he8995.official_tags.clean.csv",
  [string]$Py = "F:\Users\lzu\anaconda3\envs\matterchat_5080\python.exe",
  [string]$Run = "he8995clean",
  [string]$WorksSnap = "data/table/high-entropy.works.he8995clean.csv"
)

$ErrorActionPreference = "Stop"
Set-Location "F:\cursor_project\cursor_project\materials_concepts"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

Write-Host "=== apply cleaned tags onto matching works rows ==="
& $Py llama_he/apply_to_works.py $TagsCsv --mode merge
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== snapshot the 8995 tagged papers ==="
& $Py -c @"
import pandas as pd
works = pd.read_csv('data/table/high-entropy.works.csv')
tags = pd.read_csv(r'$TagsCsv')
works['id'] = works['id'].astype(str)
tags['id'] = tags['id'].astype(str)
snap = works[works.id.isin(set(tags.id))].drop_duplicates('id')
if len(snap) != tags.id.nunique():
    raise SystemExit(f'snapshot {len(snap)} != tags {tags.id.nunique()}')
snap.to_csv(r'$WorksSnap', index=False)
print('snapshot', len(snap), flush=True)
"@
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

New-Item -ItemType Directory -Force -Path "data/graph","data/table/lookup","data/model/$Run","data/embeddings_$Run","logs" | Out-Null

Write-Host "=== build graph ==="
& $Py -u materials_concepts/graph/build.py `
  --input_path $WorksSnap `
  --output_path "data/graph/edges.$Run.pkl" `
  --output_lookup_path "data/table/lookup/lookup.$Run.csv" `
  --colname llama_concepts `
  --min_occurence 5 `
  --min_words 2 `
  --max_words 8 `
  --min_occurence_elements 3 `
  --min_amount_elements 2
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== create_data ==="
Push-Location materials_concepts/model
& $Py create_data.py `
  --graph_path "../../data/graph/edges.$Run.pkl" `
  --data_path "../../data/model/$Run/data.pkl" `
  --year_start_train 2020 `
  --year_start_test 2023 `
  --year_delta 3 `
  --edges_used_train 45000 `
  --edges_used_test 5000 `
  --train_val_split 0.8 `
  --min_links 1 `
  --verbose True
Pop-Location
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== MatSciBERT encode ==="
& $Py -u materials_concepts/word_embeddings/generate.py `
  --concepts_path $WorksSnap `
  --lookup_path "data/table/lookup/lookup.$Run.csv" `
  --output_path "data/embeddings_$Run/" `
  --step_size 200 `
  --start 0 `
  --end 8995 `
  --log_to_stdout True
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== average embeddings ==="
$common = @(
  "--concepts_path",$WorksSnap,
  "--lookup_path","data/table/lookup/lookup.$Run.csv",
  "--filter_path","data/table/lookup/lookup.$Run.csv",
  "--embeddings_dir","data/embeddings_$Run/",
  "--store_concepts_ids","True"
)
foreach ($year in 2020,2023,2026) {
  & $Py -u materials_concepts/word_embeddings/average_embs.py @common `
    --output_path "data/model/$Run/word-embs.$year.pkl.gz" `
    --until_year $year
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& $Py -c @"
import gzip, pickle
from pathlib import Path
root=Path(r'data/model/$Run')
with gzip.open(root/'word-embs.2020.pkl.gz','rb') as f: e20=pickle.load(f)
with gzip.open(root/'word-embs.2023.pkl.gz','rb') as f: e23=pickle.load(f)
with gzip.open(root/'word-embs.2026.pkl.gz','rb') as f: e26=pickle.load(f)
print('sizes', len(e20), len(e23), len(e26))
a20=a23=0
for k,v in e26.items():
    if k not in e20: e20[k]=v; a20+=1
    if k not in e23: e23[k]=v; a23+=1
print('backfilled', a20, a23)
with gzip.open(root/'word-embs.2020.pkl.gz','wb') as f: pickle.dump(e20,f,protocol=4)
with gzip.open(root/'word-embs.2023.pkl.gz','wb') as f: pickle.dump(e23,f,protocol=4)
"@
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== train ==="
& $Py -u materials_concepts/model/combi/train.py `
  --data_path "data/model/$Run/data.pkl" `
  --emb_c_train_path "data/model/$Run/word-embs.2020.pkl.gz" `
  --emb_c_test_path "data/model/$Run/word-embs.2023.pkl.gz" `
  --lr 0.001 --batch_size 1000 --num_epochs 200 --pos_ratio 0.3 `
  --layers "[1536,1024,819,10,1]" --step_size 40 --gamma 0.95 --dropout 0.1 `
  --sliding_window 5 --log_interval 10 `
  --log_file "logs/train-$Run.log" `
  --save_model "data/model/$Run/model.pt" `
  --seed 42
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Py -c @"
import re, shutil
from pathlib import Path
text=Path(r'logs/train-$Run.log').read_text(encoding='utf-8', errors='ignore')
rows=[(int(a),float(b),float(c)) for a,b,c in re.findall(r'Epoch: (\d+), Loss: ([0-9.]+), AUC: ([0-9.]+)', text)]
best=max(rows, key=lambda x: x[2])
print('best', best, 'last', rows[-1])
src=Path(r'data/model/$Run')/f'model.pt.{best[0]}'
dst=Path(r'data/model/$Run/model.pt')
shutil.copy2(src, dst)
print('promoted', src.name)
"@

Write-Host "DONE $Run"
