# Wait until the ordinary ceramic/aerogel download finishes, then
# infer with the existing 3B, clean, rebuild the graph, and train.
# Does not overwrite he8995llama or he8995clean.
$ErrorActionPreference = "Stop"
$Root = "F:\cursor_project\cursor_project\materials_concepts"
$Py = "F:\Users\lzu\anaconda3\envs\matterchat_5080\python.exe"
$InferPy = "F:\Users\lzu\anaconda3\python.exe"
$Run = "heplain"
Set-Location $Root
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
New-Item -ItemType Directory -Force -Path "logs","data/graph","data/table/lookup","data/model/$Run","data/embeddings_$Run" | Out-Null
$log = "logs/after-plain.log"

function Write-Log($msg) {
  $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
  Add-Content -Path $log -Value $line
  Write-Host $line
}

function Get-Collector {
  Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -like "*collect_plain_libs.py*" }
}

function Download-Finished {
  $path = "F:\cursor_project\cursor_project\Matterchat\data\hec_abstracts\plain_libs_state.json"
  if (-not (Test-Path $path)) { return $false }
  $st = Get-Content $path -Raw | ConvertFrom-Json
  return ([int]$st.query_index -ge 2) -and (-not $st.token)
}

Write-Log "waiting for plain library download"
while (-not (Download-Finished)) {
  if (-not (Get-Collector)) {
    Write-Log "collector not running, resuming download"
    & $Py -u "F:\cursor_project\cursor_project\Matterchat\data\hec_abstracts\collect_plain_libs.py"
    if ($LASTEXITCODE -ne 0) { Write-Log "collector exit $LASTEXITCODE"; Start-Sleep -Seconds 30 }
  } else {
    Start-Sleep -Seconds 60
  }
}
Write-Log "download finished"

$todo = "data/llama_he/plain.todo.csv"
$tags = "data/llama_he/plain.tags.csv"
$clean = "data/llama_he/plain.tags.clean.csv"
& $Py -c @"
import pandas as pd
works = pd.read_csv('data/table/high-entropy.works.csv')
empty = works.llama_concepts.astype(str).isin(['[]', 'nan', ''])
todo = works.loc[empty]
todo.to_csv(r'$todo', index=False)
print('todo', len(todo), 'works', len(works), flush=True)
"@
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Log "3B inference on unlabeled papers"
& $InferPy -u llama_he/infer_qlora.py `
  --works $todo `
  --adapter data/llama_he/qlora_out_official `
  --out-csv $tags `
  --max-new-tokens 128 `
  --save-every 25
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Log "clean tags"
& $Py -u llama_he/clean_tags.py $tags --out $clean --max-tags 20
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Log "apply tags"
& $Py llama_he/apply_to_works.py $clean --mode merge
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$n = & $Py -c "import pandas as pd; print(len(pd.read_csv('data/table/high-entropy.works.csv', usecols=['id'])))"
$n = "$n".Trim()
Write-Log "graph on $n works"

& $Py -u materials_concepts/graph/build.py `
  --input_path data/table/high-entropy.works.csv `
  --output_path "data/graph/edges.$Run.pkl" `
  --output_lookup_path "data/table/lookup/lookup.$Run.csv" `
  --colname llama_concepts `
  --min_occurence 5 `
  --min_words 2 `
  --max_words 8 `
  --min_occurence_elements 3 `
  --min_amount_elements 2
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Log "create_data"
Push-Location materials_concepts/model
& $Py create_data.py `
  --graph_path "../../data/graph/edges.$Run.pkl" `
  --data_path "../../data/model/$Run/data.pkl" `
  --year_start_train 2020 `
  --year_start_test 2023 `
  --year_delta 3 `
  --edges_used_train 450000 ` # positives already exceed 45000 on this graph; 450000 keeps about 43% positive
  --edges_used_test 5000 `
  --train_val_split 0.8 `
  --min_links 1 `
  --verbose True
Pop-Location
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Log "MatSciBERT encode end=$n"
& $Py -u materials_concepts/word_embeddings/generate.py `
  --concepts_path data/table/high-entropy.works.csv `
  --lookup_path "data/table/lookup/lookup.$Run.csv" `
  --output_path "data/embeddings_$Run/" `
  --step_size 200 `
  --start 0 `
  --end $n `
  --log_to_stdout True
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Log "average embeddings"
$common = @(
  "--concepts_path","data/table/high-entropy.works.csv",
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

Write-Log "train"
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
Write-Log "DONE $Run"
