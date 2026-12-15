# Phase 0 migration: run ONCE from the repo root in PowerShell:
#   cd "E:\Cellula Technologies\Teeth_Classification_Using_EfficientNetB4"
#   powershell -ExecutionPolicy Bypass -File _phase0\scripts\phase0_migrate.ps1
#
# What it does (nothing is deleted from your disk):
#   1. creates branch v2
#   2. moves the v1 code into legacy/
#   3. stops tracking the dataset, zip, mp4, PDFs and models (files stay on disk, in local_assets/)
#   4. moves the new Phase 0 scaffold from _phase0/ into the repo root
#   5. makes one commit on v2
$ErrorActionPreference = "Stop"

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }

if (-not (Test-Path ".git")) { throw "Run this from the repo root (the folder that contains .git)." }
if (-not (Test-Path "_phase0")) { throw "_phase0 folder not found next to .git." }

Step "Checking for uncommitted changes"
$dirty = git status --porcelain --untracked-files=no
if ($dirty) {
    Write-Host $dirty
    throw "You have uncommitted changes to tracked files. Commit or stash them first."
}

Step "Creating branch v2"
$current = git rev-parse --abbrev-ref HEAD
git branch v1-final $current 2>$null   # bookmark of the old state (ignored if it exists)
git checkout -b v2

Step "Moving v1 code into legacy/"
New-Item -ItemType Directory -Force -Path "legacy" | Out-Null
$moves = @{
    "Training"             = "legacy\notebooks"
    "Deployment"           = "legacy\deployment"
    "paper"                = "legacy\paper"
    "README.md"            = "legacy\README_v1.md"
    "How to Run Docker.txt"= "legacy\How_to_Run_Docker.txt"
}
foreach ($src in $moves.Keys) {
    if (Test-Path -LiteralPath $src) {
        $dst = $moves[$src]
        $tracked = git ls-files -- "$src"
        if ($tracked) { git mv -- "$src" "$dst" } else { Move-Item -LiteralPath $src -Destination $dst }
        Write-Host "  $src -> $dst"
    }
}
# git mv only moves tracked files; carry over anything untracked left behind (e.g. Deployment/model)
if (Test-Path "Deployment") {
    Get-ChildItem "Deployment" -Force | ForEach-Object {
        Move-Item -LiteralPath $_.FullName -Destination "legacy\deployment" -Force
    }
    Remove-Item "Deployment" -Force -Recurse
}

Step "Untracking large binaries (they stay on disk in local_assets/)"
New-Item -ItemType Directory -Force -Path "local_assets" | Out-Null
$binaries = @(
    "Teeth_Dataset",
    "Teeth Dataset.zip",
    "upload.mp4",
    "Teeth Classification.pdf",
    "legacy\paper\3713-13972-1-PB.pdf",
    "legacy\deployment\model"
)
foreach ($b in $binaries) {
    if (Test-Path -LiteralPath $b) {
        git rm -r --cached --quiet --ignore-unmatch -- "$b" | Out-Null
        $name = Split-Path $b -Leaf
        Move-Item -LiteralPath $b -Destination (Join-Path "local_assets" $name) -Force
        Write-Host "  untracked + moved: $b -> local_assets\$name"
    }
}

Step "Installing the Phase 0 scaffold into the repo root"
Get-ChildItem "_phase0" -Force | ForEach-Object {
    $dest = Join-Path (Get-Location) $_.Name
    if (Test-Path -LiteralPath $dest) { throw "Refusing to overwrite existing '$($_.Name)'." }
    Move-Item -LiteralPath $_.FullName -Destination $dest
    Write-Host "  + $($_.Name)"
}
Remove-Item "_phase0" -Force

# local_assets is private, never pushed
Add-Content -Path ".gitignore" -Value "`n# local copies of data/models/PDFs (Phase 0)`nlocal_assets/"

Step "Committing on v2"
git add -A
git commit -m "Phase 0: v2 scaffold (PyTorch package, configs, tests, CI); move v1 to legacy/; untrack data and models"

Step "Done"
Write-Host @"
Next:
  1. git push -u origin v2
  2. Check the Actions tab on GitHub: the CI job should go green.
  3. Optional, later: remove the old dataset/models from git HISTORY to shrink the repo
     (instructions in README.md > 'Repo history cleanup').
Your dataset is now at: local_assets\Teeth_Dataset
"@ -ForegroundColor Green
