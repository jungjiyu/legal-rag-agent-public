# scripts/check_corpus.ps1
# Check artifacts/corpus.jsonl quality (similar tone to check_statutes.ps1)
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\check_corpus.ps1 -File artifacts\corpus.jsonl

param(
  [Parameter(Mandatory = $true)]
  [string]$File
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Fail($msg) {
  Write-Host "[FAIL]  $msg" -ForegroundColor Red
  exit 1
}
function Ok($msg) {
  Write-Host "[OK]    $msg" -ForegroundColor Green
}
function Warn($msg) {
  Write-Host "[WARN]  $msg" -ForegroundColor Yellow
}

if (-not (Test-Path $File)) {
  Fail "File not found: $File"
}

# ---- Load JSONL ----
$docs = New-Object System.Collections.Generic.List[object]
$lineNo = 0

Get-Content -LiteralPath $File -Encoding UTF8 | ForEach-Object {
  $lineNo++
  $line = $_.Trim()
  if ($line.Length -eq 0) { return }

  try {
    $obj = $line | ConvertFrom-Json
    $docs.Add($obj) | Out-Null
  } catch {
    # NOTE: PowerShell parses "$lineNo:" as drive syntax -> must use ${}
    Fail "Invalid JSON at line ${lineNo}: $($_.Exception.Message)"
  }
}

Write-Host ""
Write-Host "== 0) Total docs ==" -ForegroundColor Cyan
Write-Host ("{0} docs" -f $docs.Count)

if ($docs.Count -eq 0) {
  Fail "No documents found (empty corpus)."
}

# Helper: safe property getter
function Get-Prop($o, $name) {
  if ($null -eq $o) { return $null }
  if ($o.PSObject.Properties.Name -contains $name) { return $o.$name }
  return $null
}

# ---- 1) Types distribution ----
Write-Host ""
Write-Host "== 1) Docs per type ==" -ForegroundColor Cyan

$types = @(
  $docs | ForEach-Object { (Get-Prop $_ "type") } |
    Where-Object { $_ -ne $null -and $_.ToString().Trim().Length -gt 0 }
)

if ($types.Count -eq 0) {
  Warn "No 'type' field found on any doc."
} else {
  ($types | Group-Object | Sort-Object Count -Descending |
    Select-Object @{n="type";e={$_.Name}}, @{n="count";e={$_.Count}} |
    Format-Table -AutoSize) | Out-Host
}

# ---- 2) Laws distribution (if present) ----
Write-Host ""
Write-Host "== 2) Docs per law (if present) ==" -ForegroundColor Cyan

$laws = @(
  $docs | ForEach-Object { (Get-Prop $_ "law") } |
    Where-Object { $_ -ne $null -and $_.ToString().Trim().Length -gt 0 }
)

if ($laws.Count -eq 0) {
  Warn "No 'law' field found (this is OK for non-statute docs)."
} else {
  ($laws | Group-Object | Sort-Object Count -Descending |
    Select-Object @{n="law";e={$_.Name}}, @{n="count";e={$_.Count}} |
    Format-Table -AutoSize) | Out-Host
}

# ---- 3) Duplicate doc_id check ----
Write-Host ""
Write-Host "== 3) Duplicate doc_id check ==" -ForegroundColor Cyan

$docIds = @(
  $docs | ForEach-Object { (Get-Prop $_ "doc_id") } |
    Where-Object { $_ -ne $null -and $_.ToString().Trim().Length -gt 0 }
)

if ($docIds.Count -ne $docs.Count) {
  Warn ("Some docs are missing doc_id (found {0} doc_id for {1} docs)" -f $docIds.Count, $docs.Count)
}

$dups = @($docIds | Group-Object | Where-Object { $_.Count -gt 1 })
if ($dups.Count -gt 0) {
  Warn ("Found duplicate doc_id groups: {0}" -f $dups.Count)
  $dups | Select-Object -First 20 | ForEach-Object {
    Write-Host (" - {0} (x{1})" -f $_.Name, $_.Count)
  }
  Fail "Duplicate doc_id exists. Fix merge/dedup."
} else {
  Ok "No duplicate doc_id"
}

# ---- 4) Empty / whitespace-only text ----
Write-Host ""
Write-Host "== 4) Empty text check ==" -ForegroundColor Cyan

$empty = New-Object System.Collections.Generic.List[object]
foreach ($d in $docs) {
  $t = Get-Prop $d "text"
  if ($null -eq $t -or $t.ToString().Trim().Length -eq 0) {
    $empty.Add($d) | Out-Null
  }
}

if ($empty.Count -gt 0) {
  Warn ("Found empty text docs: {0}" -f $empty.Count)
  $empty | Select-Object -First 20 | ForEach-Object {
    $id = (Get-Prop $_ "doc_id")
    $tp = (Get-Prop $_ "type")
    $lw = (Get-Prop $_ "law")
    Write-Host (" - doc_id={0}, type={1}, law={2}" -f $id, $tp, $lw)
  }
  Fail "Empty text docs exist."
} else {
  Ok "No empty text docs"
}

# ---- 5) Required-ish fields quick scan ----
Write-Host ""
Write-Host "== 5) Required fields presence (soft) ==" -ForegroundColor Cyan

$missingType = @($docs | Where-Object { (Get-Prop $_ "type") -eq $null -or (Get-Prop $_ "type").ToString().Trim().Length -eq 0 }).Count
$missingCreatedAt = @($docs | Where-Object { (Get-Prop $_ "created_at") -eq $null -or (Get-Prop $_ "created_at").ToString().Trim().Length -eq 0 }).Count
$missingTags = @($docs | Where-Object { (Get-Prop $_ "tags") -eq $null }).Count

if ($missingType -gt 0) { Warn ("Missing type: {0}" -f $missingType) } else { Ok "All docs have type" }
if ($missingCreatedAt -gt 0) { Warn ("Missing created_at: {0}" -f $missingCreatedAt) } else { Ok "All docs have created_at" }
if ($missingTags -gt 0) { Warn ("Missing tags: {0} (OK depending on schema)" -f $missingTags) } else { Ok "All docs have tags field" }

# ---- 6) Quick sanity: statutes header check (only for type=statute) ----
Write-Host ""
Write-Host "== 6) Statute header sanity (optional) ==" -ForegroundColor Cyan

$statutes = @($docs | Where-Object { (Get-Prop $_ "type") -eq "statute" })
if ($statutes.Count -eq 0) {
  Warn "No statute docs found in corpus (is this expected?)"
} else {
  $badHeaders = New-Object System.Collections.Generic.List[object]
  foreach ($s in $statutes) {
    $text = (Get-Prop $s "text")
    if ($null -eq $text) { continue }
    $firstLine = $text.ToString().Split("`n")[0].Trim()
    if (-not $firstLine.StartsWith("# ")) {
      $badHeaders.Add([pscustomobject]@{
        doc_id     = (Get-Prop $s "doc_id")
        first_line = $firstLine
      }) | Out-Null
    }
  }

  if ($badHeaders.Count -gt 0) {
    Warn ("Found statute docs without '# ' header: {0}" -f $badHeaders.Count)
    $badHeaders | Select-Object -First 20 | Format-Table -AutoSize | Out-Host
    Warn "Not failing by default. Inspect if needed."
  } else {
    Ok "All statute docs start with '# ' header"
  }
}

Write-Host ""
Ok "All checks passed."
