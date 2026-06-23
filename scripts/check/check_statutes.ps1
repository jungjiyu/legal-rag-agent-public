[CmdletBinding()]
param(
  [string]$File = "artifacts/statutes.jsonl",
  [switch]$StrictHeaderDup,
  [switch]$StrictExtrasDup
)

$ErrorActionPreference = "Stop"

function Fail([string]$msg) { Write-Host "[FAIL] $msg" -ForegroundColor Red; exit 1 }
function Warn([string]$msg) { Write-Host "[WARN] $msg" -ForegroundColor Yellow }
function Ok([string]$msg)   { Write-Host "[OK]   $msg" -ForegroundColor Green }
function Info([string]$msg) { Write-Host "`n== $msg ==" -ForegroundColor Cyan }

# --- Build Korean tokens WITHOUT embedding any non-ASCII in this file ---
$K_Je   = [char]0xC81C  # "제"
$K_Jo   = [char]0xC870  # "조"
$K_Eui  = [char]0xC758  # "의"
$K_Hang = [char]0xD56D  # "항"

$K_Preamble = ([char]0xC804).ToString() + ([char]0xBB38).ToString()  # "전"+"문"
$K_Addenda  = ([char]0xBD80).ToString() + ([char]0xCE59).ToString()  # "부"+"칙"

function Get-IntArticleNo($articleText) {
  if ($null -eq $articleText) { return $null }
  # match: 제 <digits> 조
  $pat = ("^{0}\s*(\d+)\s*{1}$" -f $K_Je, $K_Jo)
  if ($articleText -match $pat) { return [int]$Matches[1] }
  return $null
}

# 0) file exists
if (!(Test-Path $File)) { Fail "Not found: $File" }

# 1) load JSONL
$lines = Get-Content -Path $File -Encoding UTF8 | Where-Object { $_.Trim().Length -gt 0 }
if (!$lines -or $lines.Count -eq 0) { Fail "Empty file: $File" }

$docs = @()
foreach ($ln in $lines) {
  try { $docs += ($ln | ConvertFrom-Json) }
  catch {
    $prefix = $ln.Substring(0, [Math]::Min(80, $ln.Length))
    Fail "Invalid JSON line. Starts with: $prefix"
  }
}

Info "0) Total docs"
"{0} docs" -f $docs.Count

# 2) per-law counts
Info "1) Docs per law"
$perLaw = $docs | Group-Object law | Sort-Object Name |
  Select-Object @{n="law";e={$_.Name}}, @{n="count";e={$_.Count}}
$perLaw | Format-Table -AutoSize
if ($perLaw.Count -lt 1) { Fail "No law groups found. Check 'law' field." }

# 3) doc_id duplicates
Info "2) Duplicate doc_id check"
$dup = $docs | Group-Object doc_id | Where-Object { $_.Count -gt 1 }
if ($dup) {
  $dup | Select-Object Name, Count | Format-Table -AutoSize
  Fail "Duplicate doc_id groups: $($dup.Count)"
} else {
  Ok "No duplicate doc_id"
}

# 4) header-dup candidates in body
# We avoid Korean regex literals by using doc.article (loaded from JSON) as the prefix to check.
Info "3) Header-dup candidates (body starts with another article header)"

$bad = foreach ($d in $docs) {
  $t = [string]$d.text
  if ([string]::IsNullOrWhiteSpace($t)) { continue }

  # markdown: first line is "# ...", then blank line, then body
  $lines2 = $t -split "`n"
  if ($lines2.Count -lt 3) { continue }

  # find first non-empty line after the first blank line following header
  $idxBlank = -1
  for ($i=1; $i -lt $lines2.Count; $i++) {
    if ([string]::IsNullOrWhiteSpace($lines2[$i])) { $idxBlank = $i; break }
  }
  if ($idxBlank -lt 0) { continue }

  $bodyFirst = $null
  for ($j=$idxBlank+1; $j -lt $lines2.Count; $j++) {
    $s = $lines2[$j].Trim()
    if ($s.Length -gt 0) { $bodyFirst = $s; break }
  }
  if ($null -eq $bodyFirst) { continue }

  $art = [string]$d.article
  if ([string]::IsNullOrWhiteSpace($art)) { continue }

  # Candidate if body starts with the same article label again: "<article>" or "<article>(...)"
  if ($bodyFirst.StartsWith($art)) {
    [pscustomobject]@{
      doc_id = $d.doc_id
      law = $d.law
      article = $d.article
      body_first_line = $bodyFirst.Substring(0, [Math]::Min(90, $bodyFirst.Length))
    }
  }
}

if ($bad) {
  Warn "Found candidates: $($bad.Count)"
  $bad | Select-Object -First 30 | Format-Table -AutoSize
  if ($StrictHeaderDup) { Fail "Header-dup candidates found (StrictHeaderDup enabled)." }
  else { Warn "Not failing by default. Inspect if real." }
} else {
  Ok "No obvious header-dup candidates"
}

# 5) missing plain parent article sequence: only parents that are exactly "제N조"
Info "4) Missing parent article numbers (plain 'Article N' only)"

$laws = $docs | Select-Object -ExpandProperty law -Unique | Sort-Object
foreach ($law in $laws) {

  $childSuffixPat = (":{0}\d+$" -f $K_Hang)   # ":항1" etc. (constructed)

  $plainParentPat = ("^{0}\s*\d+\s*{1}$" -f $K_Je, $K_Jo)

  $parents = $docs | Where-Object {
    $_.law -eq $law -and $_.type -eq "statute" -and
    ([string]$_.article -match $plainParentPat) -and
    ([string]$_.doc_id -notmatch $childSuffixPat)
  }

  $nums = $parents |
    ForEach-Object { Get-IntArticleNo $_.article } |
    Where-Object { $_ -ne $null } |
    Sort-Object -Unique

  if (!$nums -or $nums.Count -eq 0) {
    Warn "[$law] No plain parents found"
    continue
  }

  $min = $nums[0]
  $max = $nums[$nums.Count - 1]
  $expected = $min..$max

  $missing = Compare-Object -ReferenceObject $expected -DifferenceObject $nums |
    Where-Object { $_.SideIndicator -eq "<=" } |
    Select-Object -ExpandProperty InputObject

  Write-Host "`n[$law] parent count=$($nums.Count), range=$min..$max" -ForegroundColor Cyan
  if ($missing) {
    Write-Host "MISSING: $($missing -join ', ')" -ForegroundColor Red
    Fail "Missing parent article numbers for law=$law"
  } else {
    Ok "No missing numbers"
  }
}

# 6) extras duplication: article == (preamble/addenda), but we do NOT embed those words directly
Info "5) Extras duplication (preamble/addenda)"

$extras = $docs | Where-Object {
  ([string]$_.article -eq $K_Preamble) -or ([string]$_.article -eq $K_Addenda)
} | Group-Object law, article | Sort-Object Name | Select-Object Name, Count

if ($extras.Count -eq 0) {
  Warn "No extras found (maybe built with --no-extra)"
} else {
  $extras | Format-Table -AutoSize
  $extraDup = $extras | Where-Object { $_.Count -gt 1 }
  if ($extraDup) {
    Warn "Duplicate extras groups: $($extraDup.Count)"
    $extraDup | Format-Table -AutoSize
    if ($StrictExtrasDup) { Fail "Duplicate extras (StrictExtrasDup enabled)." }
  } else {
    Ok "No duplicate extras"
  }
}

Ok "All checks passed."
exit 0
