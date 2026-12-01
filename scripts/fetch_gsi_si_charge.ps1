param(
    [Parameter(Mandatory=$true)][string]$Plan,
    [Parameter(Mandatory=$true)][string]$PlanSha256,
    [Parameter(Mandatory=$true)][string]$Cache
)
# Fixed public U/Si evidence through Windows TLS. No overwrite or TLS bypass.
$ErrorActionPreference = 'Stop'
$planPath = (Resolve-Path -LiteralPath $Plan).Path
if ((Get-FileHash -LiteralPath $planPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $PlanSha256) {
    throw 'GSI plan SHA256 mismatch.'
}
$planData = Get-Content -LiteralPath $planPath -Raw | ConvertFrom-Json
$expectedUrls = @(
    'https://web-docs.gsi.de/~weick/atima/',
    'https://web-docs.gsi.de/~weick/atima/atima14.html',
    'https://web-docs.gsi.de/~weick/atima/atima_readme.txt',
    'https://web-docs.gsi.de/~weick/atima/atima.txt'
)
foreach ($energy in @(400,500,600,700,800,900,1000)) {
    $expectedUrls += "https://web-docs.gsi.de/~weick/atima/atima14_script.cgi?zp=92&massp=238&energy=$energy.0&Zt=14&at=0&thickness=1"
}
if ($planData.schema_version -ne 'radar.gsi_si_charge.plan.v1' -or
    $planData.urls.Count -ne 11 -or [string]::Join("`n",$planData.urls) -cne [string]::Join("`n",$expectedUrls)) {
    throw 'Exactly the registered four pages and seven U/Si requests are allowed.'
}
$cachePath = [IO.Path]::GetFullPath($Cache)
$workspace = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$allowed = [IO.Path]::GetFullPath((Join-Path $workspace 'outputs')) + [IO.Path]::DirectorySeparatorChar
if (-not $cachePath.StartsWith($allowed,[StringComparison]::OrdinalIgnoreCase)) {
    throw 'Cache must be inside workspace outputs.'
}
[IO.Directory]::CreateDirectory($cachePath) | Out-Null
$utf8 = [Text.UTF8Encoding]::new($false,$true)
$latin1 = [Text.Encoding]::GetEncoding('iso-8859-1')
foreach ($address in $expectedUrls) {
    $key = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::ASCII.GetBytes($address))).ToLowerInvariant()
    $destination = Join-Path $cachePath ($key + '.json')
    if (Test-Path -LiteralPath $destination) { Write-Output 'Retained cache entry exists; Python will validate bytes.'; continue }
    $response = Invoke-WebRequest -Uri $address -TimeoutSec 25 -MaximumRedirection 0 -Headers @{'User-Agent'='RADAR-scientific-validation/0.1'}
    $bytes = $response.RawContentStream.ToArray()
    $contentType = ($response.Headers['Content-Type'] -join ',')
    # Post-download bound; Invoke-WebRequest has already buffered the response.
    if ($response.StatusCode -ne 200 -or $bytes.Length -gt 131072 -or
        $response.BaseResponse.RequestMessage.RequestUri.AbsoluteUri -ne $address -or $contentType -notmatch '^text/(html|plain)') {
        throw 'Unexpected HTTP response.'
    }
    $encoding = 'utf-8'
    try { $body = $utf8.GetString($bytes) }
    catch [Text.DecoderFallbackException] { $encoding = 'iso-8859-1'; $body = $latin1.GetString($bytes) }
    $evidence = [ordered]@{url=$address; http_status=200; content_type=$contentType
        retrieved_utc=[DateTimeOffset]::UtcNow.ToString('o')
        sha256=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
        raw_base64=[Convert]::ToBase64String($bytes); text_encoding=$encoding; text=$body}
    $encoded = $utf8.GetBytes(($evidence | ConvertTo-Json -Depth 10))
    $stream = [IO.File]::Open($destination,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write)
    try { $stream.Write($encoded,0,$encoded.Length) } finally { $stream.Dispose() }
    Write-Output "Retained $address ($($bytes.Length) bytes)"
}
if ((Get-FileHash -LiteralPath $planPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $PlanSha256) {
    throw 'Plan changed during collection.'
}
