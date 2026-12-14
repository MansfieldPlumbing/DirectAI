[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$GeneratedSource,
    [Parameter(Mandatory)][string]$SpirvPath
)
$ErrorActionPreference = 'Stop'
$sourceFile = Get-Item -LiteralPath $GeneratedSource
if ($sourceFile.Name -ne 'scale.comp.cpp') {
    throw 'Expected the generated scale.comp.cpp file.'
}
$bytes = [IO.File]::ReadAllBytes((Get-Item -LiteralPath $SpirvPath).FullName)
if ($bytes.Length -lt 20 -or $bytes.Length % 4 -ne 0 -or
    [BitConverter]::ToUInt32($bytes, 0) -ne 0x07230203) {
    throw 'Input is not a word-aligned SPIR-V module.'
}
$text = [IO.File]::ReadAllText($sourceFile.FullName)
$lengthPattern = 'const uint64_t scale_f32_len = \d+;'
$dataPattern = '(?s)const unsigned char scale_f32_data\[\d+\] = \{.*?\};'
if ([regex]::Matches($text, $lengthPattern).Count -ne 1 -or
    [regex]::Matches($text, $dataPattern).Count -ne 1) {
    throw 'Generated shader source does not match the pinned embedding contract.'
}
$backup = $sourceFile.FullName + '.backup-' + [guid]::NewGuid().ToString('N')
Copy-Item -LiteralPath $sourceFile.FullName -Destination $backup
if ((Get-FileHash -LiteralPath $backup).Hash -ne
    (Get-FileHash -LiteralPath $sourceFile.FullName).Hash) {
    throw 'Generated-source backup failed verification.'
}
$literal = '0x' + ([BitConverter]::ToString($bytes) -replace '-', ',0x')
$replacement = "const unsigned char scale_f32_data[$($bytes.Length)] = {$literal};"
$text = [regex]::Replace($text, $lengthPattern, "const uint64_t scale_f32_len = $($bytes.Length);")
$text = [regex]::Replace($text, $dataPattern, $replacement)
[IO.File]::WriteAllText($sourceFile.FullName, $text, [Text.UTF8Encoding]::new($false))
$readback = [IO.File]::ReadAllText($sourceFile.FullName)
if (!$readback.Contains($replacement)) { throw 'Shader embedding readback failed.' }
[pscustomobject]@{
    Shader = 'scale_f32'
    Bytes = $bytes.Length
    SpirvSha256 = (Get-FileHash -LiteralPath $SpirvPath).Hash
    GeneratedSource = $sourceFile.FullName
    Backup = $backup
}
