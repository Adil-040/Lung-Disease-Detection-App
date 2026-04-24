Add-Type -AssemblyName System.IO.Compression.FileSystem
$z = [System.IO.Compression.ZipFile]::OpenRead("c:\Users\user\Desktop\Lung_Disease_Detection_System\report.zip")
foreach ($entry in $z.Entries) {
    Write-Host "$($entry.FullName) ($($entry.Length) bytes)"
}
$z.Dispose()
