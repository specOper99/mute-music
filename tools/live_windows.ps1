# Prepares one of GitHub's Windows computers for live_sound.py: a virtual sound card,
# and the permission to record from it.
$ErrorActionPreference = 'Stop'
if ($env:GITHUB_ACTIONS -ne 'true') { throw "This changes the system; it is made for GitHub's computers only." }
Set-Service Audiosrv -StartupType Automatic; Start-Service Audiosrv
$d = "$env:RUNNER_TEMP\cable"
$ProgressPreference = 'SilentlyContinue'
Invoke-WebRequest https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack46.zip -OutFile "$d.zip"
if ((Get-FileHash "$d.zip").Hash -ne 'BC44E8974191A5A2427D6C979E2DAB08DBB09925F3F435DFA2F0BA3E45B6EB90') { throw 'another file than expected' }
Expand-Archive "$d.zip" $d
# So that Windows does not ask whether to trust the maker of the driver.
$cert = (Get-AuthenticodeSignature "$d\vbaudio_cable64_win10.cat").SignerCertificate
$store = New-Object System.Security.Cryptography.X509Certificates.X509Store 'TrustedPublisher', 'LocalMachine'
$store.Open('ReadWrite'); $store.Add($cert); $store.Close()
Start-Process "$d\VBCABLE_Setup_x64.exe" -ArgumentList '-i', '-h' -Wait
Start-Sleep 6
if (-not (Get-PnpDevice -Class AudioEndpoint | Where-Object FriendlyName -Like '*CABLE Output*')) { throw 'the sound card is missing' }
$k = 'SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone'
foreach ($root in 'HKLM:', 'HKCU:') {
  New-Item -Path "$root\$k\NonPackaged" -Force | Out-Null
  Set-ItemProperty -Path "$root\$k" -Name Value -Value Allow
  Set-ItemProperty -Path "$root\$k\NonPackaged" -Name Value -Value Allow
}
