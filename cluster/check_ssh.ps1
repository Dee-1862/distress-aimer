# Diagnose whether this laptop can drive a cluster over non-interactive SSH.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File cluster/check_ssh.ps1 `
#       -HostName cc-login.illinois.edu -User netid
#
# Exit codes: 0 ok, 2 no DNS, 3 port 22 blocked, 4 key auth failed, 5 no scheduler.

param(
    [Parameter(Mandatory = $true)][string]$HostName,
    [string]$User = $env:USERNAME,
    [int]$Port = 22
)

$ErrorActionPreference = "Continue"
Write-Host "1. DNS"
$record = Resolve-DnsName $HostName -Type A -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress } | Select-Object -First 1
if (-not $record) {
    Write-Host "   no A record for $HostName. Check the name, or connect the VPN."
    exit 2
}
Write-Host "   $HostName -> $($record.IPAddress)"

Write-Host "2. TCP $Port"
$client = New-Object System.Net.Sockets.TcpClient
try {
    $pending = $client.BeginConnect($record.IPAddress, $Port, $null, $null)
    $open = $pending.AsyncWaitHandle.WaitOne(5000, $false)
    if (-not $open -or -not $client.Connected) {
        Write-Host "   port $Port did not answer within 5 s. Usually the campus VPN or a firewall."
        $client.Close()
        exit 3
    }
    $client.EndConnect($pending)
} catch {
    Write-Host "   port $Port refused or unreachable: $($_.Exception.Message)"
    $client.Close()
    exit 3
} finally {
    $client.Close()
}
Write-Host "   open"

Write-Host "3. SSH key auth (no password, no Duo prompt)"
$answer = ssh -o BatchMode=yes -o ConnectTimeout=10 `
    -o StrictHostKeyChecking=accept-new "$User@$HostName" `
    "echo ok; hostname; command -v sbatch >/dev/null && sbatch --version | head -1" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "   ssh failed:"
    $answer | ForEach-Object { Write-Host "   $_" }
    Write-Host "   Install the public key on the cluster, or open a control socket yourself."
    exit 4
}
$answer | ForEach-Object { Write-Host "   $_" }

if (-not ($answer -match "slurm")) {
    Write-Host "4. No sbatch on PATH. Load the scheduler module, or this is not a SLURM cluster."
    exit 5
}

Write-Host ""
Write-Host "OK: this laptop can submit and poll jobs on $HostName as $User."
