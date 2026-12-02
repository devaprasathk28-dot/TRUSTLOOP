$port = New-Object System.IO.Ports.SerialPort "COM7", 115200, "None", 8, "One"
$port.ReadTimeout = 4000
$port.NewLine = "`r`n"
try {
    $port.Open()
    $port.DiscardInBuffer()
    for ($i = 0; $i -lt 3; $i++) {
        $line = $port.ReadLine()
        Write-Output "SERIAL: $line"
    }
}
catch {
    Write-Output "Serial Error: $_"
}
finally {
    if ($port.IsOpen) {
        $port.Close()
    }
}
