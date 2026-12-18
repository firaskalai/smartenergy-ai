# Diagnostic SmartEnergy AI - Java / Python / PySpark / Hadoop natif Windows
$ErrorActionPreference = "Continue"
Write-Host "`n=== JAVA ===" -ForegroundColor Cyan
java -version
Write-Host "JAVA_HOME=$env:JAVA_HOME"
if ($env:JAVA_HOME) {
    Write-Host "JAVA_HOME bin exists: $(Test-Path "$env:JAVA_HOME\bin\java.exe")"
}
Write-Host "`n=== PYTHON / PYSPARK ===" -ForegroundColor Cyan
python --version
python -c "import pyspark, pathlib; p=pathlib.Path(pyspark.__file__).parent/'jars'; print('PySpark:',pyspark.__version__); print('Hadoop JARs:',[x.name for x in p.glob('hadoop-client-api-*.jar')])"
Write-Host "`n=== HADOOP WINDOWS ===" -ForegroundColor Cyan
Write-Host "HADOOP_HOME=$env:HADOOP_HOME"
if ($env:HADOOP_HOME) {
    Write-Host "winutils.exe: $(Test-Path "$env:HADOOP_HOME\bin\winutils.exe")"
    Write-Host "hadoop.dll:   $(Test-Path "$env:HADOOP_HOME\bin\hadoop.dll")"
} else {
    Write-Host "HADOOP_HOME absent"
}
Write-Host "`n=== JAVA RESOLUTION ===" -ForegroundColor Cyan
where.exe java
