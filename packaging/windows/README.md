# Windows x64 portable launcher

For a normal source checkout, use `install.bat` and `run.bat` at the repository root. This directory contains the optional console launcher and quick-start text for the portable Web UI distribution.

To compile the launcher, run this from the repository root in Windows PowerShell with the .NET Framework 4.x compiler installed.

```powershell
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:exe /platform:x64 /codepage:65001 /out:AnimaMerger.exe packaging\windows\Launcher.cs
```

The launcher expects `app.py` next to the executable and a separate Python environment at `runtime\python.exe` with CPU PyTorch and the packages in `requirements.txt`. The runtime and model weights are not part of this source repository. Include the root Python modules, license, documentation and `СТАРТ.txt` when assembling the portable folder. Keep personal settings, history and models out of the distribution.
