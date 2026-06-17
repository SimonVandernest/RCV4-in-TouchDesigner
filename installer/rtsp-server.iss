; Inno Setup script for the OAK RTSP Streaming Server.
; Build with installer\build_installer.ps1 (it stages files into installer\staging first).
; Do NOT run ISCC directly without staging — the [Files] section expects installer\staging to exist.

#define MyAppName "OAK RTSP Server"
#define MyAppVersion "1.0"
#define MyAppPublisher "TwoZero"

[Setup]
AppId={{8F3C2A41-7B5E-4D9A-9C2F-0A1B2C3D4E5F}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputBaseFilename=OAK-RTSP-Server-Setup-{#MyAppVersion}
OutputDir=Output
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
LicenseFile=LICENSE.txt
UninstallDisplayIcon={app}\depth_server.exe
UninstallDisplayName={#MyAppName}

[Files]
; staging is assembled by build_installer.ps1 (build\Release\* + mediamtx\ minus mediamtx.log + README/LICENSE)
Source: "staging\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\Start RTSP Relay (MediaMTX)"; Filename: "{app}\mediamtx\mediamtx.exe"; WorkingDir: "{app}\mediamtx"; Comment: "Start the RTSP relay. Run this before streaming."
Name: "{group}\Depth Server (stereo)"; Filename: "{app}\depth_server.exe"; Parameters: "stereo"; WorkingDir: "{app}"; Comment: "Depth stream -> rtsp://127.0.0.1:8554/live"
Name: "{group}\RGB Server"; Filename: "{app}\rgb_server.exe"; WorkingDir: "{app}"; Comment: "Color stream -> rtsp://127.0.0.1:8554/rgb"
Name: "{group}\README"; Filename: "{app}\README.txt"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"

[Registry]
; Record install location so TouchDesigner / clients can locate the binaries.
Root: HKLM; Subkey: "Software\{#MyAppName}"; ValueType: string; ValueName: "InstallDir"; ValueData: "{app}"; Flags: uninsdeletekey
Root: HKLM; Subkey: "Software\{#MyAppName}"; ValueType: string; ValueName: "Version"; ValueData: "{#MyAppVersion}"

[Code]
function InitializeSetup(): Boolean;
var
  HasNvenc, HasCuda: Boolean;
begin
  Result := True;
  HasNvenc := FileExists(ExpandConstant('{sys}\nvEncodeAPI64.dll'));
  HasCuda  := FileExists(ExpandConstant('{sys}\nvcuda.dll'));
  if (not HasNvenc) or (not HasCuda) then
    MsgBox('No NVIDIA GPU runtime detected (nvEncodeAPI64.dll / nvcuda.dll not found).' + #13#10 +
           'The depth server requires an NVIDIA GPU with a recent driver (NVENC + CUDA 13) to stream.' + #13#10 +
           'The RGB server and MediaMTX relay will still work. Install will continue.',
           mbInformation, MB_OK);
end;
