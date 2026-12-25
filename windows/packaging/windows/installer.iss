; Установщик Voice Companion. Собирает его scripts/build_win.py, вручную: ISCC installer.iss

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define AppName "Voice Companion"
#define AppExe "VoiceCompanion.exe"

[Setup]
AppId={{B1DF7A48-3157-464B-B465-8576D07C5A78}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppName}
; Ставится в профиль пользователя, поэтому права администратора не нужны
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
SourceDir=..\..
OutputDir=dist
OutputBaseFilename=VoiceCompanionSetup
SetupIconFile=build\icon.ico
UninstallDisplayIcon={app}\{#AppExe}
WizardStyle=modern
Compression=lzma2
SolidCompression=yes

[Languages]
Name: "uk"; MessagesFile: "compiler:Languages\Ukrainian.isl"
Name: "ru"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
uk.InstallingWebView=Встановлюю Microsoft Edge WebView2…
ru.InstallingWebView=Устанавливаю Microsoft Edge WebView2…
en.InstallingWebView=Installing Microsoft Edge WebView2…
uk.RemoveData=Видалити також базу знань, налаштування й завантажені моделі?%n%n%1
ru.RemoveData=Удалить также базу знаний, настройки и скачанные модели?%n%n%1
en.RemoveData=Also delete the knowledge base, settings and downloaded models?%n%n%1

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; Иначе при обновлении рядом с новыми библиотеками останутся старые
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "dist\{#AppName}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[Code]
const
  WebViewKey = 'Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';
  WebViewUrl = 'https://go.microsoft.com/fwlink/p/?LinkId=2124703';

function WebViewInstalled: Boolean;
var
  Version: String;
begin
  Version := '';
  // Общая установка пишет версию в HKLM, установка для одного пользователя — в HKCU
  if not RegQueryStringValue(HKLM32, 'SOFTWARE\' + WebViewKey, 'pv', Version) then
    RegQueryStringValue(HKCU, 'Software\' + WebViewKey, 'pv', Version);
  Result := (Version <> '') and (Version <> '0.0.0.0');
end;

procedure InstallWebView;
var
  ExitCode: Integer;
begin
  WizardForm.StatusLabel.Caption := CustomMessage('InstallingWebView');
  try
    DownloadTemporaryFile(WebViewUrl, 'MicrosoftEdgeWebview2Setup.exe', '', nil);
    if not Exec(ExpandConstant('{tmp}\MicrosoftEdgeWebview2Setup.exe'), '/silent /install', '',
      SW_SHOW, ewWaitUntilTerminated, ExitCode) then
      Log('WebView2: ' + SysErrorMessage(ExitCode));
  except
    // Без интернета программа всё равно работает: откроется в браузере
    Log('WebView2: ' + GetExceptionMessage);
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and not WebViewInstalled then
    InstallWebView;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  DataDir: String;
begin
  DataDir := ExpandConstant('{localappdata}\{#AppName}');
  if (CurUninstallStep = usPostUninstall) and DirExists(DataDir) and not UninstallSilent then
    if MsgBox(FmtMessage(CustomMessage('RemoveData'), [DataDir]), mbConfirmation,
      MB_YESNO or MB_DEFBUTTON2) = IDYES then
      DelTree(DataDir, True, True, True);
end;
