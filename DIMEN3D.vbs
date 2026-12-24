Set fso = CreateObject("Scripting.FileSystemObject")
Set WshShell = CreateObject("WScript.Shell")
root = fso.GetParentFolderName(WScript.ScriptFullName)
pythonw = root & "\backend\.venv\Scripts\pythonw.exe"
appScript = root & "\desktop\dimen3d_app.pyw"
WshShell.Run """" & pythonw & """ """ & appScript & """", 0, False
