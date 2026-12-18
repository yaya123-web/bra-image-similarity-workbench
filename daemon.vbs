' Launch the selection workbench as a detached, hidden background process.
' Pure ASCII on purpose: the folder path is resolved at runtime, so Chinese
' characters in the directory name cannot be corrupted by file encoding.
Option Explicit
Dim fso, ws, folder, env, py, app, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
Set ws = CreateObject("WScript.Shell")
folder = fso.GetParentFolderName(WScript.ScriptFullName)
ws.CurrentDirectory = folder

py = folder & "\.venv\Scripts\python.exe"
app = folder & "\server.py"

' Set the index mode in this process environment; the child inherits it.
Set env = ws.Environment("PROCESS")
env("WB_INDEX") = "image_index_dinov3"

' Run python directly (no cmd /c wrapper) - nested quoting breaks on
' paths containing non-ASCII characters.
cmd = """" & py & """ """ & app & """"
ws.Run cmd, 0, False
