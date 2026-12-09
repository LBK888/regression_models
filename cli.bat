@echo off
REM Command line for AI agents and scripts: prints one JSON document per command.
REM   cli.bat --help
REM   cli.bat inspect my_data\table.xlsx
"%~dp0.venv\Scripts\python.exe" "%~dp0cli.py" %*
