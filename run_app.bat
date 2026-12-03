@echo off
REM Double-click to start the app. It opens in your browser at http://localhost:8501
cd /d "%~dp0"
REM Skip Streamlit's one-time "Email:" question, which otherwise waits in this window on the first run
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    mkdir "%USERPROFILE%\.streamlit" 2>nul
    > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
    >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
python -m streamlit run app.py
pause
