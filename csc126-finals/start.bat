@echo off
echo Starting Aerial Classification System...

echo Starting Python Backend...
cd ..\backend
start python detection_server.py

echo Starting Electron Frontend...
cd ..\csc126-finals
npm start

pause