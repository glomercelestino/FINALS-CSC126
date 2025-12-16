const { app, BrowserWindow, ipcMain } = require('electron');
const path = require('path');
const { spawn } = require('child_process');

class MainProcess {
    constructor() {
        this.mainWindow = null;
        this.pythonProcess = null;
        this.backendPath = path.join(__dirname, '..', 'backend'); // Go up one level then into backend
    }

    createWindow() {
        this.mainWindow = new BrowserWindow({
            width: 1400,
            height: 900,
            webPreferences: {
                nodeIntegration: true,
                contextIsolation: false
            }
        });

        // Use absolute path to index.html
        const indexPath = path.join(__dirname, 'index.html');
        this.mainWindow.loadFile(indexPath);
        
        // Open DevTools in development (comment out to hide console warnings)
        // this.mainWindow.webContents.openDevTools();
    }

    startPythonBackend() {
        // Start Python detection backend with correct path and virtual environment
        const venvPath = path.join(__dirname, '..', '.venv');
        const pythonExe = path.join(venvPath, 'Scripts', 'python.exe');
        const detectionServerPath = path.join(this.backendPath, 'server.py');
        
        console.log('🚀 Starting Python backend from:', detectionServerPath);
        console.log('🐍 Using Python from venv:', pythonExe);
        
        this.pythonProcess = spawn(pythonExe, [detectionServerPath], {
            cwd: this.backendPath  // Set working directory to backend folder
        });
        
        this.pythonProcess.stdout.on('data', (data) => {
            console.log(`🐍 Python: ${data}`);
        });

        this.pythonProcess.stderr.on('data', (data) => {
            console.error(`🐍 Python error: ${data}`);
        });

        this.pythonProcess.on('close', (code) => {
            console.log(`🐍 Python process exited with code ${code}`);
        });

        console.log('✅ Backend process started. Waiting for server to be ready...');
    }

    setupIPC() {
        ipcMain.on('start-simulation', () => {
            this.mainWindow.webContents.send('simulation-started');
        });

        ipcMain.on('update-confidence', (event, threshold) => {
            if (this.pythonProcess) {
                this.pythonProcess.stdin.write(JSON.stringify({
                    type: 'update_confidence',
                    threshold: threshold
                }));
            }
        });
    }
}

// Global reference to mainProcess
let mainProcess = null;

// App event handlers
app.whenReady().then(() => {
    mainProcess = new MainProcess();
    mainProcess.createWindow();
    mainProcess.startPythonBackend();
    mainProcess.setupIPC();

    app.on('activate', () => {
        if (BrowserWindow.getAllWindows().length === 0) {
            mainProcess.createWindow();
        }
    });
});

app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') {
        app.quit();
    }
});

app.on('before-quit', () => {
    // Kill Python backend process when app closes
    if (mainProcess && mainProcess.pythonProcess) {
        console.log('Stopping Python backend...');
        mainProcess.pythonProcess.kill();
    }
});