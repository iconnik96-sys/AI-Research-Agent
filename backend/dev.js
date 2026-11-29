const { spawn } = require('child_process');
const fs = require('fs');
const path = require('path');

function getPythonPath() {
  const isWindows = process.platform === 'win32';
  const candidates = [
    // Standard virtual environments in current backend directory
    path.join(__dirname, '.venv', isWindows ? 'Scripts' : 'bin', isWindows ? 'python.exe' : 'python'),
    path.join(__dirname, 'venv', isWindows ? 'Scripts' : 'bin', isWindows ? 'python.exe' : 'python'),
    path.join(__dirname, 'env', isWindows ? 'Scripts' : 'bin', isWindows ? 'python.exe' : 'python'),
    // Virtual environments in parent directory if configured there
    path.join(__dirname, '..', '.venv', isWindows ? 'Scripts' : 'bin', isWindows ? 'python.exe' : 'python'),
    path.join(__dirname, '..', 'venv', isWindows ? 'Scripts' : 'bin', isWindows ? 'python.exe' : 'python'),
  ];

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }

  // Fallback to system python
  return isWindows ? 'python' : 'python3';
}

const pythonExecutable = getPythonPath();
const userArgs = process.argv.slice(2);
const args = ['-m', 'uvicorn', 'app.main:app', '--reload', ...userArgs];

console.log(`Starting backend server using: ${pythonExecutable}`);
console.log(`Executing: ${pythonExecutable} ${args.join(' ')}\n`);

const child = spawn(pythonExecutable, args, {
  cwd: __dirname,
  stdio: 'inherit',
  env: process.env,
});

child.on('error', (err) => {
  console.error('Failed to start backend process:', err);
  process.exit(1);
});

child.on('exit', (code, signal) => {
  if (signal) {
    process.kill(process.pid, signal);
  } else {
    process.exit(code ?? 0);
  }
});

const handleSignal = (signal) => {
  if (!child.killed) {
    try {
      child.kill(signal);
    } catch {
      // Ignore if process already exited
    }
  }
};

process.on('SIGINT', () => handleSignal('SIGINT'));
process.on('SIGTERM', () => handleSignal('SIGTERM'));
