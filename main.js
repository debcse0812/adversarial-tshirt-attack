const video = document.getElementById('video');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const deviceSelect = document.getElementById('deviceSelect');
const resSelect = document.getElementById('resSelect');
const fpsRange = document.getElementById('fpsRange');
const fpsLabel = document.getElementById('fpsLabel');

let currentStream = null;

fpsRange.addEventListener('input', () => {
  fpsLabel.textContent = fpsRange.value;
});

async function listCameras() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter(d => d.kind === 'videoinput');
    deviceSelect.innerHTML = '';
    cams.forEach((cam, idx) => {
      const opt = document.createElement('option');
      opt.value = cam.deviceId;
      opt.textContent = cam.label || `Camera ${idx + 1}`;
      deviceSelect.appendChild(opt);
    });
  } catch (err) {
    console.error('Error listing devices:', err);
  }
}

async function startCamera() {
  stopCamera();

  const [w, h] = resSelect.value.split('x').map(Number);
  const fps = Number(fpsRange.value);

  const constraints = {
    audio: false,
    video: {
      width: { ideal: w },
      height: { ideal: h },
      frameRate: { ideal: fps, max: fps },
      deviceId: deviceSelect.value ? { exact: deviceSelect.value } : undefined,
      facingMode: 'user' // change to 'environment' for back camera on mobiles
    }
  };

  try {
    currentStream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = currentStream;
    startBtn.disabled = true;
    stopBtn.disabled = false;
  } catch (err) {
    console.error('getUserMedia error:', err);
    alert('Could not access camera: ' + err.message);
  }
}

function stopCamera() {
  if (currentStream) {
    currentStream.getTracks().forEach(t => t.stop());
    currentStream = null;
  }
  video.srcObject = null;
  startBtn.disabled = false;
  stopBtn.disabled = true;
}

startBtn.addEventListener('click', startCamera);
stopBtn.addEventListener('click', stopCamera);

async function init() {
  // Some browsers require permission before labels of devices are revealed
  try {
    await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  } catch (e) {
    // Ignored; user can grant on Start
  }
  await listCameras();
}

init();

// Update device list whenever devices change (e.g., USB cam plugged in)
navigator.mediaDevices.addEventListener('devicechange', listCameras);