// ScriptSense AI client-side script

// Drawing Pad Globals
let canvas, ctx;
let isDrawing = false;

// Active tab ('draw' or 'upload')
let activeTab = 'draw';

// Selected file for upload
let selectedFile = null;

document.addEventListener('DOMContentLoaded', () => {
    // Initialize Canvas
    initCanvas();

    // Event Listeners for Draw Tab Controls
    document.getElementById('clear-btn').addEventListener('click', clearCanvas);
    document.getElementById('predict-draw-btn').addEventListener('click', analyzeDrawing);

    // Event Listeners for Upload Tab Controls
    setupDropzone();
    document.getElementById('predict-upload-btn').addEventListener('click', analyzeUpload);
    document.getElementById('reset-upload-btn').addEventListener('click', resetUpload);
});

// Tab Switching
window.switchTab = function(tabName) {
    if (tabName === activeTab) return;
    
    activeTab = tabName;
    
    // Update button styling
    document.getElementById('tab-draw-btn').classList.toggle('active', tabName === 'draw');
    document.getElementById('tab-upload-btn').classList.toggle('active', tabName === 'upload');
    
    // Toggle content visibility
    document.getElementById('tab-draw').classList.toggle('hidden', tabName !== 'draw');
    document.getElementById('tab-upload').classList.toggle('hidden', tabName !== 'upload');
    
    // Reset results when switching tabs
    resetResults();
};

// Initialize HTML5 Canvas Drawing Pad
function initCanvas() {
    canvas = document.getElementById('drawing-pad');
    if (!canvas) return;
    ctx = canvas.getContext('2d');

    // Make drawing pad black by default (EMNIST background)
    clearCanvas();

    // Drawing options - Thick white brush
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 18;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // Mouse Event Listeners
    canvas.addEventListener('mousedown', startDrawing);
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseup', stopDrawing);
    canvas.addEventListener('mouseout', stopDrawing);

    // Touch Event Listeners (Mobile support)
    canvas.addEventListener('touchstart', (e) => {
        e.preventDefault();
        const touch = e.touches[0];
        const mouseEvent = new MouseEvent('mousedown', {
            clientX: touch.clientX,
            clientY: touch.clientY
        });
        canvas.dispatchEvent(mouseEvent);
    }, { passive: false });

    canvas.addEventListener('touchmove', (e) => {
        e.preventDefault();
        const touch = e.touches[0];
        const mouseEvent = new MouseEvent('mousemove', {
            clientX: touch.clientX,
            clientY: touch.clientY
        });
        canvas.dispatchEvent(mouseEvent);
    }, { passive: false });

    canvas.addEventListener('touchend', (e) => {
        const mouseEvent = new MouseEvent('mouseup', {});
        canvas.dispatchEvent(mouseEvent);
    });
}

function startDrawing(e) {
    isDrawing = true;
    ctx.beginPath();
    
    // Get mouse position relative to canvas
    const rect = canvas.getBoundingClientRect();
    ctx.moveTo(e.clientX - rect.left, e.clientY - rect.top);
}

function draw(e) {
    if (!isDrawing) return;

    const rect = canvas.getBoundingClientRect();
    ctx.lineTo(e.clientX - rect.left, e.clientY - rect.top);
    ctx.stroke();
}

function stopDrawing() {
    isDrawing = false;
}

function clearCanvas() {
    if (!ctx) return;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    resetResults();
}

// Setup Upload Dropzone Events
function setupDropzone() {
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('file-input');

    if (!dropzone || !fileInput) return;

    // Trigger click on browse text link click
    dropzone.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });

    // Drag and drop events
    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove('dragover');
        }, false);
    });

    dropzone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleFileSelect(files[0]);
        }
    });
}

function handleFileSelect(file) {
    // Check if it's an image
    if (!file.type.match('image.*')) {
        alert('Please upload an image file (PNG, JPG, JPEG).');
        return;
    }

    selectedFile = file;

    // Show image preview
    const reader = new FileReader();
    reader.onload = (e) => {
        const previewContainer = document.getElementById('preview-container');
        const uploadPreview = document.getElementById('upload-preview');
        const dropIcon = document.querySelector('.drop-icon');
        const dropText = document.querySelector('.drop-text');

        uploadPreview.src = e.target.result;
        previewContainer.classList.remove('hidden');
        dropIcon.style.display = 'none';
        dropText.style.display = 'none';

        // Enable buttons
        document.getElementById('predict-upload-btn').removeAttribute('disabled');
        document.getElementById('reset-upload-btn').removeAttribute('disabled');
    };
    reader.readAsDataURL(file);
}

function resetUpload() {
    selectedFile = null;
    document.getElementById('file-input').value = '';
    
    const previewContainer = document.getElementById('preview-container');
    const uploadPreview = document.getElementById('upload-preview');
    const dropIcon = document.querySelector('.drop-icon');
    const dropText = document.querySelector('.drop-text');

    uploadPreview.src = '';
    previewContainer.classList.add('hidden');
    dropIcon.style.display = 'block';
    dropText.style.display = 'block';

    // Disable buttons
    document.getElementById('predict-upload-btn').setAttribute('disabled', 'true');
    document.getElementById('reset-upload-btn').setAttribute('disabled', 'true');
    
    resetResults();
}

// Result Reset
function resetResults() {
    document.getElementById('result-placeholder').classList.remove('hidden');
    document.getElementById('result-display').classList.add('hidden');
}

// Call backend prediction endpoint
function postPredict(data, isJson = true) {
    const loader = document.getElementById('loader');
    loader.classList.remove('hidden');

    const fetchOptions = {
        method: 'POST'
    };

    if (isJson) {
        fetchOptions.headers = { 'Content-Type': 'application/json' };
        fetchOptions.body = JSON.stringify(data);
    } else {
        fetchOptions.body = data;
    }

    fetch('/predict', fetchOptions)
        .then(response => response.json())
        .then(data => {
            loader.classList.add('hidden');
            if (data.success) {
                renderResults(data);
            } else {
                alert(`Error: ${data.error}`);
            }
        })
        .catch(err => {
            loader.classList.add('hidden');
            console.error('Error during analysis:', err);
            alert('An error occurred during character analysis. Please make sure the backend server is running and the model is trained.');
        });
}

// Trigger prediction for canvas drawing
function analyzeDrawing() {
    // Check if the canvas is blank
    if (isCanvasBlank()) {
        alert('Please draw a character first.');
        return;
    }

    // Convert canvas content to base64
    const base64Data = canvas.toDataURL('image/png');
    postPredict({ image_data: base64Data });
}

// Trigger prediction for uploaded file
function analyzeUpload() {
    if (!selectedFile) return;

    const formData = new FormData();
    formData.append('image', selectedFile);
    postPredict(formData, false);
}

// Check if drawing pad is entirely black
function isCanvasBlank() {
    const buffer = new Uint32Array(
        ctx.getImageData(0, 0, canvas.width, canvas.height).data.buffer
    );
    // Check if any pixels are not black (#000000 or rgb(0,0,0))
    // Note: pixel data is in RGBA. Black has R=0, G=0, B=0.
    return !buffer.some(color => (color & 0x00ffffff) !== 0);
}

// Render prediction metrics
function renderResults(res) {
    document.getElementById('result-placeholder').classList.add('hidden');
    
    const displayPanel = document.getElementById('result-display');
    displayPanel.classList.remove('hidden');

    // Update character
    document.getElementById('result-char').innerText = res.character;

    // Update confidence bar & value
    const confidencePct = Math.round(res.confidence * 100);
    document.getElementById('result-confidence-val').innerText = `${confidencePct}%`;
    document.getElementById('result-confidence-bar').style.width = `${confidencePct}%`;

    // Update "What the neural network sees" image
    const seenImg = document.getElementById('result-seen-img');
    seenImg.src = res.seen_image;
}
